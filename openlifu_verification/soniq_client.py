"""Drive an Onda AIMS III tank through SONIQ's external-control DLL.

SONIQ (5.3 and later) can be run by another program through
``SoniqClient64.dll`` (or the 32-bit ``SoniqClient.dll``), which talks to a
running ``Soniq.exe`` over TCP port 49999 (SONIQ 5.3 manual, chapter 13).
While a client is connected the SONIQ window is locked. Only one client
may connect at a time.

SONIQ stays the instrument of record: its positioner, its oscilloscope, its
hydrophone calibration and its file format. This module only issues the
calls a person would make with the buttons, reads the settings back, and
transfers the raw waveform so the verification-tank processing
(:mod:`openlifu_verification.pnp`, :mod:`openlifu_verification.arrival_time`)
can run on it.

The manual says the DLL's functions block until done and must not be
called from more than one thread. :class:`SoniqClient` therefore makes
every DLL call on one private worker thread. :meth:`SoniqClient.digitize_async`
returns a future, so the caller's thread can fire the transmitter while the
scope waits for its trigger.

:class:`FakeSoniq` stands in for the DLL in tests and dry runs.
"""
from __future__ import annotations

import ctypes
import re
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_DLL_DIRS = (
    r"C:\Program Files (x86)\Soniq",
    r"C:\Program Files (x86)\Onda\Soniq",
    r"C:\Program Files\Onda\Soniq",
    r"C:\Soniq",
)

#: Result codes of SONIQ functions that start acquisitions, scans or dialogs
#: (manual 13, p. 184).
RESULT_CODES = {
    1: "Okay", 2: "Cancel", 7: "No", 32: "Busy", 33: "Invalid",
    34: "OutsideLimits", 35: "ReachedLimitSwitch", 36: "ScopeTimedOut",
    37: "NoPositioner", 38: "PositionerPanic", 39: "CommunicationError",
    40: "InvalidIncrement", 41: "ReProcess", 42: "ExceededVoltageLimit",
}

# Waveform parameter names as SONIQ lists them (manual 5.14, p. 52).
PARAM_PNP = "Peak Negative Pressure"
PARAM_PPP = "Peak Positive Pressure"
PARAM_PULSE_AVERAGE = "Pulse Average"
PARAM_PII = "Pulse Intensity Integral"
# SONIQ 5.3.7 closed itself three times when about 200,000 points were read back through the DLL
# (11 Dec, and twice on 18 Dec); 80,000 never troubled it, and its own scans of 208,333 were fine.
MAX_FETCH_POINTS = 100_000
# Waits before trying again when a new connection answers with no values.
RECONNECT_WAITS_S = (2.0, 5.0, 10.0)

_STR_BUF = 1024

# name -> (restype, argtypes). "s_out" marks a pansichar the DLL writes into.
_D, _I, _B, _S = ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p
_PD = ctypes.POINTER(ctypes.c_double)
_SIGNATURES: dict[str, tuple] = {
    # connection
    "SoniqRunning": (_B, []),
    "OpenSoniqConnection": (_B, [_S]),
    "Connected": (_B, []),
    "CloseSoniqConnection": (_B, []),
    "GetSoniqClientVersion": (None, ["s_out"]),
    "GetSoniqVersion": (None, ["s_out"]),
    "GetSoniqSerialNumber": (None, ["s_out"]),
    # positioner
    "GetPositionerModel": (None, ["s_out"]),
    "GetPositionerSerial": (None, ["s_out"]),
    "GetPositionerAxisCount": (_I, []),
    "GetPositionerAxisName": (None, [_I, "s_out"]),
    "GetPositionerUnits": (None, [_I, "s_out"]),
    "GetPositionerLowLimit": (_D, [_I]),
    "GetPositionerHighLimit": (_D, [_I]),
    "GetOrientationXAxis": (_I, []),
    "GetOrientationYAxis": (_I, []),
    "GetOrientationZAxis": (_I, []),
    "GetUseMachineCoordinates": (_B, []),
    "SetUseMachineCoordinates": (None, [_B]),
    "SetXAngle": (None, [_D]),
    "GetXAngle": (_D, []),
    "SetYAngle": (None, [_D]),
    "GetYAngle": (_D, []),
    "GetZAngle": (_D, []),
    "GetPosition": (_D, [_I]),
    "SetPosition": (None, [_I, _D]),
    "PositionerMoveAbs": (None, [_I, _D]),
    "PositionerMoveRel": (None, [_I, _D]),
    # oscilloscope
    "GetScopeModel": (None, ["s_out"]),
    "GetScopeSerial": (None, ["s_out"]),
    "GetScopeConnected": (_B, []),
    "SetScopeSensitivity": (None, [_I, _D]),
    "GetScopeSensitivity": (_D, [_I]),
    "SetScopeOffset": (None, [_I, _D]),
    "GetScopeOffset": (_D, [_I]),
    "SetScopeCoupling": (None, [_I, _S]),
    "GetScopeCoupling": (None, [_I, "s_out"]),
    "SetScopeBWLimited": (None, [_I, _B]),
    "GetScopeBWLimited": (_B, [_I]),
    "SetScopeInverted": (None, [_I, _B]),
    "GetScopeInverted": (_B, [_I]),
    "SetScopeProbe": (None, [_I, _D]),
    "GetScopeProbe": (_D, [_I]),
    "SetScopeTimebase": (None, [_D]),
    "GetScopeTimebase": (_D, []),
    "SetScopeDelay": (None, [_D]),
    "GetScopeDelay": (_D, []),
    "SetScopePoints": (None, [_I]),
    "GetScopePoints": (_I, []),
    "GetScopeMaxPoints": (_I, []),
    "SetScopeWFSource": (None, [_I]),
    "GetScopeWFSource": (_I, []),
    "SetScopeWFAveraging": (None, [_I]),
    "GetScopeWFAveraging": (_I, []),
    "SetScopeWFAverage": (None, [_B]),
    "GetScopeWFAverage": (_B, []),
    "SetScopeMedianWF": (None, [_B]),
    "GetScopeMedianWF": (_B, []),
    "SetScopeUseCorrelation": (None, [_B]),
    "GetScopeUseCorrelation": (_B, []),
    "SetScopeTriggerSource": (None, [_S]),
    "GetScopeTriggerSource": (None, ["s_out"]),
    "SetScopeTriggerMode": (None, [_S]),
    "GetScopeTriggerMode": (None, ["s_out"]),
    "SetScopeTriggerSlope": (None, [_B]),
    "GetScopeTriggerSlope": (_B, []),
    "SetScopeTriggerLevel": (None, [_D]),
    "GetScopeTriggerLevel": (_D, []),
    "SaveScopeSettings": (_B, [_S]),
    "LoadScopeSettings": (_B, [_S]),
    # measurement setup
    "SetXdcrFreqMHz": (None, [_D]),
    "GetXdcrFreqMHz": (_D, []),
    "SetXdcrPRFHz": (None, [_D]),
    "GetXdcrPRFHz": (_D, []),
    "GetHydrophoneModel": (None, ["s_out"]),
    "GetHydrophoneSerial": (None, ["s_out"]),
    "GetPreampModel": (None, ["s_out"]),
    "GetHydrophoneFileName": (None, ["s_out"]),
    "GetHydrophoneTabDataValid": (_B, []),
    "GetHydrophoneVperMPa": (_D, []),
    "GetHydrophoneInverted": (_B, []),
    "SetHydrophoneInverted": (None, [_B]),
    "HydrophoneReadTXT": (None, [_S]),
    "GetHydrophoneCalDate": (_D, []),
    # tank
    "GetTemperature": (_D, []),
    "GetVelocity": (_D, []),
    "GetDistanceTrackingEnabled": (_B, []),
    "SetDistanceTrackingEnabled": (None, [_B]),
    # waveform
    "SetWaveformAutoscale": (None, [_B]),
    "GetWaveformAutoscale": (_B, []),
    "ClearWaveform": (None, []),
    "DigitizeWaveform": (None, []),
    "GetWaveformPoints": (_I, []),
    "GetWaveformData": (None, [_PD, _I]),
    "WaveformCalculate": (_D, [_S]),
    "GetDataValid": (_B, []),
    "GetDataType": (None, ["s_out"]),
    # 1D scan
    "Set1DScanAxis": (None, [_I]),
    "Set1DScanPoints": (None, [_I]),
    "Set1DScanStart": (None, [_D]),
    "Set1DScanEnd": (None, [_D]),
    "Set1DScanPause": (None, [_I]),
    "Set1DScanAfterScan": (None, [_S]),
    "Set1DScanAutoScale": (None, [_B]),
    "Set1DScanRealTimePlotting": (None, [_B]),
    "Set1DScanRecordWaveforms": (None, [_B]),
    "Clear1DScanParameters": (None, []),
    "Add1DScanParameter": (None, [_S]),
    "Set1DScanSelected": (None, [_I]),
    "Start1DScan": (_I, []),
    "Get1DScanPoints": (_I, []),
    "Get1DScanDataPoint": (_D, [_I]),
    "Get1DScanPosition": (_D, [_I]),
    # 2D scan (manual 13.7.5; the position getters really are spelled "2d")
    "Set2DScanFirstAxis": (None, [_I]),
    "Set2DScanSecondAxis": (None, [_I]),
    "Set2DScanFirstPoints": (None, [_I]),
    "Set2DScanSecondPoints": (None, [_I]),
    "Set2DScanFirstStart": (None, [_D]),
    "Set2DScanSecondStart": (None, [_D]),
    "Set2DScanFirstEnd": (None, [_D]),
    "Set2DScanSecondEnd": (None, [_D]),
    "Set2DScanPause": (None, [_I]),
    "Set2DScanAfterScan": (None, [_S]),
    "Set2DScanAutoScale": (None, [_B]),
    "Set2DScanRealTimePlotting": (None, [_B]),
    "Set2DScanRecordWaveforms": (None, [_B]),
    # Not in the 5.3 manual; the 5.3.7 dialog has these boxes. Called only if the DLL exports them.
    "Set2DScanRecordPressureWaveforms": (None, [_B]),
    "Set2DScanSaveWaveforms": (None, [_B]),
    "Set2DScanElliptical": (None, [_B]),
    "Clear2DScanParameters": (None, []),
    "Add2DScanParameter": (None, [_S]),
    "Set2DScanSelected": (None, [_I]),
    "Start2DScan": (_I, []),
    "Get2DScanFirstPoints": (_I, []),
    "Get2DScanSecondPoints": (_I, []),
    "Get2DScanDataPoint": (_D, [_I, _I]),
    "Get2dScanFirstPosition": (_D, [_I]),
    "Get2dScanSecondPosition": (_D, [_I]),
    # files
    "SaveFileAs": (_I, [_S]),
    "AddComment": (None, [_S]),
}


class SoniqError(RuntimeError):
    """A SONIQ call failed or returned a result other than Okay."""


class SoniqConnectionLost(SoniqError):
    """SONIQ's DLL is answering with its "no value" numbers: the connection is not a working one."""


def _no_value(v) -> bool:
    """The DLL's answer when it has nothing to say: the largest int or the largest double
    (bench, 14 and 22 Dec: every reading, from a connection opened 0.2 s after the last closed)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and (v == 2147483647 or abs(v) > 1e300)


def _find_dll(path: Optional[str]) -> Path:
    name = "SoniqClient64.dll" if ctypes.sizeof(ctypes.c_void_p) == 8 else "SoniqClient.dll"
    candidates = [Path(path)] if path else [Path(d) / name for d in DEFAULT_DLL_DIRS]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"{name} not found (looked in: {', '.join(str(c) for c in candidates)}). "
        "Pass --dll with its full path; it ships with SONIQ 5.3 and later.")


class _DllBinding:
    """ctypes view of the DLL with the declared prototypes (stdcall)."""

    def __init__(self, dll_path: Path):
        self._dll = ctypes.WinDLL(str(dll_path))  # stdcall per the manual
        self._fns: dict[str, Callable] = {}

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._fns:
            restype, argtypes = _SIGNATURES[name]
            fn = getattr(self._dll, name)
            fn.restype = restype
            fn.argtypes = [_S if a == "s_out" else a for a in argtypes]
            s_out = [i for i, a in enumerate(argtypes) if a == "s_out"]

            if s_out:
                def call(*args, _fn=fn, _i=s_out[0]):
                    buf = ctypes.create_string_buffer(_STR_BUF)
                    full = list(args)
                    full.insert(_i, buf)
                    _fn(*full)
                    return buf.value.decode("latin-1")
            else:
                def call(*args, _fn=fn):
                    return _fn(*[a.encode("latin-1") if isinstance(a, str) else a for a in args])
            self._fns[name] = call
        return self._fns[name]


@dataclass
class Axes:
    """SONIQ axis indices (0-5) for the tank's X, Y and Z."""
    x: int
    y: int
    z: int

    def index(self, name: str) -> int:
        return {"x": self.x, "y": self.y, "z": self.z}[name.lower()]


@dataclass
class ScopeConfig:
    """Scope settings this prototype applies and reads back."""
    channel: int = 1
    coupling: str = "DC 1M"
    volts_per_div: float = 0.02
    inverted: bool = False
    bw_limited: bool = False
    timebase_us: float = 20.0
    delay_us: float = 0.0
    points: int = 10000
    #: None keeps what SONIQ already has (the bench may trigger on External or a channel)
    trigger_source: Optional[str] = None
    trigger_mode: str = "Normal"
    trigger_rising: Optional[bool] = None
    trigger_level_v: Optional[float] = None
    averaging: int = 1
    median: bool = False
    correlation: bool = False


@dataclass
class Waveform:
    """One digitized record, raw volts, with the settings it was taken at."""
    volts: np.ndarray
    timebase_us: float
    delay_us: float
    volts_per_div: float
    offset_to_first_div_us: float = 0.0
    soniq_params: dict = field(default_factory=dict)

    @property
    def dt_us(self) -> float:
        # SONIQ labels the record 0 .. 10 x timebase (manual 5.7, p. 47).
        return 10.0 * self.timebase_us / len(self.volts)

    def time_from_trigger_us(self) -> np.ndarray:
        """Tactual = Twf + total delay - TB + OS (manual 5.7, p. 47)."""
        t_wf = np.arange(len(self.volts)) * self.dt_us
        return t_wf + self.delay_us - self.timebase_us + self.offset_to_first_div_us

    def full_scale_v(self) -> float:
        return 5.0 * self.volts_per_div


class SoniqClient:
    """Typed wrapper around the SONIQ DLL; every call runs on one worker thread."""

    def __init__(self, dll=None, *, dll_path: Optional[str] = None, host: str = "localhost"):
        self._host = host
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="soniq")
        if dll is None:
            path = _find_dll(dll_path)
            logger.info("Loading %s", path)
            dll = self._exec.submit(_DllBinding, path).result()
        self.dll = dll
        self.axes: Optional[Axes] = None
        self.offset_to_first_div_us = 0.0
        self._saved_scope: Optional[str] = None
        self._saved_trigger_mode: Optional[str] = None
        self._capture_mode = "Normal"
        self._mode_now: Optional[str] = None
        #: scope channel the trigger is wired to (set to not inverted, 1x), if any
        self._trigger_channel: Optional[int] = None
        #: samples of the last record taken; a new record identical to it is stale
        self.last_volts: Optional[np.ndarray] = None

    # -- plumbing ---------------------------------------------------
    def call(self, name: str, *args):
        out = self._exec.submit(lambda: getattr(self.dll, name)(*args)).result()
        if name.startswith("Get") and _no_value(out):
            raise SoniqConnectionLost(f"SONIQ answered {name} with {out:g}, its \"no value\": the connection to "
                                      "SONIQ is lost")
        return out

    def _open(self) -> None:
        """Open the connection and see that SONIQ answers with real values; if not, close it, wait
        and open it again."""
        import time
        for wait in (*RECONNECT_WAITS_S, None):
            if not self.call("OpenSoniqConnection", self._host):
                raise SoniqError(f"OpenSoniqConnection({self._host!r}) failed: is Soniq.exe running "
                                 "and no other client connected?")
            try:
                self.call("GetScopeTimebase")
                if self.call("GetScopeTriggerMode"):
                    return
                bad = "SONIQ gives no trigger mode"
            except SoniqConnectionLost as e:
                bad = str(e)
            self.call("CloseSoniqConnection")
            if wait is None:
                raise SoniqConnectionLost(f"{bad}, also after {len(RECONNECT_WAITS_S)} reconnections")
            logger.warning("%s; connecting again in %g s", bad, wait)
            time.sleep(wait)

    def __enter__(self):
        try:
            self._open()
        except BaseException:
            self._exec.shutdown(wait=True)
            raise
        self.axes = Axes(self.call("GetOrientationXAxis"), self.call("GetOrientationYAxis"),
                         self.call("GetOrientationZAxis"))
        self._save_scope_state()
        self.last_volts = self._held_volts()
        return self

    def __exit__(self, *exc):
        try:
            self._restore_scope_state()
            self.call("CloseSoniqConnection")
        finally:
            self._exec.shutdown(wait=True)

    def _held_volts(self) -> Optional[np.ndarray]:
        """The record SONIQ holds now (from before this connection), if any."""
        def work():
            n = self.dll.GetWaveformPoints()
            if not 0 < n <= MAX_FETCH_POINTS:
                return None
            buf = (ctypes.c_double * n)()
            self.dll.GetWaveformData(buf, n)
            return np.frombuffer(buf, dtype=np.float64).copy()
        try:
            return self._exec.submit(work).result()
        except Exception:  # noqa: BLE001 - only used to spot a stale record later
            return None

    def _save_scope_state(self) -> None:
        """Keep SONIQ's scope settings so they can be put back before disconnecting.

        On closing the connection SONIQ takes the scope back and keeps acquiring
        with whatever settings it then has. Left in Normal trigger mode with no
        trigger coming, it stops with "oscilloscope timed out" and refuses the
        next connection until it is restarted.
        """
        import os
        import tempfile
        import time
        self._saved_trigger_mode = self.call("GetScopeTriggerMode")
        path = os.path.join(tempfile.gettempdir(), f"soniq_scope_before_{time.strftime('%Y%m%d-%H%M%S')}.txt")
        if self.call("SaveScopeSettings", path):
            self._saved_scope = path
        else:
            logger.warning("SaveScopeSettings(%s) failed; only the trigger mode will be restored", path)
        logger.info("SONIQ scope settings saved to %s (trigger mode %s); restored on disconnect",
                    self._saved_scope, self._saved_trigger_mode)

    def _restore_scope_state(self) -> None:
        try:
            if self._saved_scope and not self.call("LoadScopeSettings", self._saved_scope):
                logger.warning("LoadScopeSettings(%s) failed", self._saved_scope)
            if self._saved_trigger_mode:
                self.call("SetScopeTriggerMode", self._saved_trigger_mode)
            if self._trigger_channel is not None:  # a correction, not a preference: keep it
                self._set_channel(self._trigger_channel, inverted=False, probe=1.0)
            logger.info("SONIQ scope settings restored (trigger mode %s)", self.call("GetScopeTriggerMode"))
        except Exception as e:  # noqa: BLE001 - still close the connection
            logger.warning("could not restore SONIQ scope settings: %s", e)

    @staticmethod
    def check(result: int, what: str) -> None:
        if int(result) != 1:
            raise SoniqError(f"{what} returned {result} ({RESULT_CODES.get(int(result), '?')})")

    # -- information ------------------------------------------------
    def info(self) -> dict:
        c = self.call
        axes = self.axes
        out = {
            "client_version": c("GetSoniqClientVersion"),
            "soniq_version": c("GetSoniqVersion"),
            "soniq_serial": c("GetSoniqSerialNumber"),
            "positioner_model": c("GetPositionerModel"),
            "positioner_serial": c("GetPositionerSerial"),
            "axis_count": c("GetPositionerAxisCount"),
            "axes": {"x": axes.x, "y": axes.y, "z": axes.z} if axes else None,
            "use_machine_coordinates": bool(c("GetUseMachineCoordinates")),
            "scope_model": c("GetScopeModel"),
            "scope_serial": c("GetScopeSerial"),
            "scope_connected": bool(c("GetScopeConnected")),
            "hydrophone_model": c("GetHydrophoneModel"),
            "hydrophone_serial": c("GetHydrophoneSerial"),
            "preamp_model": c("GetPreampModel"),
            "hydrophone_file": c("GetHydrophoneFileName"),
            "hydrophone_table_valid": bool(c("GetHydrophoneTabDataValid")),
            "hydrophone_inverted": bool(c("GetHydrophoneInverted")),
            "xdcr_freq_MHz": c("GetXdcrFreqMHz"),
            "hydrophone_V_per_MPa": c("GetHydrophoneVperMPa"),
            "temperature_C": c("GetTemperature"),
            "velocity_m_per_s": c("GetVelocity"),
            "distance_tracking": bool(c("GetDistanceTrackingEnabled")),
        }
        if axes:
            out["axis_names"] = {k: c("GetPositionerAxisName", i) for k, i in out["axes"].items()}
            out["position_mm"] = self.position()
            out["limits_mm"] = {k: (c("GetPositionerLowLimit", i), c("GetPositionerHighLimit", i))
                                for k, i in out["axes"].items()}
        out["scope"] = self.read_scope()
        return out

    def read_scope(self, channel: int = 1) -> dict:
        c = self.call
        return {
            "coupling": c("GetScopeCoupling", channel),
            "volts_per_div": c("GetScopeSensitivity", channel),
            "offset_v": c("GetScopeOffset", channel),
            "inverted": bool(c("GetScopeInverted", channel)),
            "probe": c("GetScopeProbe", channel),
            "bw_limited": bool(c("GetScopeBWLimited", channel)),
            "timebase_us": c("GetScopeTimebase"),
            "delay_us": c("GetScopeDelay"),
            "points": c("GetScopePoints"),
            "max_points": c("GetScopeMaxPoints"),
            "wf_source": c("GetScopeWFSource"),
            "averaging": c("GetScopeWFAveraging"),
            "average_on": bool(c("GetScopeWFAverage")),
            "median": bool(c("GetScopeMedianWF")),
            "correlation": bool(c("GetScopeUseCorrelation")),
            "trigger_source": c("GetScopeTriggerSource"),
            "trigger_mode": c("GetScopeTriggerMode"),
            "trigger_rising": bool(c("GetScopeTriggerSlope")),
            "trigger_level_v": c("GetScopeTriggerLevel"),
            "autoscale": bool(c("GetWaveformAutoscale")),
        }

    # -- configuration ---------------------------------------------
    def configure(self, cfg: ScopeConfig, *, freq_MHz: float, prf_Hz: float) -> dict:
        """Apply ``cfg`` and the measurement setup, then read everything back.

        Returns the read-back dict and a list of mismatches under
        ``"mismatches"`` (empty when SONIQ took every setting).
        """
        c, ch = self.call, cfg.channel
        c("SetDistanceTrackingEnabled", False)
        c("SetHydrophoneInverted", False)
        c("SetXdcrFreqMHz", freq_MHz)
        c("SetXdcrPRFHz", prf_Hz)
        c("SetScopeWFSource", ch)
        c("SetScopeCoupling", ch, cfg.coupling)
        c("SetScopeSensitivity", ch, cfg.volts_per_div)
        c("SetScopeOffset", ch, 0.0)
        # the hydrophone preamp drives the BNC directly: 1x
        self._set_channel(ch, inverted=cfg.inverted, probe=1.0)
        c("SetScopeBWLimited", ch, cfg.bw_limited)
        c("SetScopeTimebase", cfg.timebase_us)
        c("SetScopeDelay", cfg.delay_us)
        c("SetScopePoints", cfg.points)
        if cfg.trigger_source is not None:
            c("SetScopeTriggerSource", cfg.trigger_source)
        c("SetScopeTriggerMode", cfg.trigger_mode)
        self._capture_mode = self._mode_now = cfg.trigger_mode
        if cfg.trigger_rising is not None:
            c("SetScopeTriggerSlope", cfg.trigger_rising)
        if cfg.trigger_level_v is not None:
            c("SetScopeTriggerLevel", cfg.trigger_level_v)
        c("SetScopeWFAverage", cfg.averaging > 1)
        c("SetScopeWFAveraging", max(1, cfg.averaging))
        c("SetScopeMedianWF", cfg.median)
        c("SetScopeUseCorrelation", cfg.correlation)
        c("SetWaveformAutoscale", False)
        # A trigger on a scope channel: SONIQ has defaulted channel B to inverted
        # and a 10x probe (bench, 8 Dec). Inverted, a rising-edge trigger fires on
        # the console pulse's falling edge; 10x, the level is a tenth of what it says.
        trig_src = str(c("GetScopeTriggerSource"))
        trig_ch = int(trig_src[-1]) if trig_src.lower().startswith("channel") else None
        if trig_ch is not None and trig_ch != ch:
            self._set_channel(trig_ch, inverted=False, probe=1.0)
            self._trigger_channel = trig_ch
        rb = self.read_scope(ch)
        if trig_ch is not None and trig_ch != ch:
            rb["trigger_channel_inverted"] = bool(c("GetScopeInverted", trig_ch))
            rb["trigger_channel_probe"] = c("GetScopeProbe", trig_ch)
        rb["hydrophone_inverted"] = bool(c("GetHydrophoneInverted"))
        rb["distance_tracking"] = bool(c("GetDistanceTrackingEnabled"))
        rb["xdcr_freq_MHz"] = c("GetXdcrFreqMHz")
        rb["hydrophone_V_per_MPa"] = c("GetHydrophoneVperMPa")
        want = {
            "coupling": cfg.coupling, "inverted": cfg.inverted, "bw_limited": cfg.bw_limited,
            "probe": 1.0,
            "trigger_mode": cfg.trigger_mode,
            "hydrophone_inverted": False, "distance_tracking": False,
        }
        if cfg.trigger_source is not None:
            want["trigger_source"] = cfg.trigger_source
        if "trigger_channel_inverted" in rb:
            want.update(trigger_channel_inverted=False, trigger_channel_probe=1.0)
        mism = [f"{k}: wanted {v!r}, SONIQ has {rb[k]!r}" for k, v in want.items()
                if str(rb[k]).lower() != str(v).lower()]
        for k, v, tol in (("timebase_us", cfg.timebase_us, 0.01), ("delay_us", cfg.delay_us, 0.01),
                          ("volts_per_div", cfg.volts_per_div, 0.01), ("xdcr_freq_MHz", freq_MHz, 1e-6)):
            if abs(rb[k] - v) > tol * max(1.0, abs(v)):
                mism.append(f"{k}: wanted {v!r}, SONIQ has {rb[k]!r} (scope may round)")
        if rb["points"] != cfg.points:
            mism.append(f"points: wanted {cfg.points}, SONIQ has {rb['points']}")
        if str(rb["trigger_source"]).lower() == f"channel{ch}":
            mism.append(f"trigger_source is {rb['trigger_source']}, the hydrophone channel: "
                        "trigger on External or the channel wired to the console trigger output")
        rb["mismatches"] = mism
        logger.info("SONIQ trigger: source %s, mode %s, level %s V, %s slope%s%s", rb["trigger_source"],
                    rb["trigger_mode"], rb["trigger_level_v"], "rising" if rb["trigger_rising"] else "falling",
                    "" if cfg.trigger_source else " (kept from SONIQ)",
                    f"; channel {trig_ch} set to not inverted, 1x probe (reads "
                    f"{'inverted' if rb['trigger_channel_inverted'] else 'not inverted'}, "
                    f"{rb['trigger_channel_probe']:g}x)" if "trigger_channel_inverted" in rb else "")
        self.idle()
        return rb

    def _set_channel(self, ch: int, *, inverted: bool, probe: float) -> None:
        """Set a channel's inversion and probe factor, writing only what differs.

        Bench, 8 Dec: after writing these SONIQ came back at 8 bits where it had
        been at 14; the PicoScope is likely re-opened at its default resolution.
        """
        if bool(self.call("GetScopeInverted", ch)) != bool(inverted):
            logger.info("SONIQ channel %d: inverted -> %s", ch, inverted)
            self.call("SetScopeInverted", ch, bool(inverted))
        if abs(float(self.call("GetScopeProbe", ch)) - probe) > 1e-9:
            logger.info("SONIQ channel %d: probe %gx -> %gx", ch, self.call("GetScopeProbe", ch), probe)
            self.call("SetScopeProbe", ch, float(probe))

    # Trigger mode: Normal only while records are being taken. Left in Normal
    # between batches (a move, a new pulse: about 9 s on the bench, 8 Dec), SONIQ's
    # own acquisition waits for a trigger that never comes and times out.
    def capture_mode(self) -> None:
        if self._mode_now != self._capture_mode:
            self.call("SetScopeTriggerMode", self._capture_mode)
            self._mode_now = self._capture_mode

    def idle(self) -> None:
        """Put the scope in Auto between batches of records."""
        if self._mode_now != "Auto":
            self.call("SetScopeTriggerMode", "Auto")
            self._mode_now = "Auto"

    # -- motion -----------------------------------------------------
    def position(self) -> dict:
        a = self.axes
        return {k: self.call("GetPosition", i) for k, i in (("x", a.x), ("y", a.y), ("z", a.z))}

    def move_abs(self, **target_mm: float) -> dict:
        """Move the axes that are not already at their target (within 1 um). Each
        PositionerMoveAbs blocks through its own start and settle even for a zero move, so a
        map point, which changes one axis, makes one move instead of three."""
        here = self.position()
        for k, v in target_mm.items():
            if abs(float(v) - float(here[k])) > 1e-3:
                self.call("PositionerMoveAbs", self.axes.index(k), float(v))
        return self.position()

    def move_rel(self, **delta_mm: float) -> dict:
        for k, v in delta_mm.items():
            self.call("PositionerMoveRel", self.axes.index(k), float(v))
        return self.position()

    def set_position_label(self, axis: str, value_mm: float) -> None:
        """Relabel the current position on ``axis`` (no motion), like Position / Apply."""
        self.call("SetPosition", self.axes.index(axis), float(value_mm))

    def use_machine_coordinates(self) -> None:
        """SONIQ's machine axes, with its X/Y beam angles zeroed. VER-14 works in machine axes: beam
        coordinates set through the DLL read back as set but do not tilt the stage's moves, and
        SONIQ's own dialog still shows Machine Coordinates (bench, 10 Dec)."""
        self.call("SetUseMachineCoordinates", True)
        self.call("SetXAngle", 0.0)
        self.call("SetYAngle", 0.0)

    # -- acquisition ------------------------------------------------
    def digitize_async(self) -> Future:
        """Start DigitizeWaveform on the worker thread; it returns when the scope triggers."""
        return self._exec.submit(self.dll.DigitizeWaveform)

    def waveform_points(self) -> int:
        """Points in SONIQ's current record; 0 when DigitizeWaveform returned without a trigger."""
        return int(self.call("GetWaveformPoints"))

    def fetch_waveform(self, *, soniq_params=(PARAM_PNP, PARAM_PPP)) -> Waveform:
        def work():
            n = self.dll.GetWaveformPoints()
            if n <= 0:
                raise SoniqError("SONIQ holds no waveform (0 points): the scope did not trigger")
            if _no_value(n):
                raise SoniqConnectionLost("SONIQ answered with no value for its record's length: the connection to "
                                          "SONIQ is lost")
            if n > MAX_FETCH_POINTS:
                raise SoniqError(f"SONIQ holds a {n}-point record; reading back more than {MAX_FETCH_POINTS} "
                                 "points has crashed SONIQ, so it is not read. Set fewer points per record")
            buf = (ctypes.c_double * n)()
            self.dll.GetWaveformData(buf, n)
            params = {}
            for p in soniq_params:
                try:
                    params[p] = float(self.dll.WaveformCalculate(p))
                except Exception as e:  # noqa: BLE001 - report, keep the data
                    params[p] = f"error: {e}"
            return Waveform(
                volts=np.frombuffer(buf, dtype=np.float64).copy(),
                timebase_us=self.dll.GetScopeTimebase(),
                delay_us=self.dll.GetScopeDelay(),
                volts_per_div=self.dll.GetScopeSensitivity(self.dll.GetScopeWFSource()),
                offset_to_first_div_us=self.offset_to_first_div_us,
                soniq_params=params,
            )
        return self._exec.submit(work).result()

    def save_as(self, path: str) -> None:
        self.check(self.call("SaveFileAs", str(path)), f"SaveFileAs({path})")

    def scan_1d(self, *, axis: str, start_mm: float, end_mm: float, points: int,
                params=(PARAM_PNP, PARAM_PPP), record_waveforms: bool = True,
                pause_ms: int = 0, real_time_plotting: bool = False) -> dict:
        """Run SONIQ's own 1D scan and return its parameter columns (positions are SONIQ's labels).
        A line is a 1D scan: a 2D scan with one point on its second axis is refused (InvalidIncrement)."""
        def work():
            d = self.dll
            d.Set1DScanAxis(self.axes.index(axis))
            d.Set1DScanPoints(int(points))
            d.Set1DScanStart(float(start_mm))
            d.Set1DScanEnd(float(end_mm))
            d.Set1DScanPause(int(pause_ms))
            d.Set1DScanAfterScan("GoBack")
            d.Set1DScanAutoScale(False)
            d.Set1DScanRealTimePlotting(bool(real_time_plotting))
            d.Set1DScanRecordWaveforms(bool(record_waveforms))
            d.Clear1DScanParameters()
            for p in params:
                d.Add1DScanParameter(p)
            result = d.Start1DScan()
            n = d.Get1DScanPoints()
            pos = np.array([d.Get1DScanPosition(i) for i in range(n)])
            cols = {}
            for k, p in enumerate(params):
                d.Set1DScanSelected(k)
                cols[p] = np.array([d.Get1DScanDataPoint(i) for i in range(n)])
            return result, pos, cols
        result, pos, cols = self._exec.submit(work).result()
        self.check(result, "Start1DScan")
        return {"position_mm": pos, "columns": cols}


    def scan_2d(self, *, first_axis: str, first_mm: tuple[float, float], first_points: int,
                second_axis: str, second_mm: tuple[float, float], second_points: int,
                params=(PARAM_PNP, PARAM_PPP, PARAM_PII), record_waveforms: bool = True,
                pause_ms: int = 0, real_time_plotting: bool = False) -> dict:
        """Run SONIQ's own 2D scan (the transmitter must be free-running) and return its
        parameter grids, indexed [first, second]. SONIQ moves the first axis in the outer loop.
        Positions are SONIQ's position labels, as move_abs uses. The waveforms, if recorded,
        go only into SONIQ's file: save it with save_as and read it with read_soniq_file."""
        def work():
            d = self.dll
            d.Set2DScanFirstAxis(self.axes.index(first_axis))
            d.Set2DScanSecondAxis(self.axes.index(second_axis))
            d.Set2DScanFirstPoints(int(first_points))
            d.Set2DScanSecondPoints(int(second_points))
            d.Set2DScanFirstStart(float(first_mm[0]))
            d.Set2DScanFirstEnd(float(first_mm[1]))
            d.Set2DScanSecondStart(float(second_mm[0]))
            d.Set2DScanSecondEnd(float(second_mm[1]))
            d.Set2DScanPause(int(pause_ms))
            d.Set2DScanAfterScan("GoBack")
            d.Set2DScanAutoScale(False)
            d.Set2DScanElliptical(False)
            d.Set2DScanRealTimePlotting(bool(real_time_plotting))
            d.Set2DScanRecordWaveforms(bool(record_waveforms))
            for name in ("Set2DScanRecordPressureWaveforms", "Set2DScanSaveWaveforms"):
                try:
                    getattr(d, name)(bool(record_waveforms))
                except AttributeError:
                    logger.info("SONIQ's DLL has no %s: set that box in the 2D scan dialog", name)
            d.Clear2DScanParameters()
            for p in params:
                d.Add2DScanParameter(p)
            result = d.Start2DScan()
            n1, n2 = d.Get2DScanFirstPoints(), d.Get2DScanSecondPoints()
            pos1 = np.array([d.Get2dScanFirstPosition(i) for i in range(n1)])
            pos2 = np.array([d.Get2dScanSecondPosition(j) for j in range(n2)])
            grids = {}
            for k, p in enumerate(params):
                d.Set2DScanSelected(k)
                grids[p] = np.array([[d.Get2DScanDataPoint(i, j) for j in range(n2)] for i in range(n1)])
            return result, pos1, pos2, grids
        result, pos1, pos2, grids = self._exec.submit(work).result()
        self.check(result, "Start2DScan")
        return {"first_axis": first_axis, "second_axis": second_axis, "first_mm": pos1, "second_mm": pos2,
                "grids": grids}


def read_soniq_file(path) -> dict[str, list[list[str]]]:
    """A SONIQ data file (tab-separated text, manual 11.2) as {section name: rows of fields}."""
    sections: dict[str, list[list[str]]] = {}
    cur = None
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if line.startswith("[") and line.rstrip().endswith("]"):
            cur = line.strip()[1:-1]
            sections[cur] = []
        elif cur is not None and line.strip():
            sections[cur].append(line.split("\t"))
    return sections


def soniq_scan_flags(sections: dict, section: str = "2D Scan") -> dict[str, str]:
    """The waveform switches a SONIQ scan file was saved with (Record Waveforms, Record Pressure
    Waveforms, Save Waveforms), as written in its scan section."""
    keys = ("Record Waveforms", "Record Pressure Waveforms", "Save Waveforms")
    return {r[0]: r[1].strip() for r in sections.get(section, []) if len(r) > 1 and r[0] in keys}


def soniq_2d_grids(sections: dict) -> dict[str, dict]:
    """The parameter grids of a SONIQ 2D scan file: {parameter: {first_mm, second_mm, values}}.
    Each "[2D Scan Data n]" has the second-axis positions across the top and the first-axis
    position at the start of each row (as SONIQ 5.2 writes them)."""
    names = {}
    for row in sections.get("2D Scan", []):
        m = re.match(r"Parameter (\d+)$", row[0])
        if m and len(row) > 1:
            names[int(m.group(1))] = row[1]
    out = {}
    for name, rows in sections.items():
        m = re.match(r"2D Scan Data (\d+)$", name)
        if not m or not rows:
            continue
        second = np.array([float(v) for v in rows[0][1:] if v.strip()])
        first = np.array([float(r[0]) for r in rows[1:]])
        vals = np.array([[float(v) for v in r[1:1 + second.size]] for r in rows[1:]])
        out[names.get(int(m.group(1)), f"parameter {m.group(1)}")] = {
            "first_mm": first, "second_mm": second, "values": vals}
    return out


_LATE_ARMS = 0  # records that needed a refire, this process


def capture_shot(soniq: SoniqClient, fire: Callable[[], None], *, arm_delay_s: float = 0.2,
                 refire_after_s: float = 0.5, max_fires: int = 8, max_rearms: int = 3,
                 timeout_s: float = 10.0) -> tuple[Waveform, dict]:
    """Arm the scope, fire the transmitter, and fetch a fresh record.

    DigitizeWaveform blocks until the scope triggers, so it runs on the
    SONIQ worker thread while this thread waits ``arm_delay_s`` and fires.
    If the record has not arrived ``refire_after_s`` after a fire (the
    pulse came before the scope was armed), it fires again, up to
    ``max_fires`` pulses per arm. The default 8 keeps firing for about 4 s,
    inside SONIQ's own wait of about 5 s: if SONIQ's wait runs out it
    reports "oscilloscope timed out" and its scope stops until restarted.

    A record that is empty, flat (every sample the same: the scope is not
    acquiring) or bit-for-bit the previous record (SONIQ handed the old one
    back) is not a measurement: the scope is re-armed, up to ``max_rearms``
    times. Returns the waveform and timing details.
    """
    import time

    soniq.capture_mode()
    t0 = time.perf_counter()
    fire_times: list[float] = []
    rejected: list[dict] = []
    while True:
        t_arm = time.perf_counter() - t0
        # Clear first: SONIQ can return from DigitizeWaveform without acquiring and
        # leave the previous record in place (bench, 8 Dec).
        soniq.call("ClearWaveform")
        fut = soniq.digitize_async()
        time.sleep(arm_delay_s)
        fires_before = len(fire_times)
        while not fut.done() and len(fire_times) - fires_before < max_fires:
            fire()
            fire_times.append(time.perf_counter() - t0)
            try:
                fut.result(timeout=refire_after_s)
            except TimeoutError:
                pass
        try:
            fut.result(timeout=max(0.0, timeout_s - (time.perf_counter() - t0)))
        except TimeoutError as e:
            raise SoniqError(f"no record after {len(fire_times)} fires") from e
        fires_this_arm = len(fire_times) - fires_before
        if fires_this_arm > 1:
            global _LATE_ARMS
            _LATE_ARMS += 1
            (logger.info if _LATE_ARMS in (1, 10, 100, 1000) else logger.debug)(
                "scope armed late: this record needed %d fires (%.1f s after arming)%s", fires_this_arm,
                fire_times[-1] - t_arm, f"; {_LATE_ARMS} records so far (shown at 1, 10, 100, 1000)"
                if _LATE_ARMS > 1 else "")
        reason = None
        wf = None
        if soniq.waveform_points() <= 0:
            reason = "empty"
        else:
            # GetScopePoints is the requested count; the PicoScope returns what its
            # sample rate allows (bench: 1389 asked, 1250 taken), so the point count
            # says nothing about freshness. The samples do.
            wf = soniq.fetch_waveform()
            if np.ptp(wf.volts) == 0.0:
                reason = "flat"
            elif soniq.last_volts is not None and np.array_equal(wf.volts, soniq.last_volts):
                reason = "repeat"
        if reason is None:
            soniq.last_volts = wf.volts.copy()
            break
        bad = {"reason": reason, "armed_at_s": round(t_arm, 3),
               "returned_at_s": round(time.perf_counter() - t0, 3), "fires_this_arm": fires_this_arm}
        rejected.append(bad)
        logger.warning("SONIQ returned %s: %s; re-arming", _REJECT_TEXT[reason], bad)
        if len(rejected) >= max_rearms:
            raise SoniqError(f"SONIQ returned {len(rejected)} unusable record(s) after "
                             f"{len(fire_times)} fire(s); {_reject_hint(rejected)}. Details: {rejected}")
    return wf, {"fires": len(fire_times), "fire_times_s": fire_times, "empty_records": rejected,
                "record_s": time.perf_counter() - t0, "arm_delay_s": arm_delay_s}


_REJECT_TEXT = {
    "empty": "an empty record (no trigger)",
    "flat": "a flat record (every sample the same)",
    "repeat": "the previous record again",
}


def _reject_hint(rejected: list[dict]) -> str:
    reasons = {r["reason"] for r in rejected}
    if "flat" in reasons:
        return ("SONIQ's scope has stopped acquiring. Look for an 'oscilloscope timed out' message "
                "in SONIQ: close it, restart SONIQ if the scope stays stopped, then rerun")
    if "repeat" in reasons:
        return ("SONIQ keeps handing back the previous record instead of a new one: check that the "
                "scope is running in SONIQ and restart SONIQ if it is stuck")
    if all(r["fires_this_arm"] == 0 for r in rejected):
        return ("SONIQ returned before any pulse was fired, so it is not waiting for a trigger: "
                "check trigger mode Normal and the trigger source in SONIQ")
    return ("pulses were fired but SONIQ saw no trigger: check the console trigger-out "
            "cable to the input SONIQ triggers on (External or a channel), and the "
            "trigger source, level and slope; --trigger-source picks the input")


class FakeSoniq:
    """Python stand-in for the DLL: a 3-axis positioner and a scope that
    returns a synthetic burst once :meth:`fire` is called after arming.

    ``signal_fn(t_from_trigger_us, position_mm) -> volts`` supplies the record.
    """

    def __init__(self, signal_fn: Callable[[np.ndarray, dict], np.ndarray], *,
                 v_per_mpa: float = 0.05, arm_latency_s: float = 0.05,
                 empty_after_s: Optional[float] = None):
        self.signal_fn = signal_fn
        self.v_per_mpa = v_per_mpa
        self.arm_latency_s = arm_latency_s
        #: like the real SONIQ: return an empty record if no trigger within this time
        self.empty_after_s = empty_after_s
        #: imitate a SONIQ that ignores ClearWaveform and returns the old record
        self.stale = False
        #: imitate a SONIQ whose scope has stopped ("oscilloscope timed out"):
        #: DigitizeWaveform returns at once with a record of zeros
        self.flat = False
        self.pos = {0: 0.0, 1: 0.0, 2: 50.0}
        self.label_off: dict = {}
        self.scope = dict(coupling="DC 1M", vdiv=0.02, inverted=False, bw=False, tb=20.0, delay=0.0,
                          points=10000, src=1, avg=1, avg_on=False, median=False, corr=False,
                          tsrc="External", tmode="Normal", slope=True, level=1.0)
        self.hyd_inverted = True
        #: per-channel settings; unset channels read as SONIQ's bad defaults (inverted, 10x)
        self.chan: dict = {}
        #: digitizer resolution to imitate (None: no quantization)
        self.bits: Optional[int] = None
        self.dist_track = True
        self.freq = 1.0
        self.prf = 0.0
        self._armed = threading.Event()
        self._fired = threading.Event()
        self._record = None
        self.connected = False
        #: the transmitter is free-running: the scope triggers without a fire
        self.free_running = False

    # trigger side, called by the fake transmitter
    def fire(self):
        if self._armed.is_set():
            self._fired.set()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in _SIGNATURES:
            raise AttributeError(f"FakeSoniq has no {name}")
        raise AttributeError(f"FakeSoniq does not implement {name}")

    def _record_now(self):
        s = self.scope
        n = s["points"]
        t = np.arange(n) * (10 * s["tb"] / n) + s["delay"] - s["tb"]
        v = self.signal_fn(t, {"x": self.pos[0], "y": self.pos[1], "z": self.pos[2]})
        if s["inverted"]:
            v = -v
        fs = 5 * s["vdiv"]
        v = np.clip(v, -fs, fs)
        if self.bits:
            lsb = 2 * fs / 2 ** self.bits
            v = np.round(v / lsb) * lsb
        return v

    # connection
    def OpenSoniqConnection(self, host): self.connected = True; return True
    def CloseSoniqConnection(self): self.connected = False; return True
    def GetSoniqClientVersion(self): return "fake"
    def GetSoniqVersion(self): return "5.3-fake"
    def GetSoniqSerialNumber(self): return "0"
    # positioner
    def GetPositionerModel(self): return "fake"
    def GetPositionerSerial(self): return "0"
    def GetPositionerAxisCount(self): return 3
    def GetPositionerAxisName(self, i): return "xyz"[i]
    def GetPositionerLowLimit(self, i): return -100.0
    def GetPositionerHighLimit(self, i): return 100.0
    def GetOrientationXAxis(self): return 0
    def GetOrientationYAxis(self): return 1
    def GetOrientationZAxis(self): return 2
    # pos is the physical stage position (what the field sees); SONIQ shows and
    # moves in labels, pos + label_off. SetPosition relabels without moving.
    angles = (0.0, 0.0)
    machine = True

    def GetUseMachineCoordinates(self): return self.machine
    def SetUseMachineCoordinates(self, v): self.machine = bool(v)
    def SetXAngle(self, v): self.angles = (float(v), self.angles[1])
    def GetXAngle(self): return self.angles[0]
    def SetYAngle(self, v): self.angles = (self.angles[0], float(v))
    def GetYAngle(self): return self.angles[1]
    def GetZAngle(self): return 0.0
    def GetPosition(self, i): return self.pos[i] + self.label_off.get(i, 0.0)
    def SetPosition(self, i, v): self.label_off[i] = v - self.pos[i]
    def PositionerMoveAbs(self, i, v): self.pos[i] = v - self.label_off.get(i, 0.0)
    def PositionerMoveRel(self, i, v): self.pos[i] += v
    # scope
    def GetScopeModel(self): return "PS5244A-fake"
    def GetScopeSerial(self): return "0"
    def GetScopeConnected(self): return True
    def SetScopeSensitivity(self, ch, v): self.scope["vdiv"] = v
    def GetScopeSensitivity(self, ch): return self.scope["vdiv"]
    def SetScopeOffset(self, ch, v): pass
    def GetScopeOffset(self, ch): return 0.0
    def SetScopeCoupling(self, ch, v): self.scope["coupling"] = v
    def GetScopeCoupling(self, ch): return self.scope["coupling"]
    def SetScopeBWLimited(self, ch, v): self.scope["bw"] = bool(v)
    def GetScopeBWLimited(self, ch): return self.scope["bw"]
    def SetScopeInverted(self, ch, v):
        self.chan.setdefault(ch, {})["inverted"] = bool(v)
        if ch == self.scope["src"]:
            self.scope["inverted"] = bool(v)
    def GetScopeInverted(self, ch):
        return self.scope["inverted"] if ch == self.scope["src"] else self.chan.get(ch, {}).get("inverted", True)
    def SetScopeProbe(self, ch, v): self.chan.setdefault(ch, {})["probe"] = float(v)
    def GetScopeProbe(self, ch): return self.chan.get(ch, {}).get("probe", 10.0)
    def SetScopeTimebase(self, v): self.scope["tb"] = v
    def GetScopeTimebase(self): return self.scope["tb"]
    def SetScopeDelay(self, v): self.scope["delay"] = v
    def GetScopeDelay(self): return self.scope["delay"]
    def SetScopePoints(self, v): self.scope["points"] = int(v)
    def GetScopePoints(self): return self.scope["points"]
    def GetScopeMaxPoints(self): return 1_000_000
    def SetScopeWFSource(self, v): self.scope["src"] = v
    def GetScopeWFSource(self): return self.scope["src"]
    def SetScopeWFAveraging(self, v): self.scope["avg"] = v
    def GetScopeWFAveraging(self): return self.scope["avg"]
    def SetScopeWFAverage(self, v): self.scope["avg_on"] = bool(v)
    def GetScopeWFAverage(self): return self.scope["avg_on"]
    def SetScopeMedianWF(self, v): self.scope["median"] = bool(v)
    def GetScopeMedianWF(self): return self.scope["median"]
    def SetScopeUseCorrelation(self, v): self.scope["corr"] = bool(v)
    def GetScopeUseCorrelation(self): return self.scope["corr"]
    def SetScopeTriggerSource(self, v): self.scope["tsrc"] = v
    def GetScopeTriggerSource(self): return self.scope["tsrc"]
    def SetScopeTriggerMode(self, v): self.scope["tmode"] = v
    def GetScopeTriggerMode(self): return self.scope["tmode"]
    def SetScopeTriggerSlope(self, v): self.scope["slope"] = bool(v)
    def GetScopeTriggerSlope(self): return self.scope["slope"]
    def SetScopeTriggerLevel(self, v): self.scope["level"] = v
    def GetScopeTriggerLevel(self): return self.scope["level"]
    def SaveScopeSettings(self, p):
        self._scope_files = getattr(self, "_scope_files", {})
        self._scope_files[p] = (dict(self.scope), {k: dict(v) for k, v in self.chan.items()})
        return True

    def LoadScopeSettings(self, p):
        saved = getattr(self, "_scope_files", {}).get(p)
        if saved is None:
            return False
        self.scope = dict(saved[0])
        self.chan = {k: dict(v) for k, v in saved[1].items()}
        return True
    # setup
    def SetXdcrFreqMHz(self, v): self.freq = v
    def GetXdcrFreqMHz(self): return self.freq
    def SetXdcrPRFHz(self, v): self.prf = v
    def GetXdcrPRFHz(self): return self.prf
    def GetHydrophoneModel(self): return "HNR-0500-fake"
    def GetHydrophoneSerial(self): return "0000"
    def GetPreampModel(self): return ""
    def GetHydrophoneFileName(self): return "fake.txt"
    def GetHydrophoneTabDataValid(self): return True
    def GetHydrophoneVperMPa(self): return self.v_per_mpa
    def GetHydrophoneInverted(self): return self.hyd_inverted
    def SetHydrophoneInverted(self, v): self.hyd_inverted = bool(v)
    def HydrophoneReadTXT(self, p): pass
    def GetHydrophoneCalDate(self): return 0.0
    def GetTemperature(self): return 22.0
    def GetVelocity(self): return 1488.3
    def GetDistanceTrackingEnabled(self): return self.dist_track
    def SetDistanceTrackingEnabled(self, v): self.dist_track = bool(v)
    # waveform
    def SetWaveformAutoscale(self, v): pass
    def GetWaveformAutoscale(self): return False
    def ClearWaveform(self):
        if not self.stale:
            self._record = None
    def GetDataValid(self): return self._record is not None
    def GetDataType(self): return "Waveform"

    def DigitizeWaveform(self):
        import time
        if self.stale and self._record is not None:
            return
        if self.flat:
            self._record = np.zeros(self.scope["points"])
            return
        self._fired.clear()
        time.sleep(self.arm_latency_s)
        self._armed.set()
        if self.free_running:
            self._fired.set()
        ok = self._fired.wait(timeout=5.0 if self.empty_after_s is None else self.empty_after_s)
        self._armed.clear()
        if not ok:
            if self.empty_after_s is not None:
                self._record = None
                return
            raise SoniqError("fake scope timed out")
        n = int(self.scope.get("avg", 1)) if self.scope.get("avg_on") else 1
        # SONIQ's averaging: n triggers per record (one fire here stands for all n pulses).
        self._record = np.mean([self._record_now() for _ in range(max(1, n))], axis=0)

    def GetWaveformPoints(self): return 0 if self._record is None else len(self._record)

    def GetWaveformData(self, buf, n):
        for i in range(n):
            buf[i] = float(self._record[i])

    def WaveformCalculate(self, p):
        v = self._record
        if p == PARAM_PNP:
            return float(-v.min()) / self.v_per_mpa
        if p == PARAM_PPP:
            return float(v.max()) / self.v_per_mpa
        if p == PARAM_PII:  # over the whole record, mJ/cm2 (water, 1.48 MRayl)
            dt_s = 10 * self.scope["tb"] * 1e-6 / v.size
            # Levelled first: the tank's record carries a DC offset that SONIQ's PII does not show
            # (bench, 18 Dec: the scan's PII matched the per-focus sum with no offset floor).
            v = v - np.median(v)
            return float(np.sum((v / self.v_per_mpa * 1e6) ** 2) / 1.48e6 * dt_s * 0.1)
        raise SoniqError(p)

    def SaveFileAs(self, p):  # bench, 8 Dec: a relative path returned 51
        import os
        if not os.path.isabs(p):
            return 51
        # SONIQ 5.3.7 left Save Waveforms FALSE when only RecordWaveforms was set (bench, 15 Dec)
        Path(p).write_text("[2D Scan]\nRecord Waveforms\tTRUE\nRecord Pressure Waveforms\tFALSE\n"
                           "Save Waveforms\tFALSE\n", encoding="latin-1")
        return 1
    def AddComment(self, p): pass

    # 1D scan: the transmitter runs continuously, so every point records at once.
    def Set1DScanAxis(self, v): self._s1 = {**getattr(self, "_s1", {}), "axis": v}
    def Set1DScanPoints(self, v): self._s1["points"] = int(v)
    def Set1DScanStart(self, v): self._s1["start"] = v
    def Set1DScanEnd(self, v): self._s1["end"] = v
    def Set1DScanPause(self, v): pass
    def Set1DScanAfterScan(self, v): pass
    def Set1DScanAutoScale(self, v): pass
    def Set1DScanRealTimePlotting(self, v): pass
    def Set1DScanRecordWaveforms(self, v): pass
    def Clear1DScanParameters(self): self._s1["params"] = []
    def Add1DScanParameter(self, v): self._s1["params"].append(v)
    def Set1DScanSelected(self, v): self._s1["sel"] = int(v)

    def Start1DScan(self):
        c = self._s1
        axis, back = c["axis"], self.pos[c["axis"]]
        c["pos"] = np.linspace(c["start"], c["end"], c["points"])
        c["data"] = []
        for x in c["pos"]:
            self.pos[axis] = x - self.label_off.get(axis, 0.0)  # positions are labels, as in the 2D scan
            self._record = self._record_now()
            c["data"].append([self.WaveformCalculate(q) for q in c["params"]])
        self.pos[axis] = back
        c["data"] = np.array(c["data"])
        return 1

    def Get1DScanPoints(self): return len(self._s1["pos"])
    def Get1DScanPosition(self, i): return float(self._s1["pos"][i])
    def Get1DScanDataPoint(self, i): return float(self._s1["data"][i, self._s1.get("sel", 0)])

    # 2D scan: every point records at once (free-running transmitter); positions are labels.
    def _s2set(self, k, v): self._s2 = {**getattr(self, "_s2", {"params": []}), k: v}
    def Set2DScanFirstAxis(self, v): self._s2set("a1", int(v))
    def Set2DScanSecondAxis(self, v): self._s2set("a2", int(v))
    def Set2DScanFirstPoints(self, v): self._s2set("n1", int(v))
    def Set2DScanSecondPoints(self, v): self._s2set("n2", int(v))
    def Set2DScanFirstStart(self, v): self._s2set("s1", float(v))
    def Set2DScanSecondStart(self, v): self._s2set("s2", float(v))
    def Set2DScanFirstEnd(self, v): self._s2set("e1", float(v))
    def Set2DScanSecondEnd(self, v): self._s2set("e2", float(v))
    def Set2DScanPause(self, v): pass
    def Set2DScanAfterScan(self, v): pass
    def Set2DScanAutoScale(self, v): pass
    def Set2DScanRealTimePlotting(self, v): pass
    def Set2DScanRecordWaveforms(self, v): self._s2set("wf", bool(v))
    def Set2DScanElliptical(self, v): pass
    def Clear2DScanParameters(self): self._s2set("params", [])
    def Add2DScanParameter(self, v): self._s2["params"].append(v)
    def Set2DScanSelected(self, v): self._s2["sel"] = int(v)

    def Start2DScan(self):
        c = self._s2
        if not self.free_running:
            return 36  # ScopeTimedOut: nothing triggers the scope
        a1, a2 = c["a1"], c["a2"]
        if c["n1"] < 2 or c["n2"] < 2:
            return 40  # InvalidIncrement: SONIQ refuses a one-point axis (bench, 18 Dec)
        back = dict(self.pos)
        c["p1"] = np.linspace(c["s1"], c["e1"], c["n1"])
        c["p2"] = np.linspace(c["s2"], c["e2"], c["n2"])
        data = np.zeros((c["n1"], c["n2"], len(c["params"])))
        c["records"] = []
        for i, u in enumerate(c["p1"]):
            for j, w in enumerate(c["p2"]):
                self.pos[a1] = u - self.label_off.get(a1, 0.0)
                self.pos[a2] = w - self.label_off.get(a2, 0.0)
                self._record = self._record_now()
                c["records"].append(self._record.copy())
                data[i, j] = [self.WaveformCalculate(q) for q in c["params"]]
        self.pos.update(back)
        c["data"] = data
        return 1

    def Get2DScanFirstPoints(self): return len(self._s2["p1"])
    def Get2DScanSecondPoints(self): return len(self._s2["p2"])
    def Get2dScanFirstPosition(self, i): return float(self._s2["p1"][i])
    def Get2dScanSecondPosition(self, j): return float(self._s2["p2"][j])
    def Get2DScanDataPoint(self, i, j): return float(self._s2["data"][i, j, self._s2.get("sel", 0)])
