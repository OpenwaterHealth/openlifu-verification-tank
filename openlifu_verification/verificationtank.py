import functools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .picoscope import Picoscope
from .qpx600dp import QPX600DP
from .scan_results import ScanResult
from .hydrophone import Hydrophone
from .setup_data import SetupData
from .pulse_align import align_pulse_traces
from .pnp import clean_pnp_window_us, emitted_duration_us, windowed_pnp

from openlifu_sdk.io import LIFUInterface
from openlifu_sdk.io.exceptions import LIFUError, LIFUNotConnectedError
from openlifu_sdk.io.LIFUTXDevice import Tx7332DelayProfile, Tx7332PulseProfile

logger = logging.getLogger(__name__)
_PACKAGE_LOGGER = logging.getLogger("openlifu_verification")
PICOSCOPE_RESOLUTION = "15BIT"
SPEED_OF_SOUND = 1490  # m/s in water
AUTO_SKIP_GUARD_US = 6.0  # us to add to the auto-calculated skip window
ZERO_WINDOW_US = 4.0
# Depth calibration detection (used when an expected depth is given):
# search only +/- this many mm around the expected hydrophone depth...
DEPTH_CAL_SEARCH_HALF_WIDTH_MM = 10.0
# ...and require the window's peak to clear the pre-window noise RMS by
# this factor. Provisional: tune from the SNR logged on every run.
DEPTH_CAL_MIN_SNR = 6.0
# The arrival's first crest must also clear this many noise RMS.
DEPTH_CAL_PICK_NOISE_K = 6.0
# Electrical delay (us) between the scope trigger's rising edge and the
# first drive edge at the pulser output, per TX frequency (kHz). The
# TX7332 datasheet predicts 8*TX_START_DEL+123 = 1147 BF_CLK periods
# (114.7 us) regardless of frequency, but the measured start differs
# by ~0.8 us between 155 and 400 kHz (cause unknown; not the cycle
# count -- 400 kHz gave 114.34 us at 3 cycles and 114.25 us at 1).
# Measured 2026-10-28 from the first-edge EM pickup of 32 plane-wave
# pulses (per-pulse sigma ~0.1 us). Other frequencies use the nearest
# measured entry until measured (scripts/transmit_delay_diagnostic.py).
# Override for all frequencies via
# ``VerificationTank(system_transmit_delay_us=...)``.
SYSTEM_TRANSMIT_DELAY_US_BY_FREQ_KHZ = {155.0: 113.5, 400.0: 114.3}
HYDROPHONE_CHANNEL = 'A'
TRIGGER_CHANNEL = 'B'
# Pre-emission hydrophone baseline. The channel is DC-coupled, so any DC
# level on the hydrophone (e.g. leakage into a wet hydrophone or
# connector) adds straight onto the converted pressure and biases PNP.
# Samples earlier than -PRE_EMISSION_GUARD_US are averaged per capture
# and subtracted; at least PRE_EMISSION_MIN_SAMPLES are required.
PRE_EMISSION_GUARD_US = 0.5
PRE_EMISSION_MIN_SAMPLES = 16
# Healthy hydrophones sit well under 1 mV; warn above this.
HYDROPHONE_BASELINE_WARN_MV = 2.0
#: ``calibration_path`` default: ``hydrophone.json`` in the setup data
#: folder.
SETUP_DATA_CALIBRATION = object()
#: How long :meth:`VerificationTank.finish_rapid_capture` waits for a
#: rapid block when the caller passes ``timeout_s=None``. Every trigger
#: has already been sent by then, so a healthy block completes within
#: one capture window; anything longer means the scope missed a trigger
#: and would otherwise wait forever.
RAPID_READY_TIMEOUT_S = 10.0


class ScanAborted(BaseException):
    """Raised inside a sweep when the tank's ``abort_event`` is set.

    Derives from :class:`BaseException` (like ``KeyboardInterrupt``) so
    the many ``except Exception`` fallbacks in the measurement phases
    can't swallow an operator abort and carry on firing pulses.
    :meth:`Characterization.run` turns it into ``RunAborted``.
    """


def _check_scan_abort(tank) -> None:
    """Raise :class:`ScanAborted` if ``tank.abort_event`` is set."""
    event = getattr(tank, "abort_event", None)
    if event is not None and event.is_set():
        logger.warning("Abort requested; stopping the scan in progress.")
        raise ScanAborted("Scan aborted by operator.")


def _abandon_rapid_capture(tank) -> None:
    """Disarm the scope and leave it in single-segment mode after a
    rapid block was interrupted before :meth:`finish_rapid_capture`."""
    for name in ("stop", "reset_rapid_block"):
        try:
            getattr(tank.scope, name)()
        except Exception as e:  # noqa: BLE001 - best effort cleanup
            logger.warning("scope.%s() raised while abandoning a rapid "
                           "block: %s", name, e)


def remove_pre_emission_baseline(result, channel):
    """Subtract each capture's pre-emission mean from ``result[channel]``.

    ``result`` is a capture dict with an emission-frame ``time`` axis in
    µs and ``result[channel]`` either one trace or an ``(n_captures,
    samples)`` block. The channel is modified in place.

    Returns the subtracted baseline (scalar or per-capture array, in the
    channel's units), or ``None`` when the channel is missing or the
    window has fewer than :data:`PRE_EMISSION_MIN_SAMPLES` samples
    before emission (the trace is then left unchanged).
    """
    if result is None or channel is None or channel not in result:
        return None
    t = np.asarray(result["time"], dtype=float)
    pre = t < -PRE_EMISSION_GUARD_US
    if np.count_nonzero(pre) < PRE_EMISSION_MIN_SAMPLES:
        return None
    data = np.asarray(result[channel], dtype=float)
    baseline = data[..., pre].mean(axis=-1)
    result[channel] = data - baseline[..., None]
    return baseline


def _warn_hydrophone_baseline(owner, baseline_mV):
    """Warn about a large pre-emission hydrophone baseline.

    Logs when the worst ``|baseline|`` first exceeds
    :data:`HYDROPHONE_BASELINE_WARN_MV`, then only when it grows by
    another 1 mV, so repeated captures don't flood the log.
    """
    if baseline_mV is None:
        return
    worst = float(np.max(np.abs(baseline_mV)))
    warned = getattr(owner, "_baseline_warned_mV", 0.0)
    if worst <= max(HYDROPHONE_BASELINE_WARN_MV, warned + 1.0 if warned else 0.0):
        return
    owner._baseline_warned_mV = worst
    logger.warning(
        "Hydrophone DC baseline up to %.1f mV before emission (removed "
        "from the traces; healthy hydrophones read < %.0f mV). A large or "
        "drifting offset usually means a leaky hydrophone or connector.",
        worst, HYDROPHONE_BASELINE_WARN_MV,
    )


class DepthNotFound(RuntimeError):
    """:meth:`VerificationTank.calibrate_hydrophone_depth` found no
    trustworthy hydrophone arrival: the signal is below the amplitude
    gate or the noise, or the only "arrival" is noise at the edge of the
    search window. ``details`` holds the measured levels for logging."""

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details


class PlaneWaveShapeMismatch(RuntimeError):
    """The plane-wave depth-calibration trace does not have the shape of
    a healthy plane wave (matched-filter correlation below the
    template's ``min_correlation``).

    Unlike :class:`DepthNotFound` this is not a weak signal: the arrival
    is there, but its waveform is distorted -- seen at 155 kHz with
    something on the hydrophone tip or the array face, the same state
    that pulls the focus shallow and the focal pressure ~20 % low.
    Retrying with a focused pulse would measure that state, not the
    module, so callers should stop and have the operator inspect the
    tank. ``result`` holds the full calibration dict (trace, template,
    correlation) for the report.
    """

    def __init__(self, message: str, *, result: dict, **details):
        super().__init__(message)
        self.result = result
        self.details = details


class HardwareNotConnectedError(ConnectionError):
    """Raised on ``VerificationTank`` startup when a required piece of
    hardware (Transducer, HV supply, etc.) is not connected.

    Distinct from a generic ``ConnectionError`` / ``Exception`` so
    callers (e.g. the GUI) can present a short, actionable dialog
    instead of a raw traceback dump.
    """

    def __init__(self, message: str, *, hardware: str = "hardware",
                 code: Optional[str] = None):
        super().__init__(message)
        #: Short human-readable name of the disconnected component,
        #: e.g. ``"Transducer"``, ``"HV output"``, ``"QPX600DP"``.
        self.hardware = hardware
        #: Optional stable error code (e.g. the SDK's ``"LIFU-1001"``)
        #: for the operator to quote in bug reports. ``None`` when we
        #: raised the error ourselves without an underlying SDK cause.
        self.code = code


class _TransducerData:
    """Lightweight transducer container built from the pinmap JSON.

    Holds element positions (in mm), pin numbers, and the raw JSON payload.
    Element order matches the JSON file; call ``sort_by_pin`` to reorder in
    place so element ``i`` corresponds to TX channel ``i``.
    """

    def __init__(self, data: dict):
        self._data = data
        elements = data.get("elements", [])
        self._positions = np.array(
            [el.get("position", [0.0, 0.0, 0.0]) for el in elements],
            dtype=float,
        )
        self._pins = np.array([el.get("pin", i + 1) for i, el in enumerate(elements)], dtype=int)
        self._module_invert = data.get("module_invert", False)

    @classmethod
    def from_file(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    def numelements(self) -> int:
        return int(self._positions.shape[0])

    def get_positions(self, units: str = "mm") -> np.ndarray:
        if units != "mm":
            raise ValueError(f"Only 'mm' units supported, got {units!r}")
        return self._positions

    @property
    def pins(self) -> np.ndarray:
        return self._pins

    @property
    def module_invert(self):
        return self._module_invert

    def sort_by_pin(self) -> None:
        order = np.argsort(self._pins)
        self._positions = self._positions[order]
        self._pins = self._pins[order]
        elements = self._data.get("elements", [])
        self._data["elements"] = [elements[i] for i in order]

    def to_solution_transducer(self) -> dict:
        """Return a solution-compatible transducer dict."""
        return {
            "id": self._data.get("id", ""),
            "name": self._data.get("name", ""),
            "elements": self._data.get("elements", []),
            "module_invert": self._module_invert,
        }


class VerificationTank:
    """
    A context manager to simplify OpenLIFU verification tasks.
    """

    #: Optional ``threading.Event``. When set, sweeps and captures stop
    #: before the next pulse (and a rapid-block wait returns at once),
    #: raising :class:`ScanAborted`. Set by ``Characterization.run``.
    abort_event = None

    # -- Pulse / drive defaults --------------------------------------
    # Class-level defaults consumed by :meth:`apply_pulse` when the
    # caller passes ``None``. Scripts should keep argparse defaults as
    # ``None`` and pass them through so operator can rely on these
    # values without hunting for hard-coded numbers in every script.
    DEFAULT_FREQUENCY_KHZ: float = 400.0
    # Per-frequency drive defaults; one entry per supported frequency
    # (acceptance.SUPPORTED_FREQUENCIES_KHZ). Other frequencies need
    # explicit voltage / duration (or cycles_per_burst).
    # HV rail (V). 155 kHz runs hotter so its longer, lower-frequency
    # pulses still give a healthy hydrophone signal.
    DEFAULT_VOLTAGE_BY_FREQ_KHZ: dict[float, float] = {155.0: 40.0, 400.0: 20.0}
    # Pulse duration (us): 70 us (~11 cycles) at 155 kHz, 50 us
    # (20 cycles) at 400 kHz.
    DEFAULT_DURATION_US_BY_FREQ_KHZ: dict[float, float] = {155.0: 70.0, 400.0: 50.0}
    # Minimum plane-wave depth-calibration peak (mV of hydrophone signal
    # per V of HV rail) below which the arrival pick is not trusted.
    # Passing reports peaked at ~0.2 mV/V (155 kHz, 40 V) and
    # 0.25-0.5 mV/V (400 kHz, 20 V); a bubble on the hydrophone drops
    # it well below these limits (4 mV at 40 V / 2.5 mV at 20 V).
    MIN_PLANE_WAVE_PEAK_MV_PER_V_BY_FREQ_KHZ: dict[float, float] = {
        155.0: 0.10, 400.0: 0.125}
    DEFAULT_INTERVAL_MSEC: float = 20.0
    DEFAULT_PULSE_COUNT: int = 1
    DEFAULT_TRIGGER_MODE: str = "single"

    def __init__(self,
                 frequency=400,
                 use_picoscope=True,
                 num_modules=1,
                 resolution=PICOSCOPE_RESOLUTION,
                 ext_power_supply=False,
                 voltage_table_selection="dvt",
                 hydrophone_channel="A",
                 trigger_channel="B",
                 hydrophone_range_mv=100,
                 trigger_range_mv=5000,
                 trigger_threshold_mv=1000,
                 trigger_direction="rising",
                 hydrophone=None,
                 hydrophone_position=(0.0, 0.0, 50.0),
                 calibration_path=SETUP_DATA_CALIBRATION,
                 use_calibration=True,
                 system_transmit_delay_us=None,
                 setup_data=None):
        # Setup data folder (transducer pinmaps, hydrophone state and
        # calibrations); ``None`` = the active one shared with the GUI.
        self.setup_data = (SetupData(setup_data) if setup_data is not None
                           else SetupData.active())
        if calibration_path is SETUP_DATA_CALIBRATION:
            calibration_path = self.setup_data.hydrophone_state_path
        self.use_picoscope = use_picoscope
        self.resolution = resolution
        self.num_modules = num_modules
        self.frequency = frequency
        self.ext_power_supply = ext_power_supply
        self.voltage_table_selection = voltage_table_selection
        self.hydrophone_channel = hydrophone_channel
        self.trigger_channel = trigger_channel
        self.hydrophone_range_mv = hydrophone_range_mv
        self.trigger_range_mv = trigger_range_mv
        self.trigger_threshold_mv = trigger_threshold_mv
        self.trigger_direction = trigger_direction
        self.lifu = None
        self.scope = None
        self.hv = None
        self.hv_enabled = False
        self.hv_voltage = None
        self.arr = None
        # Last configure_lifu kwargs and set_focus args, so sweeps that
        # temporarily reconfigure the LIFU can restore them.
        self.lifu_config = None
        self.focus_args = None
        # Hydrophone calibration + geometry. ``hydrophone_position`` is
        # the *actual* (calibrated) x,y,z of the hydrophone tip in the
        # transducer coord frame; scans use it as their origin so a
        # sweep of e.g. -1..+1 mm around 0 lands on the true peak.
        if isinstance(hydrophone, (str, Path)):
            hydrophone = Hydrophone(hydrophone)
        self.hydrophone = hydrophone
        self.hydrophone_position = np.array(hydrophone_position, dtype=float).reshape(3)
        self.calibration_path = Path(calibration_path) if calibration_path else None
        # When ``False``, keep the hydrophone attached (so position,
        # id, and any calibration-file lookups still work) but skip
        # the mV \u2192 Pa conversion so all reported traces stay in raw
        # scope volts. Useful when the operator wants to see the raw
        # signal even though a calibration is available.
        self.use_calibration = bool(use_calibration)
        # Electrical delay between trigger and ultrasound emission is
        # looked up per active TX frequency (see the
        # ``system_transmit_delay_us`` property) unless overridden here.
        self._transmit_delay_override_us = (
            None if system_transmit_delay_us is None
            else float(system_transmit_delay_us))
        self._tx_frequency_khz = float(frequency)

    @property
    def system_transmit_delay_us(self) -> float:
        """Trigger-to-emission delay (us) for the active TX frequency.

        Used to convert arrival time to axial depth via
        ``expected_arrival_us = system_transmit_delay_us + z_mm / SOS``.
        """
        if self._transmit_delay_override_us is not None:
            return self._transmit_delay_override_us
        nearest = min(SYSTEM_TRANSMIT_DELAY_US_BY_FREQ_KHZ,
                      key=lambda f: abs(f - self._tx_frequency_khz))
        return SYSTEM_TRANSMIT_DELAY_US_BY_FREQ_KHZ[nearest]

    def __enter__(self):
        """
        Initializes and connects to all the required instruments.
        """
        try:
            self.lifu = LIFUInterface(
                ext_power_supply=self.ext_power_supply,
                voltage_table_selection=self.voltage_table_selection,
            )
            if self.ext_power_supply:
                self.hv = QPX600DP()
            if self.use_picoscope:
                self.scope = Picoscope(resolution=self.resolution)
                self.scope.__enter__()
                # Sensible default channel + trigger config so callers
                # don't have to repeat the same boilerplate every script.
                # Override afterwards with set_hydrophone_range /
                # set_trigger_range or by calling scope.set_channel /
                # scope.set_trigger directly.
                self.scope.set_channel(
                    self.hydrophone_channel,
                    range_mv=self.hydrophone_range_mv,
                    coupling='DC',
                )
                self.scope.set_channel(
                    self.trigger_channel,
                    range_mv=self.trigger_range_mv,
                    coupling='DC',
                )
                # auto_trigger_ms=0 disables the scope's auto-trigger
                # fallback so wait_ready only returns on a real edge.
                self.scope.set_trigger(
                    channel=self.trigger_channel,
                    threshold_mv=self.trigger_threshold_mv,
                    direction=self.trigger_direction,
                    auto_trigger_ms=0,
                )
            self.lifu.__enter__()
            if self.hv is not None:
                try:
                    self.hv.__enter__()
                except Exception as e:  # noqa: BLE001 - reraise as friendly
                    raise HardwareNotConnectedError(
                        "External HV supply (QPX600DP) is not connected.\n\n"
                        "Please check:\n"
                        "  \u2022 QPX600DP is powered on\n"
                        "  \u2022 USB / serial cable is plugged in\n"
                        "  \u2022 No other application is holding the port\n\n"
                        f"Underlying error: {e}",
                        hardware="QPX600DP",
                    ) from e

            # Query connectivity BEFORE touching any HV / TX SDK
            # method. ``disable_hv_output`` etc. talk to the console
            # directly and raise ``LIFUNotConnectedError`` if the
            # relevant rail isn't up; a friendly startup dialog is
            # much more useful than that raw traceback.
            tx_connected, hv_connected = self.lifu.is_device_connected()

            if not tx_connected:
                raise HardwareNotConnectedError(
                    "Transducer is not connected.\n\n"
                    "Please check:\n"
                    "  \u2022 The console is powered on\n"
                    "  \u2022 The USB cable to the PC is plugged in\n"
                    "  \u2022 No other application (e.g. openlifu-app) "
                    "is holding the port\n\n"
                    "Then click Start again.",
                    hardware="Transducer",
                )
            logger.info(f"  TX Connected: {tx_connected}")
            logger.info("\u2705 LIFU Device fully connected.")

            # The LIFU console reports its HV rail separately from the
            # TX board. When we're using the internal supply
            # (``ext_power_supply=False``) an unreachable HV rail
            # means the console can't produce drive voltage and the
            # sweep will fail partway through with a much less
            # actionable error. Catch it up front, before any HV
            # command is issued to the SDK.
            if not self.ext_power_supply and not hv_connected:
                raise HardwareNotConnectedError(
                    "Transducer HV output is not connected.\n\n"
                    "Please check:\n"
                    "  \u2022 The console\u2019s HV supply is powered "
                    "on (front-panel indicator)\n"
                    "  \u2022 The HV cable between the console and the "
                    "TX module is seated at both ends\n"
                    "  \u2022 If running from an external supply, "
                    "instantiate ``VerificationTank(ext_power_supply="
                    "True)``\n\n"
                    "Then click Start again.",
                    hardware="HV output",
                    code="LIFU-1001",
                )

            self.disable_hv_output()

            if not self.lifu.txdevice.ping():
                raise HardwareNotConnectedError(
                    "Transducer did not respond to ping.\n\n"
                    "The USB link is up but the transmitter firmware "
                    "isn't answering. Power-cycle the console and "
                    "click Start again.",
                    hardware="Transducer",
                )

            tx_firmware_version = self.lifu.txdevice.get_version()
            logger.info(f"TX Firmware Version: {tx_firmware_version}")

            num_tx_devices = self.lifu.txdevice.enum_tx7332_devices()
            if num_tx_devices == 0:
                raise ValueError("No TX7332 devices found.")
            elif num_tx_devices != self.num_modules * 2:
                 raise Exception(f"Number of TX7332 devices found: {num_tx_devices} != 2x{self.num_modules}")
            logger.info(f"Number of TX7332 devices found: {num_tx_devices}")

            self.setup_data.initialize()
            self.arr = _TransducerData.from_file(
                str(self.setup_data.transducer_path(self.num_modules))
            )
            self.arr.sort_by_pin()

            # Auto-load a previously-calibrated hydrophone position if
            # one has been saved to ``calibration_path``. On first-time
            # run the file is seeded with the current (default) position
            # so the operator has an editable copy to tweak. An
            # explicitly passed hydrophone is saved as the last used one.
            cal_source = None
            if self.calibration_path is not None:
                if self.calibration_path.is_file():
                    explicit_hydrophone = self.hydrophone is not None
                    try:
                        self.load_calibration()
                        cal_source = f"loaded from {self.calibration_path}"
                        if explicit_hydrophone:
                            self.save_calibration()
                    except Exception as e:
                        logger.warning(
                            "Failed to load hydrophone calibration from %s: %s",
                            self.calibration_path, e,
                        )
                else:
                    try:
                        self.save_calibration()
                        cal_source = f"seeded default at {self.calibration_path}"
                    except Exception as e:
                        logger.warning(
                            "Could not seed default hydrophone calibration at %s: %s",
                            self.calibration_path, e,
                        )

            # Consolidated summary of the actual final hydrophone state:
            # what device is attached (if any) + the position that
            # subsequent relative scans will use as their origin.
            hydro_id = self._current_hydrophone_id()
            if self.hydrophone is not None:
                if self.use_calibration:
                    hydro_desc = (f"attached (id={hydro_id!r})"
                                  if hydro_id else "attached")
                else:
                    hydro_desc = (
                        f"attached (id={hydro_id!r}) but calibration "
                        f"disabled -- traces reported in mV"
                        if hydro_id
                        else "attached but calibration disabled -- "
                             "traces reported in mV"
                    )
            else:
                hydro_desc = "not attached (traces will be reported in mV)"
            src_desc = f" [{cal_source}]" if cal_source else ""
            logger.info(
                "Hydrophone: %s; position=%s mm%s",
                hydro_desc, self.hydrophone_position.tolist(), src_desc,
            )

        except HardwareNotConnectedError:
            # Already a friendly, GUI-ready error. Clean up and let it
            # propagate untouched so callers can catch by type.
            self.__exit__(None, None, None)
            raise
        except LIFUNotConnectedError as e:
            # SDK-level "device not connected" from any spot in the
            # startup sequence (HV rail dropped mid-init, TX comms
            # died, etc.). Convert to the friendly wrapper so the GUI
            # shows a clean dialog instead of a raw traceback.
            code = f"LIFU-{e.code}" if e.code is not None else None
            code_suffix = f" (ERR CODE: {code})" if code else ""
            hardware = "HV output" if "HV" in str(e) else "Transducer"
            self.__exit__(None, None, None)
            raise HardwareNotConnectedError(
                f"Device not found ({e}).\n\n"
                "Check the console connections and try again"
                f"{code_suffix}.",
                hardware=hardware,
                code=code,
            ) from e
        except Exception as e:
            logger.error(f"Error during initialization: {e}")
            self.__exit__(None, None, None)
            raise

        return self

    def configure_lifu(self, 
                       frequency_kHz, 
                       voltage, 
                       duration_usec, 
                       interval_msec, 
                       pulse_count=1,
                       pulse_train_interval_msec = 0,
                       pulse_train_count = 1, 
                       trigger_mode="single",
                       apodization=None):

        pulse_interval_s = interval_msec * 1e-3
        # The SDK/firmware misbehaves when pulse_train_interval is 0. The
        # test app applies the same fallback (see LIFUController
        # ``directSetSequence``): if the caller passes 0, use
        # ``pulse_count * pulse_interval`` so the train interval covers the
        # whole pulse train.
        pulse_train_interval_s = pulse_train_interval_msec * 1e-3

        pulse = {
            "frequency": frequency_kHz * 1e3,
            "duration": duration_usec * 1e-6,
            "amplitude": 1.0,
        }

        sequence = {
            "pulse_interval": pulse_interval_s,
            "pulse_count": pulse_count,
            "pulse_train_interval": pulse_train_interval_s,
            "pulse_train_count": pulse_train_count,
        }

        # Delays stay flat (plane-wave); apodization is either the
        # all-on default or a 64-bit mask expanded to the array size
        # via :mod:`openlifu_verification.apodization`.
        n_el = self.arr.numelements()
        delays = np.zeros((1, n_el))
        if apodization is None:
            apodizations = np.ones((1, n_el))
        else:
            # Lazy import so the SDK-less apodization module is only
            # loaded when someone actually uses this feature; keeps
            # the fast-path unchanged for callers that don't.
            from . import apodization as _apo
            mask_int = _apo.normalize_to_int(apodization)
            apo_row = _apo.mask_to_array(mask_int, n=n_el)
            apodizations = apo_row.reshape(1, n_el)
            logger.info(
                "configure_lifu apodization: %s (%d/%d elements active)",
                _apo.format_hex(mask_int),
                int(apo_row.sum()), n_el,
            )

        pin_order = np.argsort(self.arr.pins)
        solution = {
            "id": "verification_solution",
            "name": "VerificationTank Solution",
            "delays": delays[:, pin_order],
            "apodizations": apodizations[:, pin_order],
            "pulse": pulse,
            "sequence": sequence,
            "voltage": voltage,
            "transducer": self.arr.to_solution_transducer(),
        }
        profile_index = 1
        profile_increment = True

        # Log the pieces being sent so we can diff against a known-good
        # solution.json from the test app.
        logger.debug("configure_lifu pulse=%s", pulse)
        logger.debug("configure_lifu sequence=%s", sequence)
        logger.debug(
            "configure_lifu voltage=%s trigger_mode=%s profile_index=%s profile_increment=%s",
            voltage, trigger_mode, profile_index, profile_increment,
        )
        logger.debug(
            "configure_lifu transducer id=%s num_elements=%s module_invert=%s",
            solution["transducer"].get("id"),
            len(solution["transducer"].get("elements", [])),
            solution["transducer"].get("module_invert"),
        )
        logger.debug(
            "configure_lifu delays.shape=%s apodizations.shape=%s",
            solution["delays"].shape, solution["apodizations"].shape,
        )

        self._set_hv_voltage(voltage)

        # Async STATUS frames share the TX device's CDC IN endpoint with
        # command responses; large set_solution writes (many write_block
        # chunks) routinely race with STATUS emissions when async is on.
        # Match the test app: force async OFF around set_solution.
        try:
            self.lifu.txdevice.async_mode(False)
        except Exception as e:
            logger.warning("txdevice.async_mode(False) before set_solution raised: %s", e)

        # Load the solution through txdevice rather than
        # LIFUInterface.set_solution: the latter always re-sends the HV
        # setpoint (+ HV_ON), which blocks ~2.3 s + 0.09 s/V while the
        # rail re-ramps even when the voltage is unchanged (measured
        # 5.6 s of a 7.9 s reconfigure at 40 V). _set_hv_voltage above
        # already handles real voltage changes.
        self.lifu.check_solution(solution)
        self.lifu.txdevice.set_module_invert(
            solution["transducer"].get("module_invert", False))
        self.lifu.txdevice.set_solution(
            pulse=solution["pulse"],
            delays=solution["delays"],
            apodizations=solution["apodizations"],
            sequence=solution["sequence"],
            profile_index=profile_index,
            profile_increment=profile_increment,
            trigger_mode=trigger_mode,
        )
        self._tx_frequency_khz = float(frequency_kHz)
        self.lifu_config = dict(
            frequency_kHz=frequency_kHz, voltage=voltage,
            duration_usec=duration_usec, interval_msec=interval_msec,
            pulse_count=pulse_count,
            pulse_train_interval_msec=pulse_train_interval_msec,
            pulse_train_count=pulse_train_count,
            trigger_mode=trigger_mode, apodization=apodization,
        )

    @classmethod
    def default_voltage_for(cls, frequency_kHz: float) -> float:
        """Default HV rail (V) for ``frequency_kHz``.

        Raises ``ValueError`` for frequencies not in
        ``DEFAULT_VOLTAGE_BY_FREQ_KHZ``; pass ``voltage`` explicitly.
        """
        freq = float(frequency_kHz)
        if freq not in cls.DEFAULT_VOLTAGE_BY_FREQ_KHZ:
            raise ValueError(
                f"No default HV rail for {freq:g} kHz (have "
                f"{sorted(cls.DEFAULT_VOLTAGE_BY_FREQ_KHZ)}); pass voltage explicitly")
        return float(cls.DEFAULT_VOLTAGE_BY_FREQ_KHZ[freq])

    @classmethod
    def default_duration_us_for(cls, frequency_kHz: float,
                                cycles_per_burst: float | None = None) -> float:
        """Default pulse duration (us) for ``frequency_kHz``.

        An explicit ``cycles_per_burst`` always wins. Otherwise uses
        ``DEFAULT_DURATION_US_BY_FREQ_KHZ``; raises ``ValueError`` for
        frequencies not listed there.
        """
        freq = float(frequency_kHz)
        if cycles_per_burst is None:
            if freq not in cls.DEFAULT_DURATION_US_BY_FREQ_KHZ:
                raise ValueError(
                    f"No default pulse duration for {freq:g} kHz (have "
                    f"{sorted(cls.DEFAULT_DURATION_US_BY_FREQ_KHZ)}); pass "
                    f"duration_usec or cycles_per_burst explicitly")
            return float(cls.DEFAULT_DURATION_US_BY_FREQ_KHZ[freq])
        # cycles / freq_kHz => milliseconds; x1000 => microseconds.
        return float(cycles_per_burst) / freq * 1000.0

    def apply_pulse(self, *,
                    frequency_kHz: float | None = None,
                    voltage: float | None = None,
                    cycles_per_burst: float | None = None,
                    duration_usec: float | None = None,
                    interval_msec: float | None = None,
                    pulse_count: int | None = None,
                    pulse_train_interval_msec: float | None = None,
                    pulse_train_count: int | None = None,
                    trigger_mode: str | None = None,
                    apodization=None) -> dict:
        """Configure the LIFU with sensible defaults for any ``None`` kwarg.

        Thin wrapper around :meth:`configure_lifu` that lets scripts
        pass their argparse args through unchanged (``default=None``)
        and rely on defaults for anything the operator didn't
        explicitly override. ``frequency_kHz`` defaults to the
        ``frequency`` the tank was constructed with; ``voltage``
        defaults to :meth:`default_voltage_for` that frequency.
        Other kwargs use the class-level ``DEFAULT_*`` constants.

        ``duration_usec`` defaults to :meth:`default_duration_us_for`
        (``cycles_per_burst / frequency_kHz * 1000`` when cycles are
        given, else the per-frequency table).

        ``apodization`` accepts any representation supported by
        :func:`openlifu_verification.apodization.normalize_to_int`
        (hex string, int, or 0/1 array). ``None`` is the default
        all-elements-on behavior.

        Returns the fully-resolved keyword dict actually sent to
        :meth:`configure_lifu` (useful for logging / metadata).
        """
        freq = float(frequency_kHz if frequency_kHz is not None
                     else self.frequency)
        volt = float(voltage if voltage is not None
                     else self.default_voltage_for(freq))
        if duration_usec is None:
            duration = self.default_duration_us_for(freq, cycles_per_burst)
        else:
            duration = float(duration_usec)
        interval = float(interval_msec if interval_msec is not None
                         else self.DEFAULT_INTERVAL_MSEC)
        pc = int(pulse_count if pulse_count is not None else self.DEFAULT_PULSE_COUNT)
        pti = float(pulse_train_interval_msec if pulse_train_interval_msec is not None
                    else 0.0)
        ptc = int(pulse_train_count if pulse_train_count is not None else 1)
        tm = str(trigger_mode if trigger_mode is not None else self.DEFAULT_TRIGGER_MODE)
        # Normalise the apodization so ``resolved`` carries a canonical
        # hex string (or None) - much easier to log / diff than the
        # raw user input.
        if apodization is None:
            apo_hex = None
        else:
            from . import apodization as _apo
            apo_hex = _apo.format_hex(_apo.normalize_to_int(apodization))
        resolved = dict(
            frequency_kHz=freq, voltage=volt, duration_usec=duration,
            interval_msec=interval, pulse_count=pc,
            pulse_train_interval_msec=pti, pulse_train_count=ptc,
            trigger_mode=tm, apodization=apo_hex,
        )
        logger.info(
            "apply_pulse: frequency=%g kHz, voltage=%g V, duration=%g us "
            "(%d cycles), interval=%g ms, pulse_count=%d, trigger_mode=%s, "
            "apodization=%s",
            freq, volt, duration, int(round(duration * freq / 1000.0)),
            interval, pc, tm, apo_hex if apo_hex is not None else "all-on",
        )
        self.configure_lifu(**resolved)
        return resolved

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Disconnects from all instruments and cleans up resources.
        """
        try:
            self.disable_hv_output()
        except Exception as e:
            logger.error(f"Error turning off HV outputs: {e}")
        if self.hv:
            self.hv.__exit__(exc_type, exc_val, exc_tb)
        if self.scope:
            self.scope.__exit__(exc_type, exc_val, exc_tb)
        if self.lifu:
            self.lifu.__exit__(exc_type, exc_val, exc_tb)

        logger.info("All instruments disconnected.")

    def set_focus(self, x, y, z, apodizations=None):
        if self.arr is None:
            raise Exception("Transducer array not loaded. Please provide db_path during initialization.")

        focus = np.array([x, y, z])
        logger.debug(f"calculating delays for {focus=}")
        distances = np.sqrt(np.sum((focus - self.arr.get_positions(units="mm"))**2, 1)).reshape(-1)
        tof = distances*1e-3 / SPEED_OF_SOUND
        delays = tof.max() - tof

        if apodizations is None:
            apodizations = np.ones_like(delays)

        delay_profile = Tx7332DelayProfile(
                    profile=1,
                    delays=delays,
                    apodizations=apodizations
                )
        self.lifu.txdevice.tx_registers.add_delay_profile(delay_profile)
        logger.debug("writing delay registers...")
        control_registers = self.lifu.txdevice.tx_registers.get_delay_control_registers()
        data_registers = self.lifu.txdevice.tx_registers.get_delay_data_registers(pack=True, pack_single=True)

        for txi, (ctrl_regs, data_regs) in enumerate(zip(control_registers, data_registers)):
            #if not uniform_apodization: #TODO add this as a parameter
            #    for addr, reg_values in ctrl_regs.items():
            #        if not self.lifu.txdevice.write_register(identifier=txi, address=addr, value=reg_values):
            #            logger.error(f"Error applying TX CHIP ID: {txi} registers")
            for addr, reg_values in data_regs.items():
                if not self.lifu.txdevice.write_block(identifier=txi, start_address=addr, reg_values=reg_values):
                    logger.error(f"Error applying TX CHIP ID: {txi} registers")
        self.focus_args = (x, y, z, apodizations)

    def focus_timing_us(self, x, y, z, hydrophone_mm=None) -> tuple[float, float, float]:
        """``(first_arrival_us, last_arrival_us, max_delay_us)`` for a
        :meth:`set_focus` at ``(x, y, z)`` mm, seen by a hydrophone at
        ``hydrophone_mm`` (default: at the focus).

        Element ``i`` fires at ``tof_f.max() - tof_f[i]`` and its wavefront
        reaches the hydrophone ``tof_h[i]`` later; at the focus all arrive
        together at ``tof_f.max()``."""
        if self.arr is None:
            raise RuntimeError("Transducer array not loaded; cannot compute delays.")
        positions = self.arr.get_positions(units="mm")
        focus = np.array([x, y, z], dtype=float)
        hydrophone = focus if hydrophone_mm is None else np.asarray(hydrophone_mm, dtype=float)
        tof_f = np.linalg.norm(focus - positions, axis=1) * 1e-3 / SPEED_OF_SOUND * 1e6
        tof_h = np.linalg.norm(hydrophone - positions, axis=1) * 1e-3 / SPEED_OF_SOUND * 1e6
        arrivals = tof_f.max() - tof_f + tof_h
        return float(arrivals.min()), float(arrivals.max()), float(tof_f.max() - tof_f.min())

    def set_pulse(self, frequency_kHz, duration_usec):
        pulse_profile = Tx7332PulseProfile(
            profile=1,
            frequency=frequency_kHz*1e3,
            cycles=int(duration_usec * frequency_kHz / 1000.0)
        )
        self.lifu.txdevice.tx_registers.add_pulse_profile(pulse_profile)
        logger.debug("writing pulse registers...")
        control_registers = self.lifu.txdevice.tx_registers.get_pulse_control_registers()
        data_registers = self.lifu.txdevice.tx_registers.get_pulse_data_registers(pack=True, pack_single=True)

        for txi, (ctrl_regs, data_regs) in enumerate(zip(control_registers, data_registers)):
            # for addr, reg_value in ctrl_regs.items():
            #     if not self.lifu.txdevice.write_register(identifier=txi, address=addr, value=reg_value):
            #         logger.error(f"Error applying TX CHIP ID: {txi} registers")                    
            #     logger.info(f"{addr:04x}:{reg_value}")
            for addr, reg_values in data_regs.items():
                if not self.lifu.txdevice.write_block(identifier=txi, start_address=addr, reg_values=reg_values):
                    logger.error(f"Error applying TX CHIP ID: {txi} registers")
        self._tx_frequency_khz = float(frequency_kHz)

    def set_scope_trigger(self, channel=TRIGGER_CHANNEL, threshold_mV=100, direction="rising"):
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        self.scope.set_trigger(channel=channel, threshold_mV=threshold_mV, direction=direction)

    def run_trigger(self):
        """Fire a single TX trigger (no scope involvement).

        Useful for running the pulse when an external scope application
        is used for capture. HV must already be enabled (call
        ``enable_hv_output(wait=True)`` first) and
        ``configure_lifu(..., trigger_mode="single")`` must have set the
        firmware to fire exactly one pulse train per ``start_trigger``.

        Equivalent to :meth:`trigger_once`; kept as a separate public
        name for scripts that just want to fire without any scope
        involvement.
        """
        logger.debug("Sending Single Trigger (no scope)...")
        self.lifu.txdevice.start_trigger()

    def set_hydrophone_range(self, range_mv, coupling="DC"):
        """Set the scope's vertical range on the hydrophone channel.

        Args:
            range_mv: Full-scale +/- range in millivolts. Must be one of
                the discrete PicoScope ranges (10, 20, 50, 100, 200, 500,
                1000, 2000, 5000, 10000, 20000, 50000).
            coupling: 'DC' (default) or 'AC'.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        self.scope.set_channel(
            self.hydrophone_channel, range_mv=range_mv, coupling=coupling
        )
        self.hydrophone_range_mv = range_mv

    def set_trigger_range(self, range_mv, coupling="DC"):
        """Set the scope's vertical range on the trigger channel.

        Note: changing the range invalidates the current trigger config
        (threshold_mV is stored in ADC counts against the range), so this
        also re-applies the trigger using the currently-configured
        threshold / direction.

        Args:
            range_mv: Full-scale +/- range in millivolts.
            coupling: 'DC' (default) or 'AC'.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        self.scope.set_channel(
            self.trigger_channel, range_mv=range_mv, coupling=coupling
        )
        self.trigger_range_mv = range_mv
        # Re-apply the trigger so its threshold_mV is re-encoded against
        # the new range.
        self.scope.set_trigger(
            channel=self.trigger_channel,
            threshold_mv=self.trigger_threshold_mv,
            direction=self.trigger_direction,
            auto_trigger_ms=0,
        )

    def run_capture(self,
                    time_start_s,
                    time_stop_s,
                    sampling_interval_ns,
                    timeout_s=2.0):
        """Fire a single TX trigger and capture a time-based scope block.

        ``time_start_s`` and ``time_stop_s`` are given relative to the
        **start of ultrasound emission** (``t=0`` == first sample the
        transducer emits), *not* relative to the scope trigger. The
        ``system_transmit_delay_us`` between trigger and emission (for
        the active TX frequency) is added internally when programming
        the scope, and subtracted
        back out of the returned ``time`` axis / ``time_start_s`` /
        ``time_stop_s`` fields. This makes arrivals easy to interpret:
        the time-of-arrival ``t`` at depth ``z`` mm is simply
        ``t = z / SOS`` (µs when SOS is mm/µs).

        - ``time_start_s < 0`` → capture a pre-emission window; the
          scope still sees this as post-trigger up to the transmit
          delay.
        - ``time_start_s >= system_transmit_delay_us`` → delayed
          capture: the scope waits the extra time after the trigger
          before it starts collecting samples.

        The scope only supports discrete sampling intervals and integer
        sample counts, so what actually gets used may differ from what
        was requested. The returned data dict includes
        ``sampling_interval_ns``, ``time_start_s``, and ``time_stop_s``
        (all in the emission frame) so you know what was really
        applied.

        Example::

            # 100 us window straddling the expected 33 us arrival at
            # z=50 mm; sampled every 100 ns.
            data = ver.run_capture(
                time_start_s=-14e-6,
                time_stop_s=86e-6,
                sampling_interval_ns=100,
            )

        Args:
            time_start_s: Start of the capture window relative to
                emission.
            time_stop_s: End of the capture window relative to
                emission.
            sampling_interval_ns: Requested time between samples in ns.
            timeout_s: Max time to wait for the scope trigger to fire.

        Returns:
            The scope data dict with:
              - ``time``: sample times relative to emission (µs).
              - one array per enabled channel (mV).
              - ``sampling_interval_ns``, ``time_start_s``,
                ``time_stop_s``: actual applied values (emission frame).
            Or ``None`` if the scope's trigger timed out.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        delay_s = self.system_transmit_delay_us * 1e-6
        plan = self.scope.plan_capture(
            sampling_interval_ns=sampling_interval_ns,
            time_start_s=time_start_s + delay_s,
            time_stop_s=time_stop_s + delay_s,
        )
        logger.debug(
            "run_capture: requested %.1f ns / start %.3f us / stop %.3f us "
            "(emission frame); scope start %.3f us / stop %.3f us "
            "(trigger frame); actual %.3f ns / start %.3f us / stop %.3f us "
            "(emission), timebase=%d, pre=%d, post=%d, delay=%d",
            sampling_interval_ns, time_start_s * 1e6, time_stop_s * 1e6,
            plan["time_start_s"] * 1e6, plan["time_stop_s"] * 1e6,
            plan["sampling_interval_ns"],
            (plan["time_start_s"] - delay_s) * 1e6,
            (plan["time_stop_s"] - delay_s) * 1e6,
            plan["timebase"],
            plan["pre_trigger_samples"], plan["post_trigger_samples"],
            plan["delay_samples"],
        )
        # Re-apply the scope trigger with the planned delay. Requires
        # that the user has already called set_trigger to configure
        # channel/threshold/direction/auto_trigger_ms.
        self.scope.set_trigger_delay(plan["delay_samples"])

        result = self._run_capture_block(
            pre_trigger_samples=plan["pre_trigger_samples"],
            post_trigger_samples=plan["post_trigger_samples"],
            timebase=plan["timebase"],
            timeout_s=timeout_s,
        )
        if result is not None:
            # Shift the scope's zero-based time axis into the emission
            # frame: scope-relative start = plan["time_start_s"], then
            # subtract the transmit delay to expose emission-relative
            # times to the caller. Convert ns → µs at the same step so
            # everything downstream (ScanResult.t, waveform plots, ...)
            # is in µs.
            interval_ns = plan["sampling_interval_ns"]
            offset_ns = (plan["time_start_s"] - delay_s) * 1e9
            result["time"] = (result["time"] + offset_ns) * 1e-3
            result["sampling_interval_ns"] = interval_ns
            result["time_start_s"] = plan["time_start_s"] - delay_s
            result["time_stop_s"] = plan["time_stop_s"] - delay_s
            _warn_hydrophone_baseline(self, remove_pre_emission_baseline(
                result, getattr(self, "hydrophone_channel", None)))
        return result

    def capture_pulse_train(self,
                            n_pulses,
                            time_start_s,
                            time_stop_s,
                            sampling_interval_ns,
                            timeout_s=None):
        """Capture a whole LIFU-generated pulse train in a single trigger.

        Requires the LIFU to be configured via ``configure_lifu`` (or
        :meth:`apply_pulse`) with ``pulse_count=n_pulses`` and
        ``trigger_mode="single"``, and HV enabled. The scope is
        armed for ``n_pulses`` rapid-block segments, then one
        ``trigger_once()`` call fires the whole train; each internal
        LIFU pulse re-triggers the scope, filling one segment.

        Unlike :meth:`run_capture` (single pulse) and
        :meth:`run_rapid_sweep` (many triggers, one per point), this
        exercises the LIFU firmware's own inter-pulse timing, so the
        returned segments are useful for inspecting pulse-to-pulse
        jitter and amplitude drift.

        Args:
            n_pulses: Number of internal LIFU pulses to capture. Must
                match the ``pulse_count`` used in the previous
                ``configure_lifu`` call.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window applied to every segment (relative to that
                segment's trigger).
            timeout_s: Max time to wait for all ``n_pulses`` triggers.

        Returns:
            Dict from :meth:`finish_rapid_capture` with:

              - ``time``: 1-D sample-time axis (µs), zero at each
                segment's trigger.
              - one entry per enabled channel: ``(n_pulses, samples)``.
              - ``overflow``: 1-D int16, one entry per segment.
              - ``sampling_interval_ns, time_start_s, time_stop_s``.

            Or ``None`` if the scope timed out.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        plan = self.configure_rapid_capture(
            n_captures=int(n_pulses),
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
        )
        self.arm_rapid_capture(plan)
        self.trigger_once()
        return self.finish_rapid_capture(plan, timeout_s=timeout_s)

    # ------------------------------------------------------------------
    # Rapid-block capture (many triggers, one bulk transfer)
    # ------------------------------------------------------------------
    def configure_rapid_capture(self,
                                n_captures,
                                time_start_s,
                                time_stop_s,
                                sampling_interval_ns):
        """Plan a rapid-block capture and configure the scope memory.

        Splits the scope's memory into ``n_captures`` segments, sets
        the scope trigger delay to match ``time_start_s``, and returns
        a plan dict describing the actual applied window / timebase.
        After calling this, use :meth:`arm_rapid_capture`,
        :meth:`trigger_once` (one call per segment), and
        :meth:`finish_rapid_capture` to run the acquisition.

        Args:
            n_captures: Number of triggers/segments to capture in one
                block. Must be <= ``scope.get_max_segments()``.
            time_start_s: Start of the capture window relative to
                emission (see :meth:`run_capture` for the emission-frame
                convention).
            time_stop_s: End of the capture window relative to emission.
            sampling_interval_ns: Requested time between samples in ns.

        Returns:
            The plan dict from ``scope.plan_capture`` (with
            ``time_start_s`` / ``time_stop_s`` still stored in the
            scope's own trigger frame so :meth:`finish_rapid_capture`
            can reconstruct the time axis correctly) plus
            ``n_captures``, ``samples_per_segment``, and
            ``system_transmit_delay_us`` fields.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        delay_s = self.system_transmit_delay_us * 1e-6
        plan = self.scope.plan_capture(
            sampling_interval_ns=sampling_interval_ns,
            time_start_s=time_start_s + delay_s,
            time_stop_s=time_stop_s + delay_s,
        )
        samples_per_segment = plan["pre_trigger_samples"] + plan["post_trigger_samples"]
        max_per_seg = self.scope.configure_rapid_block(n_captures)
        if samples_per_segment > max_per_seg:
            # Undo segmentation so single-block captures still work.
            self.scope.reset_rapid_block()
            raise ValueError(
                f"Rapid capture needs {samples_per_segment} samples/segment but the "
                f"scope only allows {max_per_seg} samples/segment when split into "
                f"{n_captures} segments. Reduce n_captures, sampling rate, or window."
            )
        plan["n_captures"] = n_captures
        plan["samples_per_segment"] = samples_per_segment
        logger.debug(
            "configure_rapid_capture: n_captures=%d samples/segment=%d "
            "(max %d) window=[%.3f, %.3f] us dt=%.3f ns",
            n_captures, samples_per_segment, max_per_seg,
            plan["time_start_s"] * 1e6, plan["time_stop_s"] * 1e6,
            plan["sampling_interval_ns"],
        )
        return plan

    def arm_rapid_capture(self, plan):
        """Arm the scope for a rapid-block acquisition described by ``plan``.

        Applies the trigger delay from the plan and calls ``run_block``.
        After this returns, the scope is waiting for ``n_captures``
        triggers; call :meth:`trigger_once` that many times.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        self.scope.set_trigger_delay(plan["delay_samples"])
        self.scope.run_block(
            pre_trigger_samples=plan["pre_trigger_samples"],
            post_trigger_samples=plan["post_trigger_samples"],
            timebase=plan["timebase"],
        )
        # Small settle so the scope is fully armed before the first pulse.
        time.sleep(0.05)

    def trigger_once(self):
        """Fire one TX pulse (one scope trigger).

        Calls ``txdevice.start_trigger()`` directly — one USB round-trip
        (~107 ms on the current firmware) rather than the six that the
        SDK's ``start_sonication`` + ``stop_sonication`` wrappers do
        (~440 ms).

        Assumes:

        - ``configure_lifu(..., trigger_mode="single")`` so the firmware
          fires exactly one pulse train per ``start_trigger`` and
          auto-disarms afterwards.
        - HV is already enabled (``enable_hv_output(wait=True)``).
        - ``async_mode(False)`` is sticky from ``configure_lifu``.
        """
        self.lifu.txdevice.start_trigger()

    def finish_rapid_capture(self, plan, timeout_s=None, reset=True):
        """Wait for the rapid block to complete and bulk-transfer the data.

        Args:
            plan: The dict returned by :meth:`configure_rapid_capture`.
            timeout_s: Max time to wait for all ``n_captures`` triggers.
                ``None`` uses :data:`RAPID_READY_TIMEOUT_S` (a missed
                trigger must not hang the run); pass ``float("inf")``
                to wait indefinitely.
            reset: If True (default), reset the scope back to
                single-segment mode after retrieval so subsequent
                ``run_capture`` calls work normally.

        Raises:
            ScanAborted: ``self.abort_event`` was set while waiting.
                The scope is stopped (and reset when ``reset``).

        Returns:
            Dict with:
              - ``'time'``: 1-D time axis (ns), zero at trigger.
              - one entry per enabled channel: ``(n_captures, samples)`` mV.
              - ``'overflow'``: 1-D int16, one entry per segment.
              - ``sampling_interval_ns``, ``time_start_s``, ``time_stop_s``.
            Or ``None`` if the scope timed out.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        if timeout_s is None:
            timeout_s = RAPID_READY_TIMEOUT_S
        abort_event = getattr(self, "abort_event", None)
        wait_kw = {} if abort_event is None else {"stop_event": abort_event}
        try:
            if not self.scope.wait_ready(timeout_s=timeout_s, **wait_kw):
                # GetNoOfCaptures is only defined once the run has
                # completed or been stopped, so stop first.
                self.scope.stop()
                _check_scan_abort(self)
                try:
                    got = self.scope.get_no_of_captures()
                except Exception:  # noqa: BLE001 - diagnostic only
                    got = "?"
                logger.warning(
                    "Rapid-block wait_ready timed out after %.3f s: "
                    "scope captured %s of %d segments (missed trigger(s))",
                    timeout_s or -1.0, got, plan["n_captures"],
                )
                return None
            result = self.scope.get_data_rapid(
                samples_per_segment=plan["samples_per_segment"],
                timebase=plan["timebase"],
            )
        finally:
            if reset:
                try:
                    self.scope.reset_rapid_block()
                except Exception as e:
                    logger.warning("reset_rapid_block raised: %s", e)

        # Shift time axis into the emission frame (see run_capture for
        # details) and convert to µs so downstream ScanResult.t is in
        # µs. Also expose the actual applied window.
        delay_s = self.system_transmit_delay_us * 1e-6
        interval_ns = plan["sampling_interval_ns"]
        offset_ns = (plan["time_start_s"] - delay_s) * 1e9
        result["time"] = (result["time"] + offset_ns) * 1e-3
        result["sampling_interval_ns"] = interval_ns
        result["time_start_s"] = plan["time_start_s"] - delay_s
        result["time_stop_s"] = plan["time_stop_s"] - delay_s
        _warn_hydrophone_baseline(self, remove_pre_emission_baseline(
            result, getattr(self, "hydrophone_channel", None)))
        return result

    def run_averaged_sweep(self,
                           points,
                           apply_point,
                           time_start_s,
                           time_stop_s,
                           sampling_interval_ns,
                           n_averages=1,
                           align=True,
                           align_max_shift_samples=None,
                           chunk_size=None,
                           timeout_s=None,
                           progress="bar",
                           progress_label=None,
                           keep_repeats=False):
        """Repeat-fire each sweep point and (optionally) coherently average.

        Thin wrapper around :meth:`run_rapid_sweep`: expands ``points``
        into ``n_averages`` back-to-back triggers per point (calling
        ``apply_point`` only on the first repeat of each group, so the
        HV rail / delay profile is not re-programmed for the repeats),
        then folds the flat capture list back to per-point groups and
        averages each channel across the repeats.

        When ``align`` is ``True`` the hydrophone channel is aligned by
        cross-correlation (via
        :func:`openlifu_verification.pulse_align.align_pulse_traces`)
        before averaging so sub-sample trigger jitter doesn't smear
        the coherent sum. Non-hydrophone channels are averaged with
        the same per-point lags so they stay coherent with the
        hydrophone.

        Args:
            points, apply_point, time_start_s, time_stop_s,
            sampling_interval_ns, chunk_size, timeout_s, progress,
            progress_label: See :meth:`run_rapid_sweep`.
            n_averages: Repeats per point. ``1`` (default) reduces to
                a plain :meth:`run_rapid_sweep`.
            align: If ``True`` (default), cross-correlate repeats
                against the first repeat before averaging.
            align_max_shift_samples: Optional cap on the lag search
                (samples). ``None`` searches the full range.
            keep_repeats: If ``True``, each ``averaging`` dict also
                carries ``repeats``: the aligned per-repeat hydrophone
                traces, shape ``(n_captured, samples)``.

        Returns:
            ``(outputs, timings, averaging)`` where ``outputs`` and
            ``timings`` have the same shape as :meth:`run_rapid_sweep`
            (one entry per input point, not per repeat) and
            ``averaging`` is a list of per-point dicts with keys
            ``n_averages``, ``lags_s`` (shape ``(n_averages,)``),
            ``noise_rms`` (per-sample std RMS on the hydrophone
            channel) and, with ``keep_repeats``, ``repeats``.
        """
        n_averages = int(n_averages)
        if n_averages < 1:
            raise ValueError("n_averages must be >= 1")
        points = list(points)
        n_points = len(points)
        if n_points == 0:
            return [], [], []

        if n_averages == 1:
            outputs, timings = self.run_rapid_sweep(
                points=points,
                apply_point=apply_point,
                time_start_s=time_start_s,
                time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
                chunk_size=chunk_size,
                timeout_s=timeout_s,
                progress=progress,
                progress_label=progress_label,
            )
            averaging = [{"n_averages": 1,
                          "lags_s": np.zeros(1),
                          "noise_rms": float("nan")} for _ in outputs]
            if keep_repeats:
                hydro = self.hydrophone_channel
                for o, a in zip(outputs, averaging):
                    if o is not None:
                        a["repeats"] = np.asarray(o[hydro], dtype=float)[None, :]
            return outputs, timings, averaging

        # Expand points -> (point, repeat_idx). apply_point is only
        # called on repeat 0 of each group.
        expanded = [(pt, r) for pt in points for r in range(n_averages)]

        def _apply_once(pt_repeat):
            pt, r = pt_repeat
            if r == 0:
                apply_point(pt)

        # Chunk size, if given, applies to physical scope segments.
        # We must ensure whole groups of ``n_averages`` land in the same
        # chunk so a group is never split by an arm/xfer boundary
        # (which would break within-group alignment). Round chunk_size
        # DOWN to a multiple of n_averages.
        if chunk_size is not None and chunk_size > 0:
            eff_chunk = max(n_averages, (chunk_size // n_averages) * n_averages)
        else:
            eff_chunk = n_averages * n_points

        raw_outputs, raw_timings = self.run_rapid_sweep(
            points=expanded,
            apply_point=_apply_once,
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
            chunk_size=eff_chunk,
            timeout_s=timeout_s,
            progress=progress,
            progress_label=progress_label,
        )

        outputs = [None] * n_points
        timings = []
        averaging = []
        hydro = self.hydrophone_channel

        for i in range(n_points):
            group = raw_outputs[i * n_averages:(i + 1) * n_averages]
            group_timings = raw_timings[i * n_averages:(i + 1) * n_averages]
            captured = [g for g in group if g is not None]
            # Sum-of-timings so the caller sees the *actual* wall time
            # spent on this point (all repeats combined).
            agg_t = {
                "apply_s": sum(t.get("apply_s", 0.0) for t in group_timings),
                "trigger_s": sum(t.get("trigger_s", 0.0) for t in group_timings),
                "iter_total_s": sum(t.get("iter_total_s", 0.0) for t in group_timings),
                "arm_s": sum(t.get("arm_s", 0.0) for t in group_timings),
                "xfer_s": sum(t.get("xfer_s", 0.0) for t in group_timings),
                "captured": bool(captured),
                "chunk_index": group_timings[0].get("chunk_index")
                if group_timings else None,
                "n_averages": n_averages,
                "n_captured": len(captured),
            }
            timings.append(agg_t)

            if not captured:
                averaging.append({
                    "n_averages": n_averages,
                    "n_captured": 0,
                    "lags_s": np.zeros(n_averages),
                    "noise_rms": float("nan"),
                })
                continue

            t_axis = captured[0]["time"]
            sampling_interval_ns_actual = float(captured[0]["sampling_interval_ns"])
            dt_s = sampling_interval_ns_actual * 1e-9

            hydro_stack = np.stack(
                [np.asarray(g[hydro], dtype=float) for g in captured], axis=0,
            )
            if align and hydro_stack.shape[0] >= 2:
                aligned_hydro, lags_s = align_pulse_traces(
                    hydro_stack,
                    dt_s=dt_s,
                    max_shift_samples=align_max_shift_samples,
                    reference="first",
                )
            else:
                aligned_hydro = hydro_stack
                lags_s = np.zeros(hydro_stack.shape[0])

            # Per-sample std across repeats -> a diagnostic noise floor.
            noise_std = aligned_hydro.std(axis=0, ddof=0)
            noise_rms = float(np.sqrt(np.mean(noise_std ** 2)))

            per_point = {
                "time": t_axis,
                "sampling_interval_ns": sampling_interval_ns_actual,
                "time_start_s": captured[0].get("time_start_s"),
                "time_stop_s": captured[0].get("time_stop_s"),
                "overflow": int(np.max([g.get("overflow", 0) for g in captured])),
                hydro: np.median(aligned_hydro, axis=0),
            }
            # Aggregate any other enabled channels with the same lags so
            # they stay coherent with the hydrophone (e.g. sync channel).
            lag_samples = lags_s / dt_s if dt_s > 0 else np.zeros_like(lags_s)
            for ch in self.scope.enabled_channels:
                if ch == hydro:
                    continue
                ch_stack = [np.asarray(g[ch], dtype=float) for g in captured]
                if align and len(ch_stack) >= 2:
                    from .pulse_align import shift_trace
                    aligned_ch = np.stack(
                        [shift_trace(x, l) for x, l in zip(ch_stack, lag_samples)],
                        axis=0,
                    )
                else:
                    aligned_ch = np.stack(ch_stack, axis=0)
                per_point[ch] = np.median(aligned_ch, axis=0)
            outputs[i] = per_point
            averaging.append({
                "n_averages": n_averages,
                "n_captured": len(captured),
                "lags_s": lags_s,
                "noise_rms": noise_rms,
            })
            if keep_repeats:
                averaging[-1]["repeats"] = aligned_hydro

        return outputs, timings, averaging

    def run_rapid_sweep(self,
                        points,
                        apply_point,
                        time_start_s,
                        time_stop_s,
                        sampling_interval_ns,
                        chunk_size=None,
                        timeout_s=None,
                        progress="bar",
                        progress_label=None):
        """Run a rapid-block sweep over ``points``.

        Splits ``points`` into chunks of size ``chunk_size``. For each
        chunk:

          1. ``configure_rapid_capture`` + ``arm_rapid_capture`` — arm the
             scope for ``len(chunk)`` segments.
          2. For each point, call ``apply_point(point)`` (a caller
             supplied callback that programs the per-point state, e.g.
             ``set_focus``, ``set_pulse``, ``set_voltage``), then
             ``trigger_once()``.
          3. ``finish_rapid_capture`` — wait for all triggers and pull
             the block back in one bulk transfer.
          4. Split the ``(n_captures, samples)`` bulk buffer into a
             per-point dict (one 1-D array per enabled channel) matching
             the shape of ``run_capture`` results.

        Args:
            points: Iterable of point descriptors. Each is passed
                unchanged to ``apply_point``.
            apply_point: Callable ``apply_point(point) -> None`` that
                programs the device state for one point (delays,
                frequency, HV voltage, etc.).
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window (same semantics as ``run_capture``).
            chunk_size: Maximum points per rapid block. Defaults to
                ``len(points)`` (one big chunk). Capped internally at
                ``scope.get_max_segments()``.
            timeout_s: Max time to wait for each chunk to finish.
                ``None`` waits indefinitely.
            progress: How to report per-point progress. One of:

                - ``"bar"`` (default): tqdm progress bar with rolling
                  apply/trigger times in the description.
                - ``"log"``: emit one INFO log line per point.
                - ``"both"``: bar + log lines.
                - ``None`` / ``""``: silent.
                - a callable ``fn(point, timing) -> None``: your own
                  callback, invoked after every trigger.

            progress_label: Optional short label shown in the tqdm bar
                (e.g. ``"scan_lat"``). Ignored for other modes.

        Returns:
            ``(outputs, timings)``:

            - ``outputs``: list of per-point data dicts (same shape as
              ``run_capture``) or ``None`` for any point in a chunk
              whose transfer timed out.
            - ``timings``: list of per-point dicts with keys
              ``apply_s``, ``trigger_s``, ``arm_s`` (amortized),
              ``xfer_s`` (amortized), ``iter_total_s``, ``captured``,
              ``chunk_index``.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        points = list(points)
        n_points = len(points)
        if n_points == 0:
            return [], []
        max_segments = self.scope.get_max_segments()
        if chunk_size is None or chunk_size <= 0:
            chunk_size = n_points
        chunk_size = min(chunk_size, max_segments)

        outputs = [None] * n_points
        timings = []

        progress_cb, bar, close_bar = self._make_progress(
            progress, n_points, progress_label,
        )

        try:
            for chunk_index, chunk_start in enumerate(range(0, n_points, chunk_size)):
                chunk = points[chunk_start:chunk_start + chunk_size]
                n_captures = len(chunk)
                _check_scan_abort(self)

                t_arm_start = time.perf_counter()
                plan = self.configure_rapid_capture(
                    n_captures=n_captures,
                    time_start_s=time_start_s,
                    time_stop_s=time_stop_s,
                    sampling_interval_ns=sampling_interval_ns,
                )
                self.arm_rapid_capture(plan)
                t_arm = time.perf_counter() - t_arm_start

                per_point_timings = []
                try:
                    for point in chunk:
                        _check_scan_abort(self)
                        t_iter_start = time.perf_counter()

                        t0 = time.perf_counter()
                        apply_point(point)
                        t_apply = time.perf_counter() - t0

                        # Re-check: apply_point can take a while (delay
                        # registers, HV changes); don't fire after an abort.
                        _check_scan_abort(self)
                        t0 = time.perf_counter()
                        self.trigger_once()
                        t_trigger = time.perf_counter() - t0

                        t_iter_total = time.perf_counter() - t_iter_start
                        per_point_timings.append({
                            "apply_s": t_apply,
                            "trigger_s": t_trigger,
                            "iter_total_s": t_iter_total,
                        })
                        # Tick the bar as each trigger fires so the user sees
                        # real-time progress. Doing this after finish_rapid_capture
                        # would make the bar sit at 0 for the whole chunk and
                        # then zip to 100 % during the fast output-unpack loop.
                        if bar is not None:
                            bar.set_postfix_str(
                                f"apply={t_apply:.3f}s trigger={t_trigger:.3f}s",
                                refresh=False,
                            )
                            bar.update(1)
                except BaseException:
                    # Abort (or a device error) mid-chunk: the scope is
                    # still armed in rapid-block mode waiting for
                    # triggers that will never come.
                    _abandon_rapid_capture(self)
                    raise

                t_xfer_start = time.perf_counter()
                bulk = self.finish_rapid_capture(plan, timeout_s=timeout_s)
                t_xfer = time.perf_counter() - t_xfer_start

                arm_per_pt = t_arm / n_captures
                xfer_per_pt = t_xfer / n_captures
                logger.debug(
                    "chunk %d [%d:%d] arm=%.4fs xfer=%.4fs captured=%s",
                    chunk_index, chunk_start, chunk_start + n_captures,
                    t_arm, t_xfer, bulk is not None,
                )

                for i, (point, pt) in enumerate(zip(chunk, per_point_timings)):
                    pt.update({
                        "chunk_index": chunk_index,
                        "arm_s": arm_per_pt,
                        "xfer_s": xfer_per_pt,
                        "captured": bulk is not None,
                    })
                    if bulk is not None:
                        per_point_data = {
                            "time": bulk["time"],
                            "sampling_interval_ns": bulk["sampling_interval_ns"],
                            "time_start_s": bulk["time_start_s"],
                            "time_stop_s": bulk["time_stop_s"],
                            "overflow": bulk["overflow"][i],
                        }
                        for ch in self.scope.enabled_channels:
                            per_point_data[ch] = bulk[ch][i]
                        outputs[chunk_start + i] = per_point_data
                    timings.append(pt)
                    if progress_cb is not None:
                        progress_cb(point, pt)
        finally:
            if close_bar:
                bar.close()

        return outputs, timings

    def _make_progress(self, progress, n_points, label):
        """Turn the ``progress`` arg into (callback, tqdm_bar, close_bar).

        Returns:
            Tuple of ``(callback, bar, close_bar)``. Either component
            may be ``None`` if it doesn't apply.
        """
        if callable(progress):
            return progress, None, False
        if progress in (None, "", False):
            return None, None, False
        mode = str(progress).lower()
        if mode not in ("bar", "log", "both"):
            raise ValueError(
                f"progress must be None, a callable, or one of "
                f"'bar'/'log'/'both'; got {progress!r}."
            )

        log_cb = None
        if mode in ("log", "both"):
            def _log_cb(point, pt, _label=label):
                logger.info(
                    "%s point=%s  apply=%.4fs trigger=%.4fs iter=%.4fs",
                    _label or "sweep", _fmt_point(point),
                    pt["apply_s"], pt["trigger_s"], pt["iter_total_s"],
                )
            log_cb = _log_cb

        bar = None
        if mode in ("bar", "both"):
            try:
                from tqdm.auto import tqdm  # type: ignore
                bar = tqdm(total=n_points, desc=label or "sweep",
                           unit="pt", leave=True)
            except ImportError:
                logger.warning(
                    "progress=%r requested but tqdm is not installed; "
                    "falling back to log-only.", progress,
                )
                if log_cb is None:
                    def _fallback_cb(point, pt, _label=label):
                        logger.info(
                            "%s point=%s  apply=%.4fs trigger=%.4fs",
                            _label or "sweep", _fmt_point(point),
                            pt["apply_s"], pt["trigger_s"],
                        )
                    log_cb = _fallback_cb

        return log_cb, bar, bar is not None

    def _run_capture_block(self, pre_trigger_samples=2500, post_trigger_samples=10000, timebase=8, timeout_s=2.0):
        """Low-level: fire a TX trigger and capture N samples at a given timebase.

        Prefer :meth:`run_capture`, which accepts time-based inputs
        (``time_start_s``, ``time_stop_s``, ``sampling_interval_ns``)
        and re-applies the scope trigger delay. This method is exposed
        for callers that already know the sample counts and timebase
        they want (e.g. rapid-block mode).

        Args:
            pre_trigger_samples: Samples captured before the scope trigger.
            post_trigger_samples: Samples captured after the scope trigger
                (or after ``trigger + delay`` if a trigger delay is set).
            timebase: Picoscope timebase index.
            timeout_s: Max time to wait for the scope trigger to fire.

        Returns:
            Data dict from the scope, or ``None`` if the scope never
            saw a trigger within *timeout_s*.
        """
        if not self.scope:
            raise ValueError("No Picoscope Connected")
        _check_scan_abort(self)
        logger.debug("Sending Single Trigger...")
        self.scope.run_block(pre_trigger_samples=pre_trigger_samples, post_trigger_samples=post_trigger_samples, timebase=timebase)
        # Give the scope a moment to fully arm before firing the TX pulse.
        time.sleep(0.05)
        # Fast path: fire via txdevice.start_trigger() directly (one USB
        # round-trip ~107 ms), skipping the SDK's start_sonication /
        # stop_sonication wrappers which add 5 more round-trips for
        # bookkeeping (HV re-check, async_mode toggles). Assumes
        # configure_lifu was called with trigger_mode="single" so the
        # firmware auto-disarms after one pulse train, enable_hv_output
        # left HV energized, and async_mode(False) is sticky from
        # configure_lifu.
        self.lifu.txdevice.start_trigger()
        if not self.scope.wait_ready(timeout_s=timeout_s):
            logger.warning("Scope trigger timed out after %.3f s; no pulse captured.", timeout_s)
            return None
        return self.scope.get_data(pre_trigger_samples+post_trigger_samples, timebase)

    def set_voltage(self, voltage, wait=False):
        """
        Sets the high-voltage supply voltage.

        When using the external power supply, this sets both channels of the
        QPX600DP. When using the internal supply, this sets the LIFU
        HVController output voltage.
        """
        self._set_hv_voltage(voltage)
        if wait:
            self._wait_hv_ready(voltage)

    def enable_hv_output(self, wait=False):
        """
        Enables the high-voltage output.

        Works with either the external QPX600DP or the internal LIFU
        HVController, depending on how the tank was configured.

        Args:
            wait: If True, block until the HV rail has settled to the
                requested voltage.
        """
        if self.ext_power_supply:
            if self.hv is not None:
                self.hv.set_all_outputs(True)
        else:
            if self.lifu is not None and self.lifu.hvcontroller is not None:
                self.lifu.hvcontroller.turn_hv_on()
        self.hv_enabled = True
        if wait:
            self._wait_hv_ready()

    def disable_hv_output(self):
        """
        Disables the high-voltage output.

        Works with either the external QPX600DP or the internal LIFU
        HVController, depending on how the tank was configured.
        """
        if self.ext_power_supply:
            if self.hv is not None:
                self.hv.set_all_outputs(False)
        else:
            if self.lifu is not None and self.lifu.hvcontroller is not None:
                self.lifu.hvcontroller.turn_hv_off()
        self.hv_enabled = False

    def read_hv_voltage(self) -> float | None:
        """Measured HV rail voltage (V), or ``None`` if it can't be read.

        From the console's HV controller (``get_voltage``), or with the
        external QPX600DP the output of whichever channel is further
        from the programmed rail. Never raises: a readback is a check,
        not part of the measurement.
        """
        try:
            if self.ext_power_supply:
                if self.hv is None:
                    return None
                vs = [float(self.hv.get_output_voltage(ch)) for ch in (1, 2)]
                ref = float(self.hv_voltage) if self.hv_voltage is not None else vs[0]
                return max(vs, key=lambda v: abs(v - ref))
            if self.lifu is None or self.lifu.hvcontroller is None:
                return None
            return float(self.lifu.hvcontroller.get_voltage())
        except Exception as e:  # noqa: BLE001 - readback must not stop a run
            logger.warning("HV readback failed: %s", e)
            return None

    def _set_hv_voltage(self, voltage):
        # set_voltage is a potentially slow USB/serial round-trip; skip it
        # when the requested voltage matches what we last programmed.
        if self.hv_voltage is not None and voltage == self.hv_voltage:
            return
        if self.ext_power_supply:
            self.hv.set_voltage(voltage)
        else:
            self.lifu.hvcontroller.set_voltage(voltage)
        self.hv_voltage = voltage

    def _wait_hv_ready(self, voltage=None):
        if self.ext_power_supply:
            self.hv.wait_ready(target=voltage)
        else:
            self.lifu.hvcontroller.wait_for_settle()

    # ------------------------------------------------------------------
    # Logging utility
    # ------------------------------------------------------------------
    def add_log_file(self, path, level=logging.INFO,
                     fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s"):
        """Stream ``openlifu_verification`` log records to ``path``.

        Adds a :class:`logging.FileHandler` to the top-level
        ``openlifu_verification`` package logger. All submodule loggers
        (``openlifu_verification.verificationtank``,
        ``openlifu_verification.picoscope``, …) inherit the handler.

        This does not touch the root logger, and it does not silence any
        existing handlers — it simply mirrors the same records into the
        file. Call :meth:`remove_log_file` (or close the returned handler
        yourself) when you're done.

        Args:
            path: File path for the log. Parent dirs are created.
            level: Minimum log level captured to the file.
            fmt: ``logging`` format string. The default includes a
                timestamp, level, logger name, and the message.

        Returns:
            The :class:`logging.FileHandler` that was attached.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(fmt))
        # Make sure the package logger will forward records to the handler.
        if _PACKAGE_LOGGER.level > level or _PACKAGE_LOGGER.level == logging.NOTSET:
            _PACKAGE_LOGGER.setLevel(level)
        _PACKAGE_LOGGER.addHandler(handler)
        logger.info("Logging to %s at level %s.", path, logging.getLevelName(level))
        if not hasattr(self, "_log_handlers"):
            self._log_handlers = []
        self._log_handlers.append(handler)
        return handler

    def remove_log_file(self, handler=None):
        """Detach a file handler installed by :meth:`add_log_file`.

        Args:
            handler: The specific handler to remove; if ``None``, all
                handlers installed via :meth:`add_log_file` are removed.
        """
        handlers = getattr(self, "_log_handlers", [])
        if handler is None:
            for h in list(handlers):
                _PACKAGE_LOGGER.removeHandler(h)
                h.close()
            handlers.clear()
        else:
            _PACKAGE_LOGGER.removeHandler(handler)
            handler.close()
            if handler in handlers:
                handlers.remove(handler)

    # ------------------------------------------------------------------
    # High-level scans
    # ------------------------------------------------------------------
    def scan_1d(self, *,
                dim,
                scan_range=(-10.0, 10.0),
                num=41,
                absolute=False,
                x=0.0,
                y=0.0,
                z=None,
                time_start_s=-14e-6,
                time_stop_s=86e-6,
                sampling_interval_ns=100,
                chunk_size=0,
                timeout_s=None,
                n_averages=1,
                align=True,
                align_max_shift_samples=None,
                progress="bar") -> ScanResult:
        """Sweep the focus along a single spatial axis.

        Generic 1-D scan along ``dim`` (``"x"``, ``"y"``, or ``"z"``).
        The other two coordinates are held fixed at the values given
        by ``x``, ``y``, ``z`` (or, when ``None`` / ``0``, at the
        calibrated hydrophone position).

        Requires the tank to be already configured
        (:meth:`configure_lifu`) and HV enabled
        (:meth:`enable_hv_output` with ``wait=True``).

        Args:
            dim: Which axis to sweep. One of ``"x"``, ``"y"``, ``"z"``.
            scan_range: ``(min, max)`` in mm along ``dim``.
            num: Number of samples across ``scan_range``.
            absolute: If ``False`` (default), all three coordinates are
                interpreted relative to the calibrated
                ``hydrophone_position`` so a sweep of e.g. -1..+1 mm
                lands on the true peak. If ``True``, coordinates are
                absolute in the transducer frame.
            x, y: Fixed offsets on the non-swept lateral axes.
                Ignored for the corresponding swept dimension.
            z: Fixed depth on the non-swept axial axis (mm). ``None``
                means "at the calibrated hydrophone depth"
                (``hydrophone_position[2]``). Ignored when
                ``dim == "z"``. Always interpreted as an *absolute*
                depth when it is a fixed coord; when it is the swept
                coord and ``absolute=False``, ``scan_range`` is added
                to the calibrated ``hydrophone_position[2]``.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window for each pulse (see :meth:`run_capture` for the
                emission-relative time-base convention).
            chunk_size: Rapid-block chunk size (0 = whole sweep).
            timeout_s: Passed through to
                :meth:`finish_rapid_capture`.
            n_averages, align, align_max_shift_samples: Passed through
                to :meth:`run_averaged_sweep`.
            progress: See :meth:`run_rapid_sweep`.

        Returns:
            A :class:`ScanResult` with ``scan_type="1d"``, ``metadata["dim"]``
            giving the swept axis, and a single coord axis named
            ``"xfoci"`` / ``"yfoci"`` / ``"zfoci"``. Units are ``"Pa"``
            if a hydrophone calibration is attached, otherwise ``"mV"``.
        """
        dim = str(dim).lower()
        if dim not in ("x", "y", "z"):
            raise ValueError(f"dim must be 'x', 'y', or 'z' (got {dim!r})")

        # Origin for the "relative" mode is the calibrated peak; in
        # absolute mode the origin is (0, 0, 0). The z coord treats the
        # ``z=`` kwarg as absolute either way (matches scan_lateral).
        if absolute:
            x_origin = y_origin = z_origin = 0.0
        else:
            x_origin = float(self.hydrophone_position[0])
            y_origin = float(self.hydrophone_position[1])
            z_origin = float(self.hydrophone_position[2])
        z_fixed = z_origin if z is None else float(z)

        coord_axis = np.linspace(scan_range[0], scan_range[1], num)
        logger.info(
            "scan_1d: dim=%s, range=[%g, %g] mm (%s), num=%d, fixed x=%g mm, "
            "y=%g mm, z=%g mm; capture [%g, %g] µs @ %g ns; n_averages=%d",
            dim, scan_range[0], scan_range[1],
            "absolute" if absolute else "relative to hydrophone",
            num, float(x) + x_origin, float(y) + y_origin, z_fixed,
            time_start_s * 1e6, time_stop_s * 1e6, sampling_interval_ns,
            n_averages,
        )
        if dim == "x":
            focus_points = [
                (float(v) + x_origin, float(y) + y_origin, z_fixed)
                for v in coord_axis
            ]
            coord_key = "xfoci"
            progress_label = "scan_1d_x"
        elif dim == "y":
            focus_points = [
                (float(x) + x_origin, float(v) + y_origin, z_fixed)
                for v in coord_axis
            ]
            coord_key = "yfoci"
            progress_label = "scan_1d_y"
        else:  # dim == "z"
            focus_points = [
                (float(x) + x_origin, float(y) + y_origin, float(v) + z_origin)
                for v in coord_axis
            ]
            coord_key = "zfoci"
            progress_label = "scan_1d_z"

        def apply_point(point):
            xi, yi, zi = point
            self.set_focus(xi, yi, zi)

        outputs, timings, averaging = self.run_averaged_sweep(
            points=focus_points,
            apply_point=apply_point,
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
            n_averages=n_averages,
            align=align,
            align_max_shift_samples=align_max_shift_samples,
            chunk_size=chunk_size or len(focus_points),
            timeout_s=timeout_s,
            progress=progress,
            progress_label=progress_label,
            keep_repeats=True,
        )
        traces, t_axis, ok_mask = self._stack_hydrophone_traces(outputs)
        if traces is None:
            raise RuntimeError(f"No points captured in scan_1d(dim={dim!r}).")

        traces, units = self._convert_to_pressure(traces, self.frequency * 1e3)
        traces = traces.reshape(num, -1)
        # Per-repeat traces (NaN-padded where a repeat wasn't captured)
        # so per-point PNP can be the median over repeats, with spread.
        repeats = np.full((num, max(1, int(n_averages)), traces.shape[-1]), np.nan)
        for i, a in enumerate(a for a, ok in zip(averaging, ok_mask) if ok):
            rep = a.pop("repeats", None)
            if rep is not None:
                repeats[i, :rep.shape[0]] = rep
        repeats, _ = self._convert_to_pressure(repeats, self.frequency * 1e3)

        return ScanResult(
            scan_type="1d",
            t=t_axis,
            traces=traces,
            coords={coord_key: coord_axis},
            hydrophone_channel=self.hydrophone_channel,
            chunk_size=chunk_size or len(focus_points),
            timings=_collect_timings(timings),
            units=units,
            metadata={
                "dim": dim,
                "z_mm": float(z_fixed),
                "frequency_kHz": float(self.frequency),
                "voltage_V": float(self.hv_voltage) if self.hv_voltage is not None else float("nan"),
                "captured_mask": ok_mask,
                "hydrophone_position_mm": self.hydrophone_position.copy(),
                "focus_points_mm": np.asarray(focus_points, dtype=float),
                "absolute": bool(absolute),
                "n_averages": int(n_averages),
                "align": bool(align),
                "averaging": averaging,
                "repeat_traces": repeats,
            },
        )

    def scan_lateral(self, *,
                     x_range=(-10.0, 10.0),
                     num_x=41,
                     y_range=None,
                     num_y=1,
                     y=0.0,
                     z=None,
                     absolute=False,
                     time_start_s=-14e-6,
                     time_stop_s=86e-6,
                     sampling_interval_ns=100,
                     chunk_size=0,
                     timeout_s=None,
                     n_averages=1,
                     align=True,
                     align_max_shift_samples=None,
                     progress="bar") -> ScanResult:
        """Sweep the focus over an (x, y) grid at a fixed z.

        Requires the tank to be already configured
        (:meth:`configure_lifu`) and HV enabled
        (:meth:`enable_hv_output` with ``wait=True``).

        Args:
            x_range: ``(x_min, x_max)`` in mm.
            num_x: Number of x samples across ``x_range``.
            y_range: Optional ``(y_min, y_max)`` in mm. If ``None`` and
                ``num_y == 1`` the sweep runs a single row at ``y=y``.
            num_y: Number of y samples across ``y_range`` (1 for a line
                scan).
            y: y coordinate used when ``num_y == 1`` and ``y_range`` is
                ``None``.
            z: Fixed z depth (mm). ``None`` uses the calibrated
                ``hydrophone_position[2]``.
            absolute: If ``False`` (default), ``x_range``/``y_range``/``y``
                are relative to the calibrated ``hydrophone_position``
                so a sweep of e.g. -1..+1 mm around 0 lands on the true
                peak. If ``True``, the coordinates are absolute in the
                transducer frame.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window for each pulse.
            chunk_size: Rapid-block chunk size (0 = whole sweep).
            timeout_s: Passed through to
                :meth:`finish_rapid_capture`.
            progress: See :meth:`run_rapid_sweep`.

        Returns:
            A :class:`ScanResult` with ``scan_type="lateral"``. Coord
            axes are ``yfoci``, ``xfoci`` (only ``xfoci`` if ``num_y ==
            1``). Units are ``"Pa"`` if a hydrophone calibration is
            attached, otherwise ``"mV"``.
        """
        if z is None:
            z = float(self.hydrophone_position[2])
        x_off, y_off = (0.0, 0.0) if absolute else (
            float(self.hydrophone_position[0]), float(self.hydrophone_position[1])
        )

        xfoci = np.linspace(x_range[0], x_range[1], num_x)
        if num_y > 1:
            if y_range is None:
                raise ValueError("y_range must be given when num_y > 1.")
            yfoci = np.linspace(y_range[0], y_range[1], num_y)
        else:
            yfoci = np.array([float(y)])

        if num_y > 1:
            logger.info(
                "scan_2d: x=[%g, %g] mm (%d), y=[%g, %g] mm (%d), z=%g mm "
                "(%s); capture [%g, %g] µs @ %g ns; n_averages=%d",
                x_range[0], x_range[1], num_x,
                y_range[0], y_range[1], num_y, float(z),
                "absolute" if absolute else "relative to hydrophone",
                time_start_s * 1e6, time_stop_s * 1e6, sampling_interval_ns,
                n_averages,
            )
        else:
            logger.info(
                "scan_lateral: x=[%g, %g] mm (%d) at y=%g mm, z=%g mm (%s); "
                "capture [%g, %g] µs @ %g ns; n_averages=%d",
                x_range[0], x_range[1], num_x, float(y), float(z),
                "absolute" if absolute else "relative to hydrophone",
                time_start_s * 1e6, time_stop_s * 1e6, sampling_interval_ns,
                n_averages,
            )

        focus_points = [(float(xi) + x_off, float(yi) + y_off, float(z))
                        for yi in yfoci for xi in xfoci]

        def apply_point(point):
            xi, yi, zi = point
            self.set_focus(xi, yi, zi)

        outputs, timings, averaging = self.run_averaged_sweep(
            points=focus_points,
            apply_point=apply_point,
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
            n_averages=n_averages,
            align=align,
            align_max_shift_samples=align_max_shift_samples,
            chunk_size=chunk_size or len(focus_points),
            timeout_s=timeout_s,
            progress=progress,
            progress_label="scan_lat" if num_y == 1 else "scan_2d",
        )
        traces, t_axis, ok_mask = self._stack_hydrophone_traces(outputs)
        if traces is None:
            raise RuntimeError("No points captured in scan_lateral.")

        traces, units = self._convert_to_pressure(traces, self.frequency * 1e3)

        if num_y > 1:
            traces = traces.reshape(num_y, num_x, -1)
            coords = {"yfoci": yfoci, "xfoci": xfoci}
        else:
            traces = traces.reshape(num_x, -1)
            coords = {"xfoci": xfoci}

        return ScanResult(
            scan_type="lateral" if num_y == 1 else "2d",
            t=t_axis,
            traces=traces,
            coords=coords,
            hydrophone_channel=self.hydrophone_channel,
            chunk_size=chunk_size or len(focus_points),
            timings=_collect_timings(timings),
            units=units,
            metadata={
                "z_mm": float(z),
                "frequency_kHz": float(self.frequency),
                "voltage_V": float(self.hv_voltage) if self.hv_voltage is not None else float("nan"),
                "captured_mask": ok_mask,
                "hydrophone_position_mm": self.hydrophone_position.copy(),
                "focus_points_mm": np.asarray(focus_points, dtype=float),
                "absolute": bool(absolute),
                "n_averages": int(n_averages),
                "align": bool(align),
                "averaging": averaging,
            },
        )

    def scan_2d(self, *,
                x_range=(-4.0, 4.0),
                num_x=9,
                y_range=(-4.0, 4.0),
                num_y=9,
                z=None,
                absolute=False,
                time_start_s=-14e-6,
                time_stop_s=86e-6,
                sampling_interval_ns=100,
                chunk_size=0,
                timeout_s=None,
                n_averages=1,
                align=True,
                align_max_shift_samples=None,
                progress="bar") -> ScanResult:
        """Convenience wrapper: 2-D focus grid.

        Same as :meth:`scan_lateral` with ``num_y > 1``. Returns a
        :class:`ScanResult` with ``scan_type="2d"``.
        """
        return self.scan_lateral(
            x_range=x_range, num_x=num_x,
            y_range=y_range, num_y=num_y,
            z=z,
            absolute=absolute,
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
            chunk_size=chunk_size,
            timeout_s=timeout_s,
            n_averages=n_averages,
            align=align,
            align_max_shift_samples=align_max_shift_samples,
            progress=progress,
        )

    def scan_frequency(self, *,
                       frequencies_kHz,
                       duration_usec,
                       time_start_s=-14e-6,
                       time_stop_s=86e-6,
                       sampling_interval_ns=100,
                       timeout_s=None,
                       n_averages=1,
                       align=True,
                       align_max_shift_samples=None,
                       progress="bar") -> ScanResult:
        """Sweep the TX pulse frequency at the current focus.

        Requires that :meth:`apply_pulse` / :meth:`configure_lifu`,
        :meth:`set_focus` and :meth:`enable_hv_output` have already
        been called.

        Uses the same capture path as :meth:`capture_pulse_train`
        (``pulse_sequence.py`` / :meth:`calibrate_hydrophone_depth`):
        the LIFU is reconfigured once for a single-mode train of
        ``n_averages`` pulses, then for each frequency the pulse
        registers are rewritten and one ``start_trigger`` fires the
        whole train into its own ``n_averages``-segment rapid block.
        The previous LIFU config and focus are restored afterwards.

        Args:
            frequencies_kHz: 1-D iterable of frequencies to sweep.
            duration_usec: Pulse duration (us) reused at every point;
                the number of cycles per pulse is
                ``int(duration_usec * frequency_kHz / 1000)``.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window.
            timeout_s: Per-frequency capture timeout. ``None`` uses
                ``n_averages * interval + 2 s``.
            n_averages: Pulses per frequency (coherently averaged).
            align: Cross-correlate pulses before averaging.
            align_max_shift_samples: Optional cap on the lag search.
            progress: ``"bar"`` / ``"log"`` / ``"both"`` / ``None`` or a
                callable, see :meth:`run_rapid_sweep`.

        Returns:
            A :class:`ScanResult` with ``scan_type="frequency"`` and
            coord ``freq_kHz``.
        """
        if self.lifu_config is None:
            raise RuntimeError(
                "scan_frequency needs a configured LIFU; call apply_pulse first."
            )
        freqs = np.asarray(list(frequencies_kHz), dtype=float)
        n_averages = int(n_averages)
        if n_averages < 1:
            raise ValueError("n_averages must be >= 1")
        if freqs.size:
            logger.info(
                "scan_frequency: %d freqs from %g to %g kHz, duration=%g µs; "
                "capture [%g, %g] µs @ %g ns; n_averages=%d",
                freqs.size, float(freqs.min()), float(freqs.max()),
                float(duration_usec),
                time_start_s * 1e6, time_stop_s * 1e6, sampling_interval_ns,
                n_averages,
            )

        base_config = dict(self.lifu_config)
        focus_args = self.focus_args
        interval_s = float(base_config["interval_msec"]) * 1e-3
        if timeout_s is None:
            timeout_s = n_averages * interval_s + 2.0

        def _restore_focus():
            if focus_args is not None:
                x, y, z, apo = focus_args
                self.set_focus(x, y, z, apodizations=apo)

        progress_cb, bar, close_bar = self._make_progress(
            progress, len(freqs), "scan_freq",
        )
        outputs, timings, averaging = [], [], []
        hydro = self.hydrophone_channel
        try:
            # Same LIFU setup as capture_pulse_train callers: single
            # mode, one train of n_averages pulses per start_trigger.
            self.configure_lifu(**{
                **base_config,
                "duration_usec": float(duration_usec),
                "pulse_count": n_averages,
                "pulse_train_interval_msec": 0,
                "pulse_train_count": 1,
                "trigger_mode": "single",
            })
            _restore_focus()

            for f in freqs:
                t0 = time.perf_counter()
                self.set_pulse(frequency_kHz=float(f), duration_usec=duration_usec)
                t_apply = time.perf_counter() - t0
                t0 = time.perf_counter()
                bulk = self.capture_pulse_train(
                    n_pulses=n_averages,
                    time_start_s=time_start_s,
                    time_stop_s=time_stop_s,
                    sampling_interval_ns=sampling_interval_ns,
                    timeout_s=timeout_s,
                )
                t_capture = time.perf_counter() - t0
                pt = {"apply_s": t_apply, "trigger_s": t_capture,
                      "iter_total_s": t_apply + t_capture,
                      "captured": bulk is not None}
                timings.append(pt)

                if bulk is None:
                    logger.warning("scan_frequency: %g kHz timed out", f)
                    outputs.append(None)
                    averaging.append({"n_averages": n_averages, "n_captured": 0,
                                      "lags_s": np.zeros(n_averages),
                                      "noise_rms": float("nan")})
                else:
                    dt_s = float(bulk["sampling_interval_ns"]) * 1e-9
                    stack = np.atleast_2d(np.asarray(bulk[hydro], dtype=float))
                    if align and stack.shape[0] >= 2:
                        aligned, lags_s = align_pulse_traces(
                            stack, dt_s=dt_s,
                            max_shift_samples=align_max_shift_samples,
                            reference="first",
                        )
                    else:
                        aligned, lags_s = stack, np.zeros(stack.shape[0])
                    noise_std = aligned.std(axis=0, ddof=0)
                    outputs.append({"time": bulk["time"],
                                    hydro: np.median(aligned, axis=0)})
                    averaging.append({
                        "n_averages": n_averages,
                        "n_captured": stack.shape[0],
                        "lags_s": lags_s,
                        "noise_rms": float(np.sqrt(np.mean(noise_std ** 2))),
                    })

                if bar is not None:
                    bar.set_postfix_str(f"{f:g} kHz", refresh=False)
                    bar.update(1)
                if progress_cb is not None:
                    progress_cb(float(f), pt)
        finally:
            if close_bar:
                bar.close()
            self.configure_lifu(**base_config)
            _restore_focus()

        traces, t_axis, ok_mask = self._stack_hydrophone_traces(outputs)
        if traces is None:
            raise RuntimeError("No points captured in scan_frequency.")
        # Per-point frequency lookup for pressure conversion.
        good_freqs_kHz = freqs[ok_mask] if not ok_mask.all() else freqs
        traces, units = self._convert_to_pressure(traces, good_freqs_kHz * 1e3)
        return ScanResult(
            scan_type="frequency",
            t=t_axis,
            traces=traces,
            coords={"freq_kHz": good_freqs_kHz},
            hydrophone_channel=self.hydrophone_channel,
            chunk_size=n_averages,
            timings=_collect_timings(timings),
            units=units,
            metadata={
                "voltage_V": float(self.hv_voltage) if self.hv_voltage is not None else float("nan"),
                "duration_usec": float(duration_usec),
                "captured_mask": ok_mask,
                "hydrophone_position_mm": self.hydrophone_position.copy(),
                "n_averages": int(n_averages),
                "align": bool(align),
                "averaging": averaging,
            },
        )

    def scan_voltage(self, *,
                     voltages_V,
                     time_start_s=-14e-6,
                     time_stop_s=86e-6,
                     sampling_interval_ns=100,
                     chunk_size=0,
                     timeout_s=None,
                     n_averages=1,
                     align=True,
                     align_max_shift_samples=None,
                     progress="bar") -> ScanResult:
        """Sweep the HV rail voltage at the current focus/pulse profile.

        Each point calls :meth:`set_voltage` with ``wait=True`` before
        firing the trigger, which adds ~50-200 ms per point for HV
        settling. Requires that :meth:`enable_hv_output` was called
        already.

        Args:
            voltages_V: 1-D iterable of voltages to sweep.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window.
            chunk_size: Rapid-block chunk size (0 = whole sweep).
            timeout_s: Passed through to
                :meth:`finish_rapid_capture`.
            progress: See :meth:`run_rapid_sweep`.

        Returns:
            A :class:`ScanResult` with ``scan_type="voltage"`` and
            coord ``voltage_V``.
        """
        voltages = np.asarray(list(voltages_V), dtype=float)
        if voltages.size:
            logger.info(
                "scan_voltage: %d voltages from %g to %g V; capture [%g, %g] "
                "µs @ %g ns; n_averages=%d",
                voltages.size, float(voltages.min()), float(voltages.max()),
                time_start_s * 1e6, time_stop_s * 1e6, sampling_interval_ns,
                n_averages,
            )

        hv_readback = []

        def apply_point(voltage):
            self.set_voltage(float(voltage), wait=True)
            # Read the rail back once it has settled, just before the
            # point's pulses (one console round trip per point).
            hv_readback.append(self.read_hv_voltage())

        outputs, timings, averaging = self.run_averaged_sweep(
            points=voltages.tolist(),
            apply_point=apply_point,
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
            n_averages=n_averages,
            align=align,
            align_max_shift_samples=align_max_shift_samples,
            chunk_size=chunk_size or len(voltages),
            timeout_s=timeout_s,
            progress=progress,
            progress_label="scan_voltage",
        )
        traces, t_axis, ok_mask = self._stack_hydrophone_traces(outputs)
        if traces is None:
            raise RuntimeError("No points captured in scan_voltage.")
        traces, units = self._convert_to_pressure(traces, self.frequency * 1e3)
        return ScanResult(
            scan_type="voltage",
            t=t_axis,
            traces=traces,
            coords={"voltage_V": voltages[ok_mask] if not ok_mask.all() else voltages},
            hydrophone_channel=self.hydrophone_channel,
            chunk_size=chunk_size or len(voltages),
            timings=_collect_timings(timings),
            units=units,
            metadata={
                "frequency_kHz": float(self.frequency),
                "captured_mask": ok_mask,
                "hydrophone_position_mm": self.hydrophone_position.copy(),
                "n_averages": int(n_averages),
                "align": bool(align),
                "averaging": averaging,
                # Measured rail per point (V; NaN where unreadable),
                # read after settling and before the point's pulses.
                "hv_readback_V": np.array(
                    [np.nan if v is None else float(v) for v in hv_readback]),
            },
        )

    def _stack_hydrophone_traces(self, outputs):
        """Pack the hydrophone channel from ``run_rapid_sweep`` outputs.

        Returns:
            ``(traces, t_axis, mask)``. ``traces`` has shape ``(n_ok,
            samples)``, ``t_axis`` is the common time axis in µs, and
            ``mask`` is a bool array over the input ``outputs``. All
            three are ``None`` if nothing was captured.
        """
        hydro = self.hydrophone_channel
        mask = np.array([o is not None for o in outputs], dtype=bool)
        if not mask.any():
            return None, None, None
        good = [o for o in outputs if o is not None]
        t_axis = good[0]["time"]
        traces = np.stack([o[hydro] for o in good], axis=0)
        return traces, t_axis, mask

    def get_peak_voltage(self, x, y, z,
                         time_start_s=-30e-6,
                         time_stop_s=90e-6,
                         sampling_interval_ns=100):
        """
        Sets the focus to the given coordinates and returns the peak-to-peak
        voltage from the hydrophone channel.
        """
        self.set_focus(x, y, z)
        data = self.run_capture(
            time_start_s=time_start_s,
            time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
        )
        signal = data[self.hydrophone_channel]
        peak_to_peak = np.max(signal) - np.min(signal)
        return peak_to_peak

    def measure_pressure(self, x, y, z, *,
                         time_start_s=-14e-6,
                         time_stop_s=86e-6,
                         sampling_interval_ns=100,
                         timeout_s=2.0,
                         n_averages=1,
                         align=True,
                         align_max_shift_samples=None):
        """Fire one (or several) pulses at ``(x, y, z)`` and return the trace + RMS.

        Steers to the focus, captures the hydrophone trace, and
        (if a hydrophone calibration is attached) converts it from mV
        to Pa via the single-frequency lookup at ``self.frequency``.

        When ``n_averages > 1`` the hydrophone trace is captured that
        many times, optionally aligned by
        cross-correlation (:func:`~openlifu_verification.pulse_align.align_pulse_traces`)
        and median-combined before RMS/vpp are computed. If the LIFU
        is configured with ``pulse_count == n_averages`` the whole
        train is captured from one trigger via
        :meth:`capture_pulse_train` (rapid block); otherwise each
        repeat is a separate trigger + :meth:`run_capture`.

        Args:
            x, y, z: Focus in mm.
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window.
            timeout_s: Max wait for the scope trigger.
            n_averages: Number of pulses to fire and coherently
                average at this point. Defaults to ``1``.
            align: If ``True`` (default), cross-correlate repeats
                against the first repeat before averaging.
            align_max_shift_samples: Optional cap on the alignment
                lag search (samples).

        Returns:
            Dict with:

            - ``t``: 1-D time axis (us), zero at emission.
            - ``trace``: 1-D signal, in ``units``. When
              ``n_averages > 1``, the per-sample median of the
              aligned repeats.
            - ``pulse_traces``: ``(n, samples)`` aligned repeats in
              ``units`` (one row when ``n_averages == 1``).
            - ``rms``: scalar RMS over the whole window.
            - ``vpp``: scalar peak-to-peak amplitude.
            - ``units``: ``"Pa"`` if a hydrophone is attached,
              otherwise ``"mV"``.
            - ``n_averages``: number of repeats actually captured
              (may be less than requested if the scope timed out on
              some repeats).

            Or ``None`` if every scope capture timed out.
        """
        n_averages = int(n_averages)
        if n_averages < 1:
            raise ValueError("n_averages must be >= 1")

        self.set_focus(x, y, z)
        cfg = self.lifu_config or {}
        if n_averages > 1 and cfg.get("pulse_count") == n_averages:
            bulk = self.capture_pulse_train(
                n_pulses=n_averages,
                time_start_s=time_start_s,
                time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
                timeout_s=timeout_s + n_averages * float(cfg["interval_msec"]) * 1e-3,
            )
            if bulk is None:
                return None
            stack = np.atleast_2d(np.asarray(bulk[self.hydrophone_channel], dtype=float))
            t_axis = bulk["time"]
        else:
            traces_mv: list[np.ndarray] = []
            t_axis = None
            for _ in range(n_averages):
                data = self.run_capture(
                    time_start_s=time_start_s,
                    time_stop_s=time_stop_s,
                    sampling_interval_ns=sampling_interval_ns,
                    timeout_s=timeout_s,
                )
                if data is None:
                    continue
                traces_mv.append(np.asarray(data[self.hydrophone_channel], dtype=float))
                if t_axis is None:
                    t_axis = data["time"]
            if not traces_mv:
                return None
            stack = np.stack(traces_mv, axis=0)

        if stack.shape[0] > 1 and align:
            aligned, _lags = align_pulse_traces(
                stack,
                dt_s=float(sampling_interval_ns) * 1e-9,
                max_shift_samples=align_max_shift_samples,
            )
        else:
            aligned = stack
        trace_mv = np.median(aligned, axis=0)

        if self.hydrophone is not None and self.use_calibration:
            trace = np.asarray(
                self.hydrophone.mv_to_pa(trace_mv, self.frequency * 1e3),
                dtype=float,
            )
            pulse_traces = np.asarray(
                self.hydrophone.mv_to_pa(aligned, self.frequency * 1e3),
                dtype=float,
            )
            units = "Pa"
        else:
            trace = trace_mv
            pulse_traces = aligned
            units = "mV"
        return {
            "t": t_axis,
            "trace": trace,
            "pulse_traces": pulse_traces,
            "rms": float(np.sqrt(np.mean(trace ** 2))),
            "vpp": float(np.max(trace) - np.min(trace)),
            "units": units,
            "n_averages": stack.shape[0],
        }

    # ------------------------------------------------------------------
    # Hydrophone calibration + position
    # ------------------------------------------------------------------
    def attach_hydrophone(self, hydrophone):
        """Attach (or replace) the hydrophone calibration.

        Once attached, subsequent scans convert traces from voltage
        (mV) to pressure (Pa) using the calibrated V/Pa sensitivity at
        the pulse frequency. Pass ``None`` to detach and go back to
        raw mV.

        Args:
            hydrophone: A :class:`Hydrophone` instance, a path to a
                ``.txt`` calibration file, or ``None``.
        """
        if hydrophone is None:
            self.hydrophone = None
            return None
        if isinstance(hydrophone, (str, Path)):
            hydrophone = Hydrophone(hydrophone)
        self.hydrophone = hydrophone
        return hydrophone

    def save_calibration(self, path=None):
        """Persist hydrophone state (position + last-used ID) to JSON.

        Writes both ``hydrophone_position_mm`` and, when a
        :class:`Hydrophone` is attached, ``hydrophone_id`` so the next
        run can auto-instantiate the same device.

        Args:
            path: Destination path; defaults to
                ``self.calibration_path``.

        Returns:
            The path written.
        """
        if path is None:
            path = self.calibration_path
        if path is None:
            raise ValueError("No calibration_path configured.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hydrophone_position_mm": self.hydrophone_position.tolist(),
        }
        hydro_id = self._current_hydrophone_id()
        if hydro_id:
            payload["hydrophone_id"] = hydro_id
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(
            "Saved hydrophone state to %s (position=%s, id=%r)",
            path, self.hydrophone_position.tolist(), hydro_id or "",
        )
        return path

    def load_calibration(self, path=None):
        """Load hydrophone state (position + optional ID) from JSON.

        If the file carries a ``hydrophone_id`` and no hydrophone is
        currently attached, this method attempts to auto-instantiate
        a :class:`Hydrophone` from that ID and assigns it to
        ``self.hydrophone`` so subsequent scans convert traces from mV
        to Pa without the caller having to pass ``--hydrophone`` again.

        Args:
            path: Source path; defaults to ``self.calibration_path``.

        Returns:
            The loaded 3-vector position in mm.
        """
        if path is None:
            path = self.calibration_path
        if path is None:
            raise ValueError("No calibration_path configured.")
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        pos = np.array(data["hydrophone_position_mm"], dtype=float).reshape(3)
        self.hydrophone_position = pos
        hydro_id = data.get("hydrophone_id")
        if hydro_id and self.hydrophone is None:
            try:
                self.hydrophone = Hydrophone(str(hydro_id))
            except Exception as e:
                logger.warning(
                    "Could not auto-attach hydrophone %r from %s: %s",
                    hydro_id, path, e,
                )
        return pos

    def _current_hydrophone_id(self) -> str:
        """Best-effort hydrophone ID for the currently-attached device."""
        if self.hydrophone is None:
            return ""
        try:
            return str(self.hydrophone.metadata.get("HYD_SN", ""))
        except Exception:
            return ""

    def calibrate_hydrophone_depth(self, *,
                                    voltage_V: float = 30.0,
                                    n_pulses: int = 32,
                                    duration_usec: float = 8.0,
                                    interval_msec: float | None = None,
                                    skip_us: float | None = None,
                                    time_start_us: float = 0.0,
                                    time_stop_us: float = 100.0,
                                    sampling_interval_ns: float = 100.0,
                                    hydrophone_range_mv: int | None = None,
                                    align: bool = True,
                                    align_max_shift_ns: float = 500.0,
                                    z_focus_mm: float | None = None,
                                    store: bool = True,
                                    save: bool = False,
                                    expected_mm: float | None = None,
                                    search_half_width_mm: float = DEPTH_CAL_SEARCH_HALF_WIDTH_MM,
                                    min_snr: float | None = None,
                                    method: str = "auto",
                                    ) -> dict:
        """Estimate the array\u2192hydrophone axial distance from a plane-wave pulse.

        Fires ``n_pulses`` short bursts steered at an effectively
        infinite depth (``set_focus(0, 0, 1e6)``) so all transducer
        elements fire simultaneously and emit a plane wave along +z.
        The returned pulse train is coherently averaged, the first
        RF crest after ``skip_us`` is located, the picker walks back
        from it to the signal onset (see
        :func:`~openlifu_verification.arrival_time.find_first_arrival_us`),
        and that time is multiplied by the
        speed of sound to yield the axial distance.

        For a plane wave at a frequency with a stored pulse template
        (:mod:`~openlifu_verification.plane_wave_match`, currently
        155 kHz) the depth instead comes from matching the whole
        averaged trace against the template, which does not depend on
        the small first crest and so is far less noise-sensitive.
        The match's correlation is also a check on the tank: below the
        template's ``min_correlation`` :class:`PlaneWaveShapeMismatch`
        is raised. The onset pick is still made and returned
        (``onset_*`` keys) for comparison.

        This method updates ``self.hydrophone_position[2]`` in place
        when ``store=True`` (default). It does *not* touch x/y --
        run :meth:`find_peak` afterwards for those.

        Args:
            voltage_V: HV rail during the calibration pulses.
                Defaults to 30 V so the plane wave has enough
                amplitude to swamp the noise floor even without
                focusing.
            n_pulses: Number of pulses to fire in one rapid-block
                capture (default 32). More pulses \u2192 lower noise
                floor but more wall-time.
            duration_usec: Burst duration in us (default 8).
                Short bursts localize the envelope peak better than
                the standard 20-cycle burst.
            interval_msec: Interval between pulses in the train (ms).
                Defaults to :attr:`DEFAULT_INTERVAL_MSEC`.
            skip_us: Exclude everything before this time from the
                arrival-time search. ``None`` (default) auto-computes
                it as ``duration_usec + max_delay_us +
                AUTO_SKIP_GUARD_US`` so the dead zone brackets the
                transmit burst's EM pickup window (the last element
                finishes radiating at ``max_delay_us +
                duration_usec``). Pass a float to force an override.
            time_start_us, time_stop_us, sampling_interval_ns:
                Scope capture window and timebase.
            hydrophone_range_mv: Optional override for the scope
                vertical range on the hydrophone channel; leaves the
                current range alone when ``None``.
            align: Cross-correlate repeats before averaging.
            align_max_shift_ns: Cross-correlation lag search bound.
            z_focus_mm: If ``None`` (default), fire a plane wave
                (``set_focus(0, 0, 1e6)`` — all elements fire
                simultaneously). If a numeric value is given, steer
                to that on-axis focus in mm and subtract the
                transducer's max element delay from the picked
                arrival time so the returned ``distance_mm`` remains
                the one-way array→hydrophone normal distance. When
                the hydrophone sits at the focus this cancels
                exactly; off-focus this is a first-order
                approximation.
            store: If ``True`` (default), update
                ``self.hydrophone_position[2]`` in place.
            save: If ``True``, also persist via
                :meth:`save_calibration`.
            expected_mm: Expected array-to-hydrophone distance (e.g.
                the laser-aligned 50 mm). When given, the arrival is
                searched for only within ``search_half_width_mm`` of it,
                and the quiet stretch before that window gives the noise
                level for ``min_snr``.
            search_half_width_mm: Half-width of that search window (mm).
            min_snr: If given, require the search window's peak to be at
                least this many times the robust noise RMS, and reject an
                arrival picked at the very start of the search window
                (noise, not an onset). Failing either raises
                :class:`DepthNotFound`.
            method: ``"auto"`` (default) uses the matched filter for a
                plane wave when a template exists for the frequency and
                burst length and ``expected_mm`` is given, else the
                onset picker. ``"onset"`` forces the onset picker;
                ``"matched"`` requires the matched filter (``ValueError``
                if it can't be used).

        Raises:
            DepthNotFound: No trustworthy arrival (signal below the
                plane-wave amplitude gate, below ``min_snr``, not found,
                or only at the edge of the search window).
            PlaneWaveShapeMismatch: Matched filter used and the trace's
                correlation with the template is below its
                ``min_correlation`` (distorted plane wave).

        Returns:
            Dict with:

              - ``distance_mm``: Estimated array\u2192hydrophone
                distance in mm.
              - ``method``: ``"matched"`` or ``"onset"`` -- which
                estimate ``distance_mm`` is.
              - ``arrival_us``: Estimated arrival time (us, **before**
                the max-delay adjustment): the onset pick, or with the
                matched filter the on-axis arrival ``distance_mm / SoS``.
              - ``onset_arrival_us``, ``onset_distance_mm``: The onset
                picker's result (``None`` if it found none while the
                matched filter did).
              - ``match_correlation``, ``match_min_correlation``,
                ``match_t_us``, ``match_template``, ``match_window_us``:
                Matched-filter correlation, its gate, and the
                best-fitting template scaled to the trace (``None``
                when not used).
              - ``first_peak_us``: First qualifying RF crest.
              - ``onset_to_peak_us``: ``first_peak_us - arrival_us``
                (a quarter cycle for an ideal hard-onset sinusoid).
              - ``max_delay_us``: The transducer's max element
                delay for the requested focus (0 when firing a
                plane wave). This is subtracted from
                ``arrival_us`` before computing ``distance_mm``.
              - ``z_focus_mm``: The focus depth actually used
                (``None`` for plane wave).
              - ``sos_m_per_s``: Speed of sound used.
              - ``system_transmit_delay_us``: Trigger-to-emission
                delay used for the time axis.
              - ``mean_trace``, ``t_us``: The aggregated waveform
                (per-sample median across pulses).
              - ``pulse_traces``: The aligned, baseline-subtracted
                per-pulse traces that were aggregated.
              - ``n_pulses_used``: How many pulses were actually
                aggregated.
              - ``snr``, ``noise_rms_mv``, ``search_window_us``: The
                detection margin and where the arrival was searched
                for (``snr`` is ``None`` without ``expected_mm`` /
                ``min_snr``).
        """
        from .arrival_time import find_first_arrival_us
        from .plane_wave_match import load_template, match_plane_wave_depth
        from .pulse_align import align_pulse_traces

        if method not in ("auto", "onset", "matched"):
            raise ValueError(f"method must be auto, onset or matched, not {method!r}")
        if self.arr is None:
            raise RuntimeError(
                "Transducer array not loaded; cannot compute delays.",
            )

        resolved = self.apply_pulse(
            frequency_kHz=self.frequency,
            voltage=voltage_V,
            duration_usec=duration_usec,
            interval_msec=interval_msec,
            pulse_count=n_pulses,
            trigger_mode="single",
        )
        # Plane wave (``z_focus_mm is None``) or steered focus.
        # For a plane wave the effective z is ~infinity so every
        # element has the same delay (max_delay ~ 0).
        if z_focus_mm is None:
            focus_z_mm = 1_000_000.0
            max_delay_us = 0.0
        else:
            focus_z_mm = float(z_focus_mm)
            positions_mm = np.asarray(
                self.arr.get_positions(units="mm"), dtype=float,
            )
            focus_vec_mm = np.array([0.0, 0.0, focus_z_mm])
            distances_mm = np.linalg.norm(
                focus_vec_mm - positions_mm, axis=1,
            )
            tof_us = distances_mm * 1e-3 / SPEED_OF_SOUND * 1e6
            # ``set_focus`` sets delays = tof.max() - tof, so the
            # innermost (closest to focus) element fires last at
            # t = tof.max() - tof.min().
            max_delay_us = float(tof_us.max() - tof_us.min())
        self.set_focus(0.0, 0.0, focus_z_mm)
        if hydrophone_range_mv is not None:
            self.set_hydrophone_range(int(hydrophone_range_mv))
        self.enable_hv_output(wait=True)

        interval_s = float(resolved["interval_msec"]) * 1e-3
        timeout_s = n_pulses * interval_s + 2.0

        bulk = self.capture_pulse_train(
            n_pulses=n_pulses,
            time_start_s=float(time_start_us) * 1e-6,
            time_stop_s=float(time_stop_us) * 1e-6,
            sampling_interval_ns=float(sampling_interval_ns),
            timeout_s=timeout_s,
        )
        if bulk is None:
            raise RuntimeError(
                "Rapid-block capture timed out during depth calibration.",
            )

        t_us = np.asarray(bulk["time"], dtype=float)
        traces_mv = np.asarray(bulk[self.hydrophone_channel], dtype=float)
        # Per-sample median across pulses (in mV; calibration is
        # amplitude-independent so we don't need Pa). The median is
        # robust to the occasional outlier pulse.
        dt_s = float(t_us[1] - t_us[0]) * 1e-6
        if align and traces_mv.shape[0] >= 2 and dt_s > 0:
            max_shift_samples = max(
                1, int(np.ceil(align_max_shift_ns * 1e-9 / dt_s))
            )
            aligned, _lags = align_pulse_traces(
                traces_mv, dt_s=dt_s,
                max_shift_samples=max_shift_samples,
                reference="first",
            )
        else:
            aligned = traces_mv
        mean_trace = np.median(aligned, axis=0)

        # Auto-compute the dead zone when the caller didn't force one.
        # The last element to fire finishes radiating at
        # ``max_delay_us + duration_usec``, so EM pickup from the
        # transmit burst can leak into the hydrophone cable up to that
        # time plus however long the preamp takes to settle.
        # AUTO_SKIP_GUARD_US is an empirically comfortable settling
        # margin for the 400 kHz TXMs; override via ``skip_us`` if
        # needed.
        if skip_us is None:
            skip_us = float(duration_usec) + float(max_delay_us) + AUTO_SKIP_GUARD_US
            logger.debug(
                "calibrate_hydrophone_depth: auto skip_us=%.2f us "
                "(duration=%.2f + max_delay=%.2f + %.2f us guard)",
                skip_us, duration_usec, max_delay_us, AUTO_SKIP_GUARD_US,
            )
        else:
            skip_us = float(skip_us)

        # DC-remove the averaged trace before picking. Plane-wave
        # excitations fire every element at the same instant, which
        # produces a much larger instantaneous current step on the HV
        # rail than a staggered focused shot. That step couples
        # capacitively into the hydrophone preamp's AC-coupling
        # network and leaves a slowly-decaying baseline sitting
        # underneath the acoustic burst. A positive baseline inflates
        # ``global_peak`` and lets pre-arrival noise clear the
        # prominence threshold; a negative one suppresses the real
        # crest.
        #
        # The baseline window is the first ZERO_WINDOW_US immediately
        # after ``skip_us`` -- the EM pickup inside the skip window is
        # exactly what we're trying to reject, so sampling it would
        # defeat the correction. Immediately after the burst ends is
        # quiet (acoustic hasn't arrived yet; EM pickup has settled)
        # and still well before the earliest expected arrival.
        baseline_window_us = ZERO_WINDOW_US
        base_mask = (t_us >= skip_us) & (t_us < skip_us + baseline_window_us)
        if int(base_mask.sum()) >= 8:
            baseline_mv = float(np.median(mean_trace[base_mask]))
        else:
            # Window too narrow (short capture / coarse sampling);
            # widen to the first 10 % of the post-skip window so we
            # still get a usable baseline estimate.
            tail_mask = t_us >= skip_us
            if int(tail_mask.sum()) >= 8:
                n_tail = int(tail_mask.sum())
                tail_idx = np.flatnonzero(tail_mask)
                n_take = max(8, n_tail // 10)
                base_mask = np.zeros_like(tail_mask)
                base_mask[tail_idx[:n_take]] = True
                baseline_mv = float(np.median(mean_trace[base_mask]))
            else:
                baseline_mv = 0.0
        mean_trace = mean_trace - baseline_mv
        logger.debug(
            "calibrate_hydrophone_depth: subtracted baseline=%.3f mV "
            "(from %d samples in [%.2f, %.2f] us)",
            baseline_mv, int(base_mask.sum()),
            skip_us, skip_us + baseline_window_us,
        )

        # The baseline window is assumed quiet, so the arrival can't be
        # inside it; search only after it.
        search_start_us = (float(t_us[base_mask][-1]) if base_mask.any()
                           else skip_us)
        peak_mv = float(np.max(np.abs(mean_trace[t_us >= search_start_us]),
                               initial=0.0))
        min_mv_per_v = self.MIN_PLANE_WAVE_PEAK_MV_PER_V_BY_FREQ_KHZ.get(
            float(self.frequency))
        if z_focus_mm is None and min_mv_per_v is not None:
            min_peak_mv = min_mv_per_v * float(voltage_V)
            if peak_mv < min_peak_mv:
                raise DepthNotFound(
                    "The plane wave signal is too low and the arrival time "
                    "could not be estimated (peak "
                    f"{peak_mv:.2f} mV, need at least {min_peak_mv:.2f} mV "
                    f"at {float(voltage_V):g} V, {float(self.frequency):g} kHz). "
                    "Check for bubbles on the hydrophone tip and the "
                    "transducer face, and try again.",
                    peak_mv=peak_mv, min_peak_mv=min_peak_mv,
                )

        # Search window: the whole post-baseline capture, or only the
        # times a hydrophone near ``expected_mm`` can be reached
        # (arrival = distance / SoS + max_delay).
        mm_per_us = SPEED_OF_SOUND * 1e-3
        # An arrival within one carrier period of the window start is
        # rejected below (an edge pick), and the picker needs the first
        # crest (a quarter period after the onset) inside the window: pad
        # the window by one period on both sides so neither margin eats
        # into expected_mm +/- half (at 155 kHz a period is ~9.6 mm).
        edge_us = 1000.0 / float(self.frequency)
        win_lo, win_hi = search_start_us, float(t_us[-1])
        if expected_mm is not None:
            half = float(search_half_width_mm)
            win_lo = max(win_lo, (float(expected_mm) - half) / mm_per_us
                         + max_delay_us - edge_us)
            win_hi = min(win_hi, (float(expected_mm) + half) / mm_per_us
                         + max_delay_us + edge_us)
        in_win = (t_us >= win_lo) & (t_us <= win_hi)
        # Noise: robust (MAD) RMS of the two pre-arrival quiet regions,
        # the baseline window and the stretch before the search window.
        # Take the lower, so a transient in one of them (e.g. leftover
        # transmit pickup) doesn't inflate the noise and hide a real
        # arrival.
        def _mad_rms(mask):
            # Too few samples and the MAD estimate is noisy - and the
            # lower of two noisy estimates is biased low.
            x = mean_trace[mask]
            if x.size < 32:
                return None
            return float(1.4826 * np.median(np.abs(x - np.median(x))))
        estimates = [e for e in (_mad_rms(base_mask),
                                 _mad_rms((t_us >= search_start_us) & (t_us < win_lo)))
                     if e is not None]
        noise_rms_mv = min(estimates) if estimates else 0.0
        win_peak_mv = float(np.max(np.abs(mean_trace[in_win]), initial=0.0))
        snr = None
        if min_snr is not None or expected_mm is not None:
            snr = (win_peak_mv / noise_rms_mv if noise_rms_mv > 0
                   else float("inf"))
        if min_snr is not None and snr < float(min_snr):
            raise DepthNotFound(
                f"No hydrophone signal above the noise near {float(expected_mm or 0):g} mm "
                f"(signal-to-noise {snr:.1f}, need {float(min_snr):g}; peak "
                f"{win_peak_mv:.2f} mV, noise {noise_rms_mv:.3f} mV rms).",
                snr=snr, peak_mv=win_peak_mv, noise_rms_mv=noise_rms_mv,
            )
        # Matched filter (plane wave, stored template for this frequency
        # and burst length, depth range known).
        template = None
        if method != "onset" and z_focus_mm is None:
            template = load_template(float(self.frequency))
            if template is not None and abs(template.duration_usec - float(duration_usec)) > 1e-6:
                logger.info(
                    "calibrate_hydrophone_depth: %g kHz template is for %g us "
                    "bursts, not %g us; using the onset picker.",
                    float(self.frequency), template.duration_usec, float(duration_usec))
                template = None
            if template is not None and expected_mm is None:
                template = None
        if method == "matched" and template is None:
            raise ValueError(
                "Matched-filter depth needs a plane wave, expected_mm and a "
                f"{float(self.frequency):g} kHz template for {float(duration_usec):g} us bursts.")
        match = None
        if template is not None:
            tx_delay = template.system_transmit_delay_us
            if tx_delay is not None and abs(float(tx_delay) - float(self.system_transmit_delay_us)) > 0.05:
                logger.warning(
                    "Plane-wave template was learned with a %.2f us transmit "
                    "delay, now %.2f us: the matched-filter depth shifts by "
                    "about the difference x SoS.",
                    float(tx_delay), float(self.system_transmit_delay_us))
            half = float(search_half_width_mm)
            match = match_plane_wave_depth(
                t_us, mean_trace,
                np.asarray(self.arr.get_positions(units="mm"), dtype=float),
                template,
                z_lo_mm=float(expected_mm) - half,
                z_hi_mm=float(expected_mm) + half,
                sos_m_per_s=float(SPEED_OF_SOUND),
            )
            if match is None:
                raise DepthNotFound(
                    "The capture does not cover the matched-filter window.",
                    snr=snr, peak_mv=win_peak_mv, noise_rms_mv=noise_rms_mv,
                )

        keep = t_us <= win_hi
        # The picker's first-crest threshold is a fraction of the
        # window's positive peak; with detection on, keep it above the
        # noise too (DEPTH_CAL_PICK_NOISE_K x noise RMS), so a noise
        # crest before the arrival isn't taken for its onset.
        prominence = 0.05
        walk_back_k = 4.0          # find_first_arrival_us default
        if min_snr is not None:
            # ...and walk back only over earlier lobes that clear the same
            # margin, so the onset can't be extended into noise.
            walk_back_k = max(walk_back_k, DEPTH_CAL_PICK_NOISE_K)
        if min_snr is not None and noise_rms_mv > 0:
            pos_peak = float(np.max(mean_trace[in_win], initial=0.0))
            if pos_peak > 0:
                prominence = min(0.9, max(prominence,
                                          DEPTH_CAL_PICK_NOISE_K * noise_rms_mv / pos_peak))
        arr = find_first_arrival_us(
            t_us[keep], mean_trace[keep],
            frequency_kHz=float(self.frequency),
            skip_us=win_lo,
            min_prominence_frac=prominence,
            noise_k=walk_back_k,
        )
        if arr is None and match is None:
            raise DepthNotFound(
                "Could not locate a first-arrival RF peak in "
                f"[{win_lo:.1f}, {win_hi:.1f}] us. "
                "Increase --voltage or check that the hydrophone is "
                "wetted and in front of the array.",
                snr=snr, peak_mv=win_peak_mv, noise_rms_mv=noise_rms_mv,
            )
        # An "onset" within one carrier period of the window start is
        # the window edge cutting into noise (or into a signal that was
        # already ringing), not an arrival.
        if (arr is not None and min_snr is not None
                and arr.arrival_us - win_lo < edge_us):
            if match is not None:
                arr = None
            else:
                raise DepthNotFound(
                    f"The only arrival found is at the start of the search window "
                    f"({arr.arrival_us:.1f} us); no clear onset.",
                    snr=snr, peak_mv=win_peak_mv, noise_rms_mv=noise_rms_mv,
                )

        onset_distance_mm = (
            None if arr is None else
            (arr.arrival_us - max_delay_us) * 1e-6 * SPEED_OF_SOUND * 1e3
        )
        if match is not None:
            distance_mm = match.distance_mm
            arrival_us = distance_mm / mm_per_us + max_delay_us
        else:
            distance_mm = onset_distance_mm
            arrival_us = arr.arrival_us
        logger.info(
            "calibrate_hydrophone_depth: %s distance=%.3f mm "
            "(onset pick %s, matched filter %s), max_delay=%.3f us, "
            "peak=%.2f mV, SNR=%s (SoS=%d m/s, %d pulses, focus=%s)",
            "matched-filter" if match is not None else "onset",
            distance_mm,
            "none" if arr is None else
            f"{arr.arrival_us:.3f} us / {onset_distance_mm:.3f} mm "
            f"(first peak {arr.first_peak_us:.3f} us)",
            "n/a" if match is None else
            f"{match.distance_mm:.3f} mm, r={match.correlation:.3f}",
            max_delay_us, peak_mv,
            "n/a" if snr is None else f"{snr:.1f}", SPEED_OF_SOUND, n_pulses,
            "plane wave" if z_focus_mm is None
            else f"z={float(z_focus_mm):.1f} mm",
        )
        result = {
            "distance_mm": float(distance_mm),
            "method": "matched" if match is not None else "onset",
            "arrival_us": float(arrival_us),
            "onset_arrival_us": None if arr is None else float(arr.arrival_us),
            "onset_distance_mm": (None if onset_distance_mm is None
                                  else float(onset_distance_mm)),
            "first_peak_us": None if arr is None else float(arr.first_peak_us),
            "first_peak_value": None if arr is None else float(arr.first_peak_value),
            "onset_to_peak_us": None if arr is None else float(arr.onset_to_peak_us),
            "peak_mv": peak_mv,
            "threshold": None if arr is None else float(arr.threshold),
            "noise_gate": None if arr is None else float(arr.noise_gate),
            "match_correlation": None if match is None else float(match.correlation),
            "match_min_correlation": (None if template is None
                                      else float(template.min_correlation)),
            "match_t_us": None if match is None else match.t_us,
            "match_template": None if match is None else match.template,
            "match_window_us": None if match is None else tuple(match.window_us),
            "max_delay_us": float(max_delay_us),
            "z_focus_mm": None if z_focus_mm is None else float(z_focus_mm),
            "sos_m_per_s": float(SPEED_OF_SOUND),
            "system_transmit_delay_us": self.system_transmit_delay_us,
            "mean_trace": mean_trace,
            "pulse_traces": (
                aligned - np.median(aligned[:, base_mask], axis=1,
                                    keepdims=True)
                if base_mask.any() else aligned
            ),
            "t_us": t_us,
            "n_pulses_used": int(traces_mv.shape[0]),
            "baseline_mv": baseline_mv,
            "baseline_window_us": float(baseline_window_us),
            "skip_us": float(skip_us),
            "snr": snr,
            "noise_rms_mv": noise_rms_mv,
            "search_window_us": (float(win_lo), float(win_hi)),
        }
        if match is not None and match.correlation < template.min_correlation:
            raise PlaneWaveShapeMismatch(
                f"The plane-wave pulse shape is distorted (match {match.correlation:.2f}, "
                f"healthy tank >= {template.min_correlation:.2f}), so the hydrophone "
                "depth can't be trusted. This is the tank state that pulls the "
                "focus shallow and the pressure low: check the hydrophone tip and "
                "the transducer face for bubbles or debris, and the hydrophone "
                "mounting, then try again.",
                result=result, correlation=float(match.correlation),
                distance_mm=float(distance_mm),
            )
        if store:
            self.hydrophone_position[2] = distance_mm
        if save:
            self.save_calibration()
        return result

    def find_peak(self, *,
                  x0=None, y0=None, z=None,
                  method="grid",
                  # --- grid_walk_search parameters ---
                  grid_step=0.2,
                  max_evaluations=50,
                  fit_window=1,
                  # --- gradient_search parameters ---
                  initial_step=0.25,
                  tol=0.02,
                  max_iter=40,
                  hysteresis=0.005,
                  probe_scale=0.5,
                  min_line_step_scale=0.05,
                  min_step=0.2,
                  max_polish_iter=6,
                  rotate_basis=True,
                  # --- shared ---
                  time_start_s=-14e-6,
                  time_stop_s=106e-6,
                  sampling_interval_ns=100,
                  n_averages=1,
                  align=True,
                  metric="rms",
                  pnp_window_us=None,
                  plot=False,
                  store=True,
                  save=False,
                  keep_plot_open=True,
                  pause=False):
        """Locate the (x, y) hydrophone peak.

        Two algorithms are available via the ``method`` argument:

        * ``method="grid"`` (default) uses
          :func:`~openlifu_verification.search.grid_walk_search`.
          Fixed axis-aligned grid at spacing ``grid_step``, cached
          samples (never re-measure a node), cardinal-then-diagonal
          walk until the current-best node is bracketed on all 8
          sides, then a least-squares 2-D paraboloid fit over the
          ``fit_window`` neighborhood returns the vertex as the
          centered peak. Best for typical use: minimal wasted
          probes, robust to per-shot noise, no basis rotation.

        * ``method="gradient"`` uses the older
          :func:`~openlifu_verification.search.gradient_search`
          (direct search + 3-point subsample refinement, with
          basis rotation and step shrinking down to ``min_step``).
          Kept for backward compatibility.

        Starts at the current ``hydrophone_position`` unless
        ``x0``/``y0``/``z`` are passed. When ``store=True`` (default),
        the found ``(x, y, z)`` is written to
        ``self.hydrophone_position`` in place, so any subsequent
        relative scan will be centered on the empirical peak.

        Args:
            x0, y0, z: Starting focus (mm). Default to the current
                ``hydrophone_position``.
            method: ``"grid"`` (default) or ``"gradient"``. Selects
                the underlying search algorithm.

            grid_step: [``grid``] Grid spacing (mm). This is the
                spatial scale over which we require the pressure
                field to roll off measurably -- pick it a couple
                times bigger than the per-shot RMS noise "wobble"
                divided by the local slope. Default 0.2 mm
                (200 um).
            max_evaluations: [``grid``] Cap on total new
                measurements. Default 50.
            fit_window: [``grid``] Radius (grid nodes) around the
                converged best used for the paraboloid fit.
                ``1`` \u2192 3\u00d73, ``2`` \u2192 5\u00d75. Default 1.

            initial_step: [``gradient``] Initial trial step (mm).
            tol: [``gradient``] Convergence tolerance (mm).
            max_iter: Maximum iterations (both methods).
            hysteresis: [``gradient``] Retained for signature
                compat; currently unused.
            probe_scale: [``gradient``] Probe distance as a
                fraction of current step.
            min_line_step_scale: [``gradient``] Retained; unused.
            min_step: [``gradient``] Minimum probe spacing
                (mm) below which the grid stops shrinking.
                Default 0.2 mm.
            max_polish_iter: [``gradient``] Cap on
                symmetry-polish iterations at ``min_step``.
                Default 6.
            rotate_basis: [``gradient``] Rotate probe basis
                along accepted shifts. Default ``True``.

            time_start_s, time_stop_s, sampling_interval_ns:
                Capture window used at every point.
            n_averages: Number of pulses to fire and coherently
                average per probe. Default 1.
            align: Cross-correlate repeats before averaging.
                Default ``True``.
            metric: Quantity the search maximises. ``"rms"`` (default)
                is the RMS over the whole capture; ``"pnp"`` is the mean
                of the negative peaks in the interference-free window
                (see :mod:`openlifu_verification.pnp`); ``"prms"`` is
                the RMS over that same window.
            pnp_window_us: ``(start, stop)`` window for ``metric="pnp"``
                or ``"prms"``.
                ``None`` derives it from the configured pulse and the
                array geometry at the start point.
            plot: Live matplotlib figure. Default ``False``.
            store: Update ``self.hydrophone_position`` with the
                located ``(x, y, z)``. Default ``True``.
            save: Also call :meth:`save_calibration`. Default
                ``False``.
            keep_plot_open: Leave the figure open after
                convergence. Default ``True``.
            pause: Block on ``input()`` at every iteration
                boundary. Default ``False``.

        Returns:
            ``(x, y)`` -- the located (centered) peak in mm.
        """
        from . import search

        if method not in ("grid", "gradient"):
            raise ValueError(
                f"find_peak method must be 'grid' or 'gradient', "
                f"got {method!r}"
            )
        if metric not in ("rms", "pnp", "prms"):
            raise ValueError(
                f"find_peak metric must be 'rms', 'pnp' or 'prms', got {metric!r}")

        if z is None:
            z = float(self.hydrophone_position[2])
        if x0 is None:
            x0 = float(self.hydrophone_position[0])
        if y0 is None:
            y0 = float(self.hydrophone_position[1])

        cfg = self.lifu_config or {}
        freq_kHz = float(cfg.get("frequency_kHz", self.frequency))
        # End of transmit (last element stops driving): RF pickup before this.
        tx_end_us = None
        if "duration_usec" in cfg and self.arr is not None:
            first_us, last_us, max_delay_us = self.focus_timing_us(x0, y0, z)
            duration_us = emitted_duration_us(cfg["duration_usec"], freq_kHz)
            tx_end_us = duration_us + max_delay_us
        if metric != "rms" and pnp_window_us is None:
            if tx_end_us is None:
                raise RuntimeError(f"metric={metric!r} needs a configured pulse; call apply_pulse first.")
            pnp_window_us = clean_pnp_window_us(
                duration_us=duration_us,
                arrival_us=first_us, last_arrival_us=last_us, max_delay_us=max_delay_us,
            )
        metric_name = {"rms": "RMS", "pnp": "median PNP", "prms": "windowed RMS"}[metric]
        if metric != "rms":
            logger.info("find_peak: metric = %s in %.1f-%.1f us", metric_name, *pnp_window_us)

        handles = None
        on_progress = None
        if plot:
            handles = search.make_live_figure()
            handles["ax_scatter"].set_title(
                f"find_peak @ z={z:.2f} mm  (color = {metric_name})"
            )
            ax_trace = handles["ax_trace"]
            if tx_end_us is not None:
                ax_trace.axvspan(0.0, tx_end_us, color="tab:red", alpha=0.15,
                                 lw=0, label="transmit (RF pickup)")
            if metric != "rms":
                ax_trace.axvspan(*pnp_window_us, color="tab:green", alpha=0.2,
                                 lw=0, label=f"{metric_name} window")
            if ax_trace.patches:
                ax_trace.legend(loc="upper right", fontsize=7)

            def on_progress(**kw):
                search.update_live_figure(handles, **kw)
                if pause and kw.get("iter_end") and not kw.get("done"):
                    try:
                        input(
                            f"[iter {kw.get('iteration')} done] "
                            "press Enter for next iteration "
                            "(Ctrl-C to abort)... "
                        )
                    except EOFError:
                        pass
        elif pause:
            def on_progress(**kw):
                if kw.get("iter_end") and not kw.get("done"):
                    try:
                        input(
                            f"[iter {kw.get('iteration')} done] "
                            "press Enter for next iteration "
                            "(Ctrl-C to abort)... "
                        )
                    except EOFError:
                        pass

        def measure_fn(x, y):
            meas = self.measure_pressure(
                x, y, z,
                time_start_s=time_start_s,
                time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
                n_averages=n_averages,
                align=align,
            )
            if meas is not None and metric == "pnp":
                # The search algorithms maximise meas["rms"].
                m = windowed_pnp(meas["t"], meas["trace"], pnp_window_us,
                                 frequency_kHz=freq_kHz)["median"]
                meas["rms"] = m if np.isfinite(m) else 0.0
            elif meas is not None and metric == "prms":
                t = np.asarray(meas["t"])
                in_win = (t >= pnp_window_us[0]) & (t <= pnp_window_us[1])
                if not in_win.any():
                    raise ValueError(
                        f"Window {pnp_window_us} us is outside the capture "
                        f"({t[0]:.1f}-{t[-1]:.1f} us)")
                meas["rms"] = float(np.sqrt(np.mean(meas["trace"][in_win] ** 2)))
            return meas

        if method == "grid":
            logger.info(
                "find_peak (grid): starting at (%.3f, %.3f, %.3f) mm  "
                "grid_step=%.3f mm  max_evaluations=%d  "
                "fit_window=%d  n_averages=%d",
                x0, y0, z, grid_step, max_evaluations,
                fit_window, n_averages,
            )
            run_search = functools.partial(
                search.grid_walk_search,
                measure_fn,
                x0=x0, y0=y0,
                step=grid_step,
                max_evaluations=max_evaluations,
                max_iter=max_iter,
                fit_window=fit_window,
                on_progress=on_progress,
            )
        else:  # method == "gradient"
            logger.info(
                "find_peak (gradient): starting at (%.3f, %.3f, %.3f) mm  "
                "initial_step=%.3f mm  tol=%.3f mm  n_averages=%d",
                x0, y0, z, initial_step, tol, n_averages,
            )
            run_search = functools.partial(
                search.gradient_search,
                measure_fn,
                x0=x0, y0=y0,
                initial_step=initial_step,
                tol=tol,
                max_iter=max_iter,
                hysteresis=hysteresis,
                probe_scale=probe_scale,
                min_line_step_scale=min_line_step_scale,
                min_step=min_step,
                max_polish_iter=max_polish_iter,
                rotate_basis=rotate_basis,
                on_progress=on_progress,
            )
        # With n_averages > 1, each probe fires one train of
        # n_averages pulses captured in rapid block (see
        # measure_pressure), like scan_frequency.
        base_config = self.lifu_config
        pulse_train = n_averages > 1 and base_config is not None
        if pulse_train:
            self.configure_lifu(**{
                **base_config,
                "pulse_count": int(n_averages),
                "pulse_train_interval_msec": 0,
                "pulse_train_count": 1,
                "trigger_mode": "single",
            })
        try:
            result = run_search()
        finally:
            if pulse_train:
                self.configure_lifu(**base_config)
                if self.focus_args is not None:
                    fx, fy, fz, apo = self.focus_args
                    self.set_focus(fx, fy, fz, apodizations=apo)
        # Use the *symmetry-center* the search settled on, not the
        # highest single RMS sample. On a noisy top the max sample
        # is a lucky noise spike; the center is what we actually
        # asked the algorithm to find.
        x, y = result["center_x"], result["center_y"]
        logger.info(
            "find_peak: %s at center (%.4f, %.4f, %.4f) mm  "
            "%s=%.4g %s  (global max sample=%.4g %s at "
            "(%.4f, %.4f))  (%d iterations, %d evaluations)",
            "converged" if result["converged"] else "hit max_iter",
            x, y, z, metric_name, result["center_rms"], result["units"],
            result["best_rms"], result["units"],
            result["best_x"], result["best_y"],
            result["iterations"], result["evaluations"],
        )
        confirm_rms = result.get("confirm_rms")
        if confirm_rms is not None:
            log = logger.info if confirm_rms >= result["best_rms"] else logger.warning
            log("find_peak: measured %s at the fitted peak = %.4g %s (fit %.4g, "
                "best grid sample %.4g)", metric_name, confirm_rms,
                result["units"], result["center_rms"], result["best_rms"])

        if store:
            self.hydrophone_position = np.array([x, y, z], dtype=float)
        if save:
            if result["converged"]:
                self.save_calibration()
            else:
                logger.warning(
                    "find_peak did not converge (step > tol); "
                    "skipping save_calibration.",
                )

        if plot and keep_plot_open:
            import matplotlib.pyplot as plt
            plt.ioff()
            plt.show()

        return x, y

    def find_xy_peak(self, *,
                     z=None,
                     x0=None,
                     y0=None,
                     step_size=0.5,
                     iterations=10,
                     learning_rate=0.1,
                     time_start_s=-30e-6,
                     time_stop_s=90e-6,
                     sampling_interval_ns=100,
                     store=True,
                     save=False):
        """Locate the true (x, y) peak of the hydrophone via gradient ascent.

        Uses finite-difference gradients of the peak-to-peak
        hydrophone voltage at each iteration. Starts from
        ``(x0, y0, z)`` — defaulting to the current
        ``self.hydrophone_position`` — so calling this after a rough
        first-time setup refines the stored position.

        Args:
            z: Depth (mm) to search at. ``None`` uses
                ``hydrophone_position[2]``.
            x0, y0: Starting (x, y) in mm. ``None`` uses the current
                ``hydrophone_position``.
            step_size: Finite-difference step (mm) used to estimate
                the gradient.
            iterations: Number of ascent steps.
            learning_rate: Ascent step size (mm per unit gradient).
            time_start_s, time_stop_s, sampling_interval_ns: Capture
                window used for each measurement.
            store: If ``True`` (default), update
                ``self.hydrophone_position`` with the found (x, y, z).
            save: If ``True``, also write the updated position to
                ``self.calibration_path`` (call
                :meth:`save_calibration`).

        Returns:
            ``(x, y, z, vpp)`` — the located peak and its Vpp (mV).
        """
        if z is None:
            z = float(self.hydrophone_position[2])
        if x0 is None:
            x0 = float(self.hydrophone_position[0])
        if y0 is None:
            y0 = float(self.hydrophone_position[1])
        x, y = float(x0), float(y0)

        v_current = self.get_peak_voltage(
            x, y, z,
            time_start_s=time_start_s, time_stop_s=time_stop_s,
            sampling_interval_ns=sampling_interval_ns,
        )
        logger.info(
            "find_xy_peak start: x=%.3f y=%.3f z=%.3f Vpp=%.3f mV",
            x, y, z, v_current,
        )
        for i in range(iterations):
            v_x = self.get_peak_voltage(
                x + step_size, y, z,
                time_start_s=time_start_s, time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
            )
            v_y = self.get_peak_voltage(
                x, y + step_size, z,
                time_start_s=time_start_s, time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
            )
            grad_x = (v_x - v_current) / step_size
            grad_y = (v_y - v_current) / step_size
            x += learning_rate * grad_x
            y += learning_rate * grad_y
            v_current = self.get_peak_voltage(
                x, y, z,
                time_start_s=time_start_s, time_stop_s=time_stop_s,
                sampling_interval_ns=sampling_interval_ns,
            )
            logger.info(
                "find_xy_peak iter %d/%d: x=%.3f y=%.3f Vpp=%.3f mV "
                "(grad=(%.3f, %.3f))",
                i + 1, iterations, x, y, v_current, grad_x, grad_y,
            )

        if store:
            self.hydrophone_position = np.array([x, y, z], dtype=float)
        if save:
            self.save_calibration()
        return x, y, z, v_current

    def find_peak_by_gradient_ascent(self, x_start, y_start, z,
                                     step_size=0.5, iterations=10,
                                     learning_rate=0.1):
        """Legacy wrapper for :meth:`find_xy_peak`.

        Kept for backward compatibility with older scripts. Does not
        update ``self.hydrophone_position`` (pass ``store=True`` to
        :meth:`find_xy_peak` for the new behavior).
        """
        x, y, _z, _v = self.find_xy_peak(
            z=z, x0=x_start, y0=y_start,
            step_size=step_size, iterations=iterations,
            learning_rate=learning_rate,
            store=False, save=False,
        )
        return x, y

    # ------------------------------------------------------------------
    # Pressure conversion helper (used by scans)
    # ------------------------------------------------------------------
    def _convert_to_pressure(self, traces, frequency_hz):
        """Convert an (N, samples) trace array from mV to Pa.

        Args:
            traces: 2-D array of hydrophone voltage in mV. First axis
                is the sweep index, second is time.
            frequency_hz: Frequency (Hz) at which to look up the V/Pa
                sensitivity. Scalar (single-frequency scan) or 1-D
                array of length ``traces.shape[0]`` (per-point
                frequency, e.g. scan_frequency).

        Returns:
            ``(traces_out, units)`` where ``units`` is ``"Pa"`` when
            the hydrophone is attached and ``self.use_calibration``
            is ``True``. Otherwise ``units`` is ``"mV"`` and
            ``traces`` is returned unchanged.
        """
        if self.hydrophone is None or not self.use_calibration:
            return traces, "mV"
        freq_hz_arr = np.asarray(frequency_hz, dtype=float)
        pa_per_v = np.asarray(
            self.hydrophone.get_frequency_response(freq_hz_arr), dtype=float,
        )
        voltage_v = np.asarray(traces, dtype=float) * 1e-3
        if pa_per_v.ndim == 0:
            return voltage_v * float(pa_per_v), "Pa"
        # Broadcast per-row sensitivities against (N, samples) traces.
        pa_per_v = pa_per_v.reshape((-1,) + (1,) * (voltage_v.ndim - 1))
        return voltage_v * pa_per_v, "Pa"


def _fmt_point(point) -> str:
    """Short string representation of a sweep point for log messages."""
    if isinstance(point, (list, tuple)):
        parts = []
        for v in point:
            try:
                parts.append(f"{float(v):+.2f}")
            except (TypeError, ValueError):
                parts.append(repr(v))
        return "(" + ", ".join(parts) + ")"
    try:
        return f"{float(point):.4g}"
    except (TypeError, ValueError):
        return repr(point)


def _collect_timings(timings):
    """Convert the list-of-dicts from run_rapid_sweep to a dict-of-arrays."""
    if not timings:
        return {}
    keys = ("apply_s", "trigger_s", "arm_s", "xfer_s", "iter_total_s")
    return {k: np.array([t.get(k, np.nan) for t in timings], dtype=float)
            for k in keys}
