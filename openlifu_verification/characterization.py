"""End-to-end TXM characterization workflow.

Wraps a :class:`VerificationTank` (real or :class:`DryRunTank`) with
a fixed sequence of measurement phases matching the sections of
``TXM_Testreport_Template.xlsx``:

    A. Test information       (:meth:`Characterization.collect_test_info`)
    B. Transmit Module        (:meth:`Characterization.collect_txm_info`)
    C. Console                (:meth:`Characterization.collect_console_info`)
    -- Plane-wave depth cal --
                              (:meth:`Characterization.calibrate_depth_plane_wave`)
    -- Peak search --         (:meth:`Characterization.find_peak_xy`)
    D. 1-D + 2-D peak scans   (:meth:`Characterization.run_beam_scans`)
    D.10-D.14 Waveform at peak (:meth:`Characterization.measure_waveform_at_peak`)
    E. Frequency sweep        (:meth:`Characterization.sweep_frequency`)
    F. Voltage sweep          (:meth:`Characterization.sweep_voltage`)
    -- Acceptance grading --  (:meth:`Characterization.grade`)

The report layout intentionally drops the ``D.1 Axial Scan`` row from
the SONIQ protocol (this rig has no motorized axial stage) and uses
the 2-D XY scan in its place.
"""
from __future__ import annotations

import datetime
import json
import logging
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from scipy.signal import hilbert

from .acceptance import AcceptanceCriteria
from .axial_profile import analyze_axial_profile
from .device_info import DeviceInfo
from .operator_prefs import OperatorPrefs
from .pnp import clean_pnp_window_us, emitted_duration_us, scan_window_pnp, windowed_pnp
from .scan_config import PICOSCOPE_RANGES_MV, ScanConfig, choose_range_mv
from .scan_results import ScanResult
from .verificationtank import (
    DEPTH_CAL_MIN_SNR, DepthNotFound, PlaneWaveShapeMismatch, ScanAborted,
    VerificationTank,
)

logger = logging.getLogger(__name__)


class RunAborted(Exception):
    """Raised by :meth:`Characterization.run` when the caller's abort
    event is set. Checked between phases and, through the tank's
    ``abort_event``, before every pulse inside a phase."""


class OperatorStoppedRun(RunAborted):
    """Raised by :meth:`Characterization.run` when the operator chose
    to stop the run when asked (after the hydrophone depth calibration
    or the peak search failed). The operator already knows why, so
    callers need not report it again."""


@dataclass(frozen=True)
class SetupFailure:
    """A setup step every later measurement depends on failed or was
    out of tolerance. Passed to the ``on_setup_failure`` handler of
    :meth:`Characterization.run`, which decides whether to continue at
    the nominal position (the step is graded FAIL) or stop."""
    step: str             # "depth" (plane-wave calibration) or "peak"
    title: str            # e.g. "Hydrophone depth calibration failed"
    problem: str          # operator-facing, one sentence, no final period
    fallback: str         # e.g. "the nominal depth of 50.0 mm"
    continue_label: str   # button text, e.g. "Continue at 50 mm"
    graded: str           # what is graded FAIL, e.g. "hydrophone depth"


#: ``on_setup_failure(failure) -> continue?``
SetupFailureHandler = Callable[[SetupFailure], bool]


class RunHalted(Exception):
    """Raised by :meth:`Characterization.run` when the hydrophone depth
    calibration or the peak search (with no ``on_setup_failure``
    handler) fails or lands out of tolerance.
    Every later measurement depends on those, so the run stops. The
    message is operator-facing."""


class FirmwareOutOfDate(RunHalted):
    """Raised by :meth:`Characterization.run`, before anything is
    measured, when the TXM or console firmware is older than the
    acceptance minimum (or can't be read). ``devices`` holds
    ``(label, reported, minimum)`` for each device that failed."""

    def __init__(self, devices: list[tuple[str, str, str]]):
        self.devices = list(devices)
        lines = [f"{label}: "
                 + (f"version {reported}" if reported
                    else "version could not be read")
                 + f" (required: {minimum} or newer)"
                 for label, reported, minimum in self.devices]
        super().__init__("Firmware update required.\n" + "\n".join(lines))


# ----------------------------------------------------------------------
# Report row IDs (match the XLSX template).
# ----------------------------------------------------------------------
ROW = {
    # A. Test Information
    "test_date":         "A.1",
    "tester_name":       "A.2",
    "test_app_version":  "A.3",
    "sdk_version":       "A.4",
    "hydrophone_sn":     "A.5",
    "hydrophone_model":  "A.6",
    "hydrophone_cal_date":"A.7",
    "hydrophone_cal_file":"A.8",
    "picoscope_variant": "A.9",
    "picoscope_sn":      "A.10",
    "picoscope_cal_date":"A.11",
    # B. Transmit Module
    "txm_sn":            "B.1",
    "txm_freq_kHz":      "B.2",
    "txm_hwid":          "B.3",
    "txm_fw_version":    "B.4",
    # C. Console
    "console_sn":        "C.1",
    "console_hwid":      "C.2",
    "console_fw_version":"C.3",
    # D. Peak Scans
    "voltage_rail":          "D.1",
    # Plane-wave depth calibration lives at the top of the D section
    # because it precedes the 2-D scan (its result seeds the focus
    # depth for every downstream focused measurement).
    "plane_wave_arrival_us": "D.2",
    "plane_wave_depth_mm":   "D.3",
    "scan_2d_image":         "D.4",
    # Hydrophone X / Y are derived from the 2-D scan, so they sit
    # immediately after D.4.
    "peak_x_mm":             "D.5",
    "peak_y_mm":             "D.6",
    "lateral_image":         "D.7",
    # 1-D lateral / elevation peak-offset rows sit right below their
    # respective figure rows (D.7, D.9). They grade the separation
    # between the 1-D scan peak and the 2-D-derived hydrophone
    # position against ``criteria.peak_offset.max_1d_axis_mm_for(freq)``.
    "lateral_peak_offset_mm":   "D.8",
    "elevation_image":       "D.9",
    "elevation_peak_offset_mm": "D.10",
    "axial_image":           "D.11",
    # Shape of the 1-D axial scan (``criteria.axial_profile``); the
    # value is the centre of its top plateau, offset from the hydrophone.
    "axial_peak_offset_mm":  "D.12",
    "waveform_image":        "D.13",
    # Focused-pulse block: the focused-pulse PNP (D.14), the raw
    # focused arrival time (D.15, informational only), and the
    # focused-arrival hydrophone depth (D.16, graded against
    # ``criteria.peak_depth.focused_tol_pct``).
    "pnp_at_peak_MPa":       "D.14",
    "focused_arrival_us":    "D.15",
    "focused_depth_mm":      "D.16",
    # Run-wide checks on the measurement itself: the plane-wave shape
    # re-checked during the run (D.17) and the HV rail read back
    # around every capture block (D.18).
    "tank_state":            "D.17",
    "hv_readback":           "D.18",
}

# Voltage-linearity R**2 lives at F.8 (the row on which the F section's
# PASS/FAIL is graded). Individual F.2 - F.7 PNP rows are informational
# only.
ROW["voltage_r2"] = "F.8"

# Freq-response deviation at nominal freq lives at the LAST row of
# the E section (the row on which the E section's PASS/FAIL is
# graded). E.1 is the voltage rail setting; E.2.. are the
# informational per-frequency PNP values; the trailing deviation row
# ID is set dynamically inside :meth:`Characterization.sweep_frequency`
# because its index depends on the number of sweep frequencies.
ROW["freq_deviation_pct"] = "E.2"  # placeholder, overwritten at runtime


# ----------------------------------------------------------------------
# Dataclasses
# ----------------------------------------------------------------------
@dataclass
class ReportRow:
    """One row in the Report sheet."""
    id: str
    label: str
    value: Any = None
    unit: str = ""
    status: str = "NA"           # "PASS" / "WARN" / "FAIL" / "NA"
    threshold: Any = None
    note: str = ""


@dataclass
class TestReport:
    """Everything gathered during a characterization run."""
    rows: dict[str, ReportRow] = field(default_factory=dict)
    scans: dict[str, ScanResult] = field(default_factory=dict)
    waveform_at_peak: dict = field(default_factory=dict)
    #: Raw results of the plane-wave (D.2/D.3) and focused (D.15/D.16)
    #: depth calibrations, kept for the report figures.
    depth_cal_plane_wave: dict = field(default_factory=dict)
    depth_cal_focused: dict = field(default_factory=dict)
    #: Plane-wave tank-state checks: one dict per checkpoint
    #: (``label``, ``correlation``, ``min_correlation``, ``passed``,
    #: ``distance_mm``, ``time``, and the ``result`` dict with traces).
    tank_state_checks: list = field(default_factory=list)
    #: HV rail readbacks: one dict per reading (``label``,
    #: ``setpoint_V``, ``measured_V``, ``time``).
    hv_readback: list = field(default_factory=list)
    #: D.12 axial-profile measures (see :func:`analyze_axial_profile`).
    axial_profile: dict = field(default_factory=dict)
    peak_xy_mm: tuple = (0.0, 0.0)
    freq_response: dict = field(default_factory=dict)
    voltage_response: dict = field(default_factory=dict)
    device_info: Optional[DeviceInfo] = None
    prefs: Optional[OperatorPrefs] = None
    criteria: Optional[AcceptanceCriteria] = None
    scan_config: Optional[ScanConfig] = None
    #: Why this run deviates from the standard configuration (empty
    #: for a standard run). Non-empty marks the report non-standard.
    nonstandard_reasons: list[str] = field(default_factory=list)
    frequency_kHz: float = 400.0
    voltage_V: float = 20.0
    started_at: str = ""
    finished_at: str = ""
    overall_pass: bool = False

    def set_row(self, id_: str, label: str, value: Any, *,
                unit: str = "", status: str = "NA",
                threshold: Any = None, note: str = "") -> ReportRow:
        row = ReportRow(id=id_, label=label, value=value, unit=unit,
                        status=status, threshold=threshold, note=note)
        self.rows[id_] = row
        return row

    def grade_row(self, id_: str, *, passed: bool,
                  threshold: Any = None, note: str = "") -> None:
        if id_ not in self.rows:
            return
        self.rows[id_].status = "PASS" if passed else "FAIL"
        if threshold is not None:
            self.rows[id_].threshold = threshold
        if note:
            self.rows[id_].note = note


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _find_arrival_us(t_us: np.ndarray, trace: np.ndarray,
                     *, envelope_frac: float = 0.15,
                     skip_us: float = 0.0) -> Optional[float]:
    """First-arrival time (us) via Hilbert-envelope threshold crossing.

    Returns ``None`` if no sample of the envelope exceeds ``envelope_frac``
    of the peak envelope (i.e. no clear signal).
    """
    t_us = np.asarray(t_us, dtype=float)
    if skip_us > 0:
        mask = t_us >= skip_us
        if not mask.any():
            return None
        t_us = t_us[mask]
        trace = np.asarray(trace)[mask]
    env = np.abs(hilbert(trace))
    peak = env.max()
    if peak <= 0:
        return None
    idx = int(np.argmax(env > peak * envelope_frac))
    if env[idx] <= peak * envelope_frac:
        return None
    return float(t_us[idx])


def _pnp_MPa(trace_Pa: np.ndarray) -> float:
    """Peak negative pressure in MPa (assumes trace is in Pa)."""
    return float(-np.min(trace_Pa)) / 1e6


def _1d_scan_pnp_peak(scan) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(coord, pnp_MPa, argmax)`` for a 1-D scan.

    Single source of truth for the 1-D peak used both by the grader
    and by the report figure, so the plotted maximum and the graded
    offset always agree.
    """
    coord = np.ravel(np.asarray(next(iter(scan.coords.values())), dtype=float))
    pnp = np.ravel(scan.reduce("pnp")) / 1e6
    if pnp.size != coord.size or pnp.size == 0:
        raise ValueError(
            f"1-D scan has {pnp.size} traces but {coord.size} coords")
    if not np.isfinite(pnp).any():
        raise ValueError("1-D scan has no finite PNP values")
    return coord, pnp, int(np.nanargmax(pnp))


def _linear_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return ``(slope, intercept, r2)`` for the best-fit line."""
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(intercept), float(r2)


# --- Firmware version comparison -------------------------------------
_FW_INT_RE = None  # lazy-compiled below


def _fw_version_tuple(v: str) -> Optional[tuple[int, ...]]:
    """Parse a version string to a tuple of ints for ordering.

    Accepts ``"1.2.3"``, ``"v1.2.3"``, ``"1.2.3-beta"``,
    ``"1.2"``; strips a leading ``"v"`` / ``"V"`` and takes only
    the first three (or fewer) integer dotted components. Returns
    ``None`` if no integer component is found (empty / stub strings
    like ``""`` or ``"unknown"``)."""
    global _FW_INT_RE
    if _FW_INT_RE is None:
        import re as _re
        _FW_INT_RE = _re.compile(r"\d+")
    if not v:
        return None
    v = v.strip()
    if v[:1] in ("v", "V"):
        v = v[1:]
    parts = _FW_INT_RE.findall(v)
    if not parts:
        return None
    return tuple(int(p) for p in parts[:3])


def _fw_version_ge(reported: str, minimum: str) -> bool:
    """Return True iff ``reported >= minimum`` under tuple ordering.

    A missing or unparseable ``reported`` fails (we can't confirm
    the device meets the minimum). A missing / unparseable
    ``minimum`` short-circuits to True (the caller should have
    guarded this)."""
    m = _fw_version_tuple(minimum)
    if m is None:
        return True
    r = _fw_version_tuple(reported)
    if r is None:
        return False
    return r >= m


# --- Calibration date parsing ----------------------------------------
def _parse_cal_date(raw: str) -> Optional["datetime.date"]:
    """Best-effort parse of a calibration date string.

    Handles the common shapes we see in device metadata: ISO
    ``"YYYY-MM-DD"``, ``"DD-Mon-YYYY"`` (Onda hydrophone files),
    ``"DD/MM/YYYY"``, ``"YYYYMMDD"`` and ``"DDMonYY"`` (PicoScope
    driver strings, e.g. ``"28Feb24"``).
    Returns ``None`` for empty or unrecognized inputs so the caller
    can skip the check without raising."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    fmts = (
        "%Y-%m-%d",
        "%d-%b-%Y", "%d-%B-%Y",
        "%b-%d-%Y", "%B-%d-%Y",
        "%d/%m/%Y", "%m/%d/%Y",
        "%Y%m%d",
        "%d%b%y",
    )
    for fmt in fmts:
        try:
            return datetime.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


# ----------------------------------------------------------------------
# Characterization workflow
# ----------------------------------------------------------------------
class Characterization:
    """Orchestrator for the full TXM characterization sequence.

    The individual ``*`` phase methods can be called in any order after
    ``__init__`` (they only write into ``self.report``); :meth:`run`
    invokes them in the canonical order and returns the completed
    :class:`TestReport`.

    Args:
        ver: A live :class:`VerificationTank` (or :class:`DryRunTank`).
        prefs: :class:`OperatorPrefs` -- supplies tester name, serial
            numbers, hydrophone S/N.
        criteria: :class:`AcceptanceCriteria`. If ``None``, defaults
            are used and every graded row will still get a threshold
            attached.
        output_dir: Where artifacts (figures, npz, JSON, xlsx) will
            eventually be written by Stage 3. Only stored here; not
            created in Stage 2.
        frequency_kHz: Nominal center frequency of the device under
            test (155 or 400). Must match ``ver.frequency``.
        voltage_V: HV rail voltage for the peak scans + freq sweep.
            Defaults to ``VerificationTank.default_voltage_for(frequency_kHz)``.
        plot: Passed through to :meth:`VerificationTank.find_peak`.
        expected_console_hwid: Hardware ID recorded for the console
            S/N in ``prefs``; :meth:`run` halts if the connected
            console reports a different one. ``None`` skips the check.

    Attributes:
        report: The :class:`TestReport` being populated.
    """

    def __init__(self, ver, *,
                 prefs: OperatorPrefs,
                 criteria: Optional[AcceptanceCriteria] = None,
                 scan_config: Optional[ScanConfig] = None,
                 output_dir: Optional[Path] = None,
                 frequency_kHz: float = 400.0,
                 voltage_V: Optional[float] = None,
                 plot: bool = False,
                 expected_console_hwid: Optional[str] = None):
        self.ver = ver
        self.prefs = prefs
        self.criteria = criteria or AcceptanceCriteria()
        self.scan_config = scan_config or ScanConfig()
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.frequency_kHz = float(frequency_kHz)
        if voltage_V is None:
            voltage_V = VerificationTank.default_voltage_for(self.frequency_kHz)
        self.voltage_V = float(voltage_V)
        self.plot = bool(plot)
        self.expected_console_hwid = expected_console_hwid
        self._abort_event: Optional[threading.Event] = None

        self.report = TestReport(
            prefs=prefs,
            criteria=self.criteria,
            scan_config=self.scan_config,
            frequency_kHz=self.frequency_kHz,
            voltage_V=self.voltage_V,
            started_at=datetime.datetime.now().isoformat(timespec="seconds"),
        )

    # ------------------------------------------------------------------
    # Phases
    # ------------------------------------------------------------------
    def collect_test_info(self) -> DeviceInfo:
        """Populate sections A + B + C from prefs + SDK auto-extract."""
        info = DeviceInfo.collect(self.ver)
        self.report.device_info = info

        p = self.prefs
        r = self.report
        r.set_row(ROW["test_date"],        "Test Date",           info.test_date)
        r.set_row(ROW["tester_name"],      "Tester Name",         p.tester_name)
        r.set_row(ROW["test_app_version"], "Test App Version",    p.test_app_version)
        r.set_row(ROW["sdk_version"],      "SDK Version",         info.sdk_version)
        r.set_row(ROW["hydrophone_sn"],    "Hydrophone S/N",      p.hydrophone_sn)
        r.set_row(ROW["hydrophone_model"],   "Hydrophone Model",    info.hydrophone_model)
        r.set_row(ROW["hydrophone_cal_date"],"Hydrophone Cal Date", info.hydrophone_cal_date)
        r.set_row(ROW["hydrophone_cal_file"],"Hydrophone Cal File", info.hydrophone_cal_file)
        r.set_row(ROW["picoscope_variant"], "PicoScope Variant",  info.picoscope_variant)
        r.set_row(ROW["picoscope_sn"],      "PicoScope S/N",      info.picoscope_sn)
        r.set_row(ROW["picoscope_cal_date"],"PicoScope Cal Date", info.picoscope_cal_date)

        r.set_row(ROW["txm_sn"],           "Serial Number",       p.txm_sn)
        r.set_row(ROW["txm_freq_kHz"],     "Frequency",           self.frequency_kHz,   unit="kHz")
        r.set_row(ROW["txm_hwid"],         "Hardware ID",         info.txm_hwid)
        r.set_row(ROW["txm_fw_version"],   "Firmware Version",    info.txm_fw_version)

        r.set_row(ROW["console_sn"],       "Serial Number",       p.console_sn)
        r.set_row(ROW["console_hwid"],     "Hardware ID",         info.console_hwid)
        r.set_row(ROW["console_fw_version"],"Firmware Version",   info.console_fw_version)

        r.set_row(ROW["voltage_rail"],     "Voltage Rail Setting", self.voltage_V,      unit="V (+/-)")

        # Grade the static (info-only) checks eagerly so the operator
        # sees firmware / cal-date verdicts before any hardware
        # measurement kicks off. Idempotent - grade() re-runs them at
        # the end anyway.
        logger.info("Checking firmware + calibration acceptance...")
        self._grade_firmware()
        self._grade_calibration_dates()
        return info

    #: Detection margin required of the depth calibration's arrival
    #: (window peak / noise RMS); see ``calibrate_hydrophone_depth``.
    DEPTH_CAL_MIN_SNR = DEPTH_CAL_MIN_SNR

    def calibrate_depth_plane_wave(self, *,
                                    voltage_V: Optional[float] = None,
                                    n_pulses: int = 32,
                                    duration_usec: float = 8.0,
                                    skip_us: Optional[float] = None,
                                    focused_fallback_reason: Optional[str] = None,
                                    ) -> dict:
        """Run the plane-wave depth calibration (or its focused fallback).

        The arrival is searched for near the nominal (laser-aligned)
        hydrophone depth and must clear :attr:`DEPTH_CAL_MIN_SNR`;
        otherwise :class:`DepthNotFound` is raised. With
        ``focused_fallback_reason`` (why the plane wave failed), a
        pulse focused at the nominal depth is used instead: its much
        stronger signal at the hydrophone gives the depth, and D.3 is
        graded WARN when that depth is in range.

        Fires ``n_pulses`` short plane-wave bursts through
        :meth:`VerificationTank.calibrate_hydrophone_depth`, records
        the arrival time and inferred array-to-hydrophone distance,
        and updates ``ver.hydrophone_position[2]`` in place. Populates
        the D.12 (plane-wave arrival) and D.13 (plane-wave depth)
        report rows.

        Args:
            voltage_V: HV rail for the calibration pulses. Defaults
                to ``self.voltage_V`` (i.e. reuses the acceptance
                rail).
            n_pulses: Number of pulses in the averaged burst.
            duration_usec: Per-pulse duration (us).
            skip_us: Ignore samples before this time when hunting
                for the first arrival. ``None`` (default) lets the
                primitive auto-compute it from pulse geometry.

        Returns:
            The full result dict from
            :meth:`VerificationTank.calibrate_hydrophone_depth`.
        """
        v = float(self.voltage_V if voltage_V is None else voltage_V)
        nominal = float(self.criteria.peak_depth.nominal_for(self.frequency_kHz))
        focused = focused_fallback_reason is not None
        self._depth_focused_reason = focused_fallback_reason
        logger.info(
            "%s depth calibration: %d pulses @ %.1f V, %.1f us each, "
            "skip_us=%s",
            f"Focused-pulse (z={nominal:g} mm, fallback)" if focused else "Plane-wave",
            n_pulses, v, duration_usec,
            "auto" if skip_us is None else f"{float(skip_us):.1f}",
        )
        result = self.ver.calibrate_hydrophone_depth(
            voltage_V=v,
            n_pulses=n_pulses,
            duration_usec=duration_usec,
            skip_us=None if skip_us is None else float(skip_us),
            **self._depth_cal_capture_kwargs(),
            z_focus_mm=nominal if focused else None,
            store=True,
            save=False,
            expected_mm=nominal,
            min_snr=float(self.DEPTH_CAL_MIN_SNR),
        )
        self.report.depth_cal_plane_wave = result
        # D.2 is the plane-wave arrival; the fallback has none.
        self.report.set_row(
            ROW["plane_wave_arrival_us"],
            "Plane-Wave Arrival Time",
            None if focused else float(result["arrival_us"]),
            unit="us",
        )
        self.report.set_row(
            ROW["plane_wave_depth_mm"],
            "Plane-Wave Hydrophone Depth",
            float(result["distance_mm"]),
            unit="mm",
        )
        logger.info(
            "%s depth: arrival=%.3f us, distance=%.3f mm, SNR=%s%s "
            "(hydrophone_position[2] updated)",
            "Focused-pulse" if focused else "Plane-wave",
            float(result["arrival_us"]), float(result["distance_mm"]),
            "n/a" if result.get("snr") is None else f"{float(result['snr']):.1f}",
            "" if result.get("match_correlation") is None else
            f", matched filter r={float(result['match_correlation']):.3f}"
            + ("" if result.get("onset_distance_mm") is None else
               f" (onset pick {float(result['onset_distance_mm']):.2f} mm)"),
        )
        # Grade D.3 inline so the operator sees the plane-wave depth
        # verdict alongside the raw measurement.
        self._grade_hydrophone_depth()
        if not focused and result.get("match_correlation") is not None:
            self._add_tank_state_check("start of run", result,
                                       float(result["match_correlation"]))
        # calibrate_hydrophone_depth leaves the LIFU armed with 8 us
        # / 30 V / 32-pulse / single-trigger settings. Restore the
        # acceptance rail + default 20-cycle burst so find_peak and
        # the beam scans that follow don't fire the wrong pulse.
        self._apply_baseline_pulse()
        return result

    def _depth_cal_capture_kwargs(self) -> dict:
        """Scope window / timebase / range for plane-wave shots."""
        cfg = self.scan_config
        scope_kw = cfg.scope_kwargs()
        return {
            "time_start_us": scope_kw.get("time_start_s", 0.0) * 1e6
                if scope_kw.get("time_start_s") is not None else 0.0,
            "time_stop_us": scope_kw.get("time_stop_s", 100e-6) * 1e6
                if scope_kw.get("time_stop_s") is not None else 100.0,
            "sampling_interval_ns": float(scope_kw.get(
                "sampling_interval_ns", 100.0)),
            "hydrophone_range_mv": int(cfg.scope.hydrophone_range_mv),
        }

    # ------------------------------------------------------------------
    # Run-wide checks: plane-wave tank state (D.17), HV readback (D.18)
    # ------------------------------------------------------------------
    def _add_tank_state_check(self, label: str, result: Optional[dict],
                              correlation: Optional[float]) -> None:
        gate = None if result is None else result.get("match_min_correlation")
        passed = (None if correlation is None or gate is None
                  else bool(correlation >= float(gate)))
        self.report.tank_state_checks.append({
            "label": label,
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "correlation": correlation,
            "min_correlation": None if gate is None else float(gate),
            "passed": passed,
            "distance_mm": None if result is None else result.get("distance_mm"),
            "result": result,
        })
        self._grade_tank_state()

    def check_tank_state(self, label: str) -> Optional[bool]:
        """Re-fire the plane-wave shot and check its shape (D.17).

        The shallow-focus state can set in, or clear, part-way through
        a run (0016 day 2), so the start-of-run check alone isn't
        enough. Fires the same plane-wave shot as the depth
        calibration, at the current hydrophone depth, without moving
        anything, and matches it against the frequency's template.
        Returns ``None`` (and fires nothing) without a template.
        A failure is graded and logged; the run goes on, so the report
        still holds every measurement for diagnosis.
        """
        from .plane_wave_match import load_template
        if load_template(self.frequency_kHz) is None:
            return None
        if not hasattr(self.ver, "calibrate_hydrophone_depth"):
            return None
        z = float(self.ver.hydrophone_position[2])
        logger.info("Tank-state check (%s): plane-wave shot at z = %.2f mm...",
                    label, z)
        result, corr = None, None
        try:
            result = self.ver.calibrate_hydrophone_depth(
                voltage_V=float(self.voltage_V), n_pulses=32, duration_usec=8.0,
                **self._depth_cal_capture_kwargs(),
                store=False, save=False, expected_mm=z, method="matched")
            corr = result.get("match_correlation")
        except PlaneWaveShapeMismatch as e:
            result = e.result
            corr = e.details.get("correlation")
        except Exception as e:  # noqa: BLE001 - a check must not end the run
            logger.warning("Tank-state check (%s) could not be made: %s", label, e)
        finally:
            self._apply_baseline_pulse()
        self._add_tank_state_check(label, result,
                                   None if corr is None else float(corr))
        last = self.report.tank_state_checks[-1]
        if last["passed"] is False:
            logger.error(
                "Tank state changed (%s): plane-wave match r = %.2f, below "
                "%.2f. Measurements from here on may be in the shallow-focus "
                "state; check the hydrophone tip and the transducer face.",
                label, last["correlation"], last["min_correlation"])
        return last["passed"]

    def _grade_tank_state(self) -> Optional[bool]:
        """Grade D.17: every plane-wave check of the run matched."""
        checks = [c for c in self.report.tank_state_checks
                  if c.get("passed") is not None]
        if not checks:
            return None
        gate = min(float(c["min_correlation"]) for c in checks)
        passed = all(c["passed"] for c in checks)
        worst = min(float(c["correlation"]) for c in checks)
        note = "; ".join(
            f"{c['label']} r = {float(c['correlation']):.2f}"
            + ("" if c["passed"] else " (FAIL)") for c in checks)
        missed = [c["label"] for c in self.report.tank_state_checks
                  if c.get("passed") is None]
        if missed:
            note += "; not measured: " + ", ".join(missed)
        if not passed:
            note += (". The plane-wave shape changed (shallow-focus state); "
                     "check the hydrophone tip and transducer face")
        key = ROW["tank_state"]
        self.report.set_row(key, "Tank State (plane-wave match, min r)",
                            worst)
        self.report.grade_row(key, passed=passed,
                              threshold=f"r \u2265 {gate:.2f} at every check",
                              note=note)
        logger.info("[grade] Tank state \u2192 %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    def _read_hv(self, label: str, *, settle_retries: int = 3,
                 settle_s: float = 0.3) -> None:
        """Read the HV rail back and record it for D.18.

        Only when the tank can read it and a rail has been programmed.
        A reading out of tolerance is re-read a few times first, so a
        rail still slewing to a new setpoint isn't counted as an error.
        """
        read = getattr(self.ver, "read_hv_voltage", None)
        setpoint = getattr(self.ver, "hv_voltage", None)
        if not callable(read) or not isinstance(setpoint, (int, float)):
            return
        lim = float(self.criteria.tank_state.hv_max_error_V)
        v = read()
        for _ in range(settle_retries):
            if not isinstance(v, (int, float)) or abs(v - setpoint) <= lim:
                break
            time.sleep(settle_s)
            v = read()
        measured = float(v) if isinstance(v, (int, float)) else None
        self.report.hv_readback.append({
            "label": label, "setpoint_V": float(setpoint),
            "measured_V": measured,
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        if measured is None:
            logger.warning("HV readback (%s): no reading", label)
        elif abs(measured - setpoint) > lim:
            logger.error("HV readback (%s): %.2f V, programmed %.2f V",
                         label, measured, setpoint)
        else:
            logger.info("HV readback (%s): %.2f V (programmed %.2f V)",
                        label, measured, setpoint)

    def _grade_hv_readback(self) -> Optional[bool]:
        """Grade D.18: every HV readback within tolerance of its setpoint."""
        recs = [r for r in self.report.hv_readback if r["measured_V"] is not None]
        if not recs:
            return None
        lim = float(self.criteria.tank_state.hv_max_error_V)
        worst = max(recs, key=lambda r: abs(r["measured_V"] - r["setpoint_V"]))
        err = worst["measured_V"] - worst["setpoint_V"]
        passed = abs(err) <= lim
        missing = len(self.report.hv_readback) - len(recs)
        note = (f"{len(recs)} readings; worst {worst['label']}: "
                f"{worst['measured_V']:.2f} V with {worst['setpoint_V']:g} V set"
                + (f"; {missing} unreadable" if missing else ""))
        key = ROW["hv_readback"]
        self.report.set_row(key, "HV Rail Readback (max error)", abs(err), unit="V")
        self.report.grade_row(key, passed=passed,
                              threshold=f"|measured - set| \u2264 {lim:g} V",
                              note=note)
        logger.info("[grade] HV readback \u2192 %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    def _record_plane_wave_mismatch(self, e: PlaneWaveShapeMismatch) -> None:
        """Put a rejected (distorted) plane-wave calibration in the
        report: its trace and template in Figure 8, and D.3 failed with
        the match correlation."""
        self.report.depth_cal_plane_wave = e.result
        corr = float(e.details.get("correlation", float("nan")))
        gate = e.result.get("match_min_correlation")
        self.report.set_row(ROW["plane_wave_arrival_us"], "Plane-Wave Arrival Time",
                            None, unit="us")
        self.report.set_row(ROW["plane_wave_depth_mm"], "Plane-Wave Hydrophone Depth",
                            None, unit="mm")
        self.report.grade_row(
            ROW["plane_wave_depth_mm"], passed=False,
            note=(f"plane-wave shape distorted: matched-filter r = {corr:.2f}"
                  + ("" if gate is None else f" (healthy >= {float(gate):.2f})")
                  + f"; untrusted depth {float(e.result['distance_mm']):.2f} mm. "
                  "Check the hydrophone tip and transducer face."))
        logger.error("Plane-wave depth calibration rejected: %s", e)
        self._add_tank_state_check("start of run", e.result, corr)

    def find_peak_xy(self, *, x0: float = 0.0, y0: float = 0.0,
                     **kw) -> tuple[float, float]:
        """Locate the true (x, y) peak and update ``hydrophone_position``.

        Defaults ``x0``/``y0`` to the origin so the verification
        pipeline always seeds the search from a known reference,
        independent of any prior calibration or leftover position.
        """
        for k, v in self._burst_scope_kwargs().items():
            kw.setdefault(k, v)
        step = self.PEAK_GRID_STEP_MM_AT_400KHZ * 400.0 / self.frequency_kHz
        kw.setdefault("grid_step", round(step / 0.05) * 0.05)
        kw.setdefault("fit_window", self.PEAK_FIT_WINDOW)
        kw.setdefault("n_averages", self.PEAK_N_AVERAGES)
        if "pnp_window_us" not in kw:
            try:
                kw["pnp_window_us"] = self._pnp_window_us()
                kw.setdefault("metric", "prms")
            except (ValueError, RuntimeError) as e:
                logger.warning("Peak search falling back to RMS: %s", e)
        x, y = self.ver.find_peak(x0=x0, y0=y0,
                                  plot=self.plot, store=True, save=False,
                                  keep_plot_open=False, **kw)
        self.report.peak_xy_mm = (float(x), float(y))
        # Populate the D.13 / D.14 rows with the located peak so the
        # xlsx / PDF report carries the raw (x, y) alongside the
        # PASS/FAIL verdicts stamped by ``_grade_peak_xy``.
        self.report.set_row(ROW["peak_x_mm"], "Hydrophone X Position",
                            float(x), unit="mm")
        self.report.set_row(ROW["peak_y_mm"], "Hydrophone Y Position",
                            float(y), unit="mm")
        logger.info("Peak located at (%.4f, %.4f) mm", x, y)
        # Grade inline so the offset PASS/FAIL is visible immediately.
        self._grade_peak_offset()
        self._grade_peak_xy()
        return float(x), float(y)

    def run_beam_scans(self) -> dict:
        """Run 1-D lateral, 1-D elevation, 1-D axial, and 2-D scans.

        Geometry (extents / point counts) comes from
        :attr:`scan_config`; results are stored under
        ``"lateral_1d"``, ``"elevation_1d"``, ``"axial_1d"``,
        ``"scan_2d"``.
        """
        cfg = self.scan_config
        plan = cfg.plan_for(self.frequency_kHz)
        scope_kw = self._burst_scope_kwargs()
        n_avg = int(cfg.scope.n_averages)
        ext = plan.lateral_1d.extent_mm
        pts = plan.lateral_1d.points

        # The lateral / elevation peak-offset rows depend only on their
        # own sweep, so each is graded right after it completes.
        logger.info("Running 1-D lateral (x) scan (\u00b1%.1f mm, %d pts)...", ext, pts)
        self._read_hv("before lateral scan")
        lat = self.ver.scan_1d(
            dim="x", scan_range=(-ext, ext), num=pts,
            absolute=False, n_averages=n_avg, **scope_kw,
        )
        self._read_hv("after lateral scan")
        self.report.scans["lateral_1d"] = lat
        self._attach_window_pnp(lat)
        self._set_1d_peak_offset_row(lat, ROW["lateral_peak_offset_mm"],
                                     "1-D Lateral Peak Offset")
        self._grade_lateral_peak_offset()
        self._check_abort()

        ext_e = plan.elevation_1d.extent_mm
        pts_e = plan.elevation_1d.points
        logger.info("Running 1-D elevation (y) scan (\u00b1%.1f mm, %d pts)...",
                    ext_e, pts_e)
        self._read_hv("before elevation scan")
        elev = self.ver.scan_1d(
            dim="y", scan_range=(-ext_e, ext_e), num=pts_e,
            absolute=False, n_averages=n_avg, **scope_kw,
        )
        self._read_hv("after elevation scan")
        self.report.scans["elevation_1d"] = elev
        self._attach_window_pnp(elev)
        self._set_1d_peak_offset_row(elev, ROW["elevation_peak_offset_mm"],
                                     "1-D Elevation Peak Offset")
        self._grade_elevation_peak_offset()
        self._check_abort()

        ext_a = plan.axial_1d.extent_mm
        pts_a = plan.axial_1d.points
        logger.info("Running 1-D axial (z) scan (\u00b1%.1f mm, %d pts)...",
                    ext_a, pts_a)
        self._read_hv("before axial scan")
        axial = self.ver.scan_1d(
            dim="z", scan_range=(-ext_a, ext_a), num=pts_a,
            absolute=False, n_averages=n_avg, **scope_kw,
        )
        self._read_hv("after axial scan")
        self.report.scans["axial_1d"] = axial
        self._attach_window_pnp(axial)
        self._set_1d_peak_offset_row(axial, ROW["axial_peak_offset_mm"],
                                     "1-D Axial Peak Offset")
        self._grade_axial_peak_offset()
        self._check_abort()

        ext2 = plan.scan_2d.extent_mm
        pts2 = plan.scan_2d.points
        logger.info("Running 2-D scan (\u00b1%.1f mm, %d\u00d7%d pts)...", ext2, pts2, pts2)
        self._read_hv("before 2-D scan")
        two_d = self.ver.scan_2d(
            x_range=(-ext2, ext2), num_x=pts2,
            y_range=(-ext2, ext2), num_y=pts2,
            absolute=False, n_averages=n_avg, **scope_kw,
        )
        self._read_hv("after 2-D scan")
        self.report.scans["scan_2d"] = two_d
        self._attach_window_pnp(two_d)
        return {"lateral_1d": lat, "elevation_1d": elev,
                "axial_1d": axial, "scan_2d": two_d}

    def _set_1d_peak_offset_row(self, scan: ScanResult, row_key: str,
                                label: str) -> None:
        """Create a 1-D peak-offset row holding the sweep's argmax
        coordinate (NaN if it can't be extracted), ready for
        ``_grade_1d_peak_offset`` to stamp PASS/FAIL on."""
        try:
            coord_arr, _pnp, idx = _1d_scan_pnp_peak(scan)
            offset_mm = float(coord_arr[idx])
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not extract 1-D peak for %s: %s",
                           row_key, e)
            offset_mm = float("nan")
        self.report.set_row(row_key, label, offset_mm, unit="mm")

    def measure_waveform_at_peak(self) -> dict:
        """Fire at the peak; compute PNP + focused arrival depth.

        The waveform and PNP (D.14) are captured at
        ``criteria.pnp_at_peak.reference_voltage_V`` (50 V / 100 Vpp by
        default) rather than the scan voltage, so the reported PNP is
        directly comparable to the specified threshold. A single
        probe pulse at the scan voltage sizes the scope range; the
        capture steps to a wider range if it still clips.

        The capture fires :attr:`PULSE_DURATION_US` pulses so the
        transducer fully rings up. The graded PNP is the median of the
        local negative peaks inside :func:`clean_pnp_window_us` (after
        transmit RF pickup ends, before the acoustic pulse ends), with
        the window anchored on the focused arrival measured below.

        Also fills the five "image" rows D.4-D.8 with
        ``"see Figure N"`` cross-references. The reported focused
        arrival time (D.11) and focused-arrival hydrophone depth
        (D.12) come from a focused-arrival pulse train
        (``calibrate_hydrophone_depth`` steered at the commanded
        z-focus), which averages more pulses and uses the first-RF-peak
        picker with onset walk-back. The focused depth is
        graded against ``criteria.peak_depth`` (within ``tol_pct`` of
        ``nominal_mm``); the focused arrival time itself is
        informational.
        """
        logger.info("Measuring waveform at peak...")
        pos = self.ver.hydrophone_position
        xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
        pnp_duration_us = emitted_duration_us(self._pulse_duration_us(),
                                              self.frequency_kHz)
        scope_kw = self._burst_scope_kwargs()
        if hasattr(self.ver, "apply_pulse"):
            self.ver.apply_pulse(frequency_kHz=self.frequency_kHz,
                                 voltage=self.voltage_V,
                                 duration_usec=self._pulse_duration_us())
        self._apply_baseline_range()
        probe = self.ver.measure_pressure(*xyz, **scope_kw)
        if probe is None:
            raise RuntimeError("Scope timeout while measuring waveform at peak.")
        pnp_voltage_V = float(self.criteria.pnp_at_peak.reference_voltage_V)
        probe_mV = self._trace_peak_mV(probe)
        start_range = (
            choose_range_mv(probe_mV * pnp_voltage_V / self.voltage_V,
                            headroom_pct=self.scan_config.scope.voltage_scan_headroom_pct)
            if probe_mV is not None
            else int(self.scan_config.scope.hydrophone_range_mv)
        )
        can_range = hasattr(self.ver, "set_hydrophone_range")
        meas = None
        self.ver.set_voltage(pnp_voltage_V, wait=True)
        try:
            for rng in (r for r in PICOSCOPE_RANGES_MV if r >= start_range):
                if can_range:
                    self.ver.set_hydrophone_range(int(rng))
                meas = self.ver.measure_pressure(
                    *xyz, n_averages=int(self.scan_config.scope.pnp_n_averages),
                    **scope_kw,
                )
                if meas is None:
                    raise RuntimeError(
                        "Scope timeout while measuring waveform at peak.")
                peak_mV = self._trace_peak_mV(meas)
                if not can_range or peak_mV is None or peak_mV < 0.95 * rng:
                    break
                logger.warning(
                    "Waveform at peak clipped on \u00b1%d mV (%.1f mV); "
                    "retrying on a wider range", rng, peak_mV,
                )
        finally:
            self.ver.set_voltage(self.voltage_V, wait=True)
            self._apply_baseline_range()

        # Focused arrival + depth via the plane-wave-style calibrator
        # steered at the commanded z-focus. The picker subtracts the
        # transducer's max element delay, so ``distance_mm`` remains
        # the one-way array-to-hydrophone normal distance.
        z_focus_mm = float(pos[2])
        cfg = self.scan_config
        scope_kw = cfg.scope_kwargs()
        try:
            depth_result = self.ver.calibrate_hydrophone_depth(
                voltage_V=float(self.voltage_V),
                n_pulses=32,
                duration_usec=8.0,
                skip_us=None,  # auto-compute from pulse geometry
                time_start_us=(scope_kw.get("time_start_s", 0.0) or 0.0)
                              * 1e6,
                time_stop_us=(scope_kw.get("time_stop_s", 100e-6) or 100e-6)
                             * 1e6,
                sampling_interval_ns=float(scope_kw.get(
                    "sampling_interval_ns", 100.0)),
                hydrophone_range_mv=int(cfg.scope.hydrophone_range_mv),
                z_focus_mm=z_focus_mm,
                store=False,  # keep the plane-wave depth as the truth
                save=False,
                # Same detection as the plane wave: near the expected
                # depth, clearly above the noise (else DepthNotFound).
                expected_mm=z_focus_mm,
                min_snr=float(self.DEPTH_CAL_MIN_SNR),
            )
            self.report.depth_cal_focused = depth_result
            arrival_us = float(depth_result["arrival_us"])
            axial_depth_mm = float(depth_result["distance_mm"])
            max_delay_us = float(depth_result["max_delay_us"])
            focused_depth_error = None
        except Exception as e:  # noqa: BLE001 - graded as a D.16 failure
            # The long-pulse PNP capture overlaps transmit RF pickup, so it
            # can't stand in for the focused-arrival transmit. The run
            # goes on; D.16 is graded FAIL (see _grade_peak_depth).
            logger.warning(
                "Focused depth calibration failed (%s); focused arrival "
                "and depth are unavailable.", e,
            )
            arrival_us = None
            axial_depth_mm = float("nan")
            max_delay_us = 0.0
            focused_depth_error = str(e).rstrip(".")
        finally:
            # calibrate_hydrophone_depth leaves the LIFU armed with the
            # short-burst / high-voltage / 32-pulse settings. Restore
            # the acceptance state so the frequency / voltage sweeps
            # that follow fire the intended waveform.
            self._apply_baseline_pulse()

        pnp = (self._pnp_stats(meas["t"], meas["trace"])
               if meas["units"] == "Pa" else None)
        nan = float("nan")
        pnp_MPa = pnp["median"] / 1e6 if pnp else nan
        pnp_std_MPa = pnp["std"] / 1e6 if pnp else nan

        sos_m_per_s = float(cfg.sos_water_m_per_s)
        result = {
            **meas,
            "pnp_MPa": pnp_MPa,
            "pnp_std_MPa": pnp_std_MPa,
            "pnp_max_MPa": pnp["pnp"] / 1e6 if pnp else nan,
            "pnp_n_peaks": pnp["n_peaks"] if pnp else 0,
            "pnp_window_us": pnp["window_us"] if pnp else None,
            "pnp_peak_t_us": pnp["peak_t_us"] if pnp else np.empty(0),
            "pnp_peak_MPa": pnp["peak_values"] / 1e6 if pnp else np.empty(0),
            "pnp_duration_us": pnp_duration_us,
            "pnp_voltage_V": pnp_voltage_V,
            "peak_z_focus_mm": z_focus_mm,
            "focused_depth_mm": axial_depth_mm,
            "focused_arrival_us": arrival_us,
            "focused_depth_error": focused_depth_error,
            # Legacy aliases kept so any external consumer (or older
            # notebook / script) that reads the ``waveform_at_peak``
            # dict still finds the same values under their previous
            # keys.
            "axial_depth_mm": axial_depth_mm,
            "arrival_us": arrival_us,
            "focused_max_delay_us": max_delay_us,
            "sos_water_m_per_s": sos_m_per_s,
        }
        self.report.waveform_at_peak = result

        # D.4 / D.7 - D.9 / D.11 are figure cross-references so the
        # row grid isn't sparse in the PDF/XLSX. The figures
        # themselves are still embedded on the "Figures" sheet / PDF
        # pages.
        self.report.set_row(ROW["scan_2d_image"],   "2-D XY Scan",       "see Figure 1")
        self.report.set_row(ROW["lateral_image"],   "1-D Lateral Scan",  "see Figure 2")
        self.report.set_row(ROW["elevation_image"], "1-D Elevation Scan","see Figure 3")
        self.report.set_row(ROW["axial_image"],     "1-D Axial Scan",    "see Figure 4")
        self.report.set_row(ROW["waveform_image"],  "Waveform at Peak",  "see Figure 5")

        # D.14 is the focused-pulse PNP (graded against
        # ``criteria.pnp_at_peak``). D.15 is the raw focused-pulse
        # arrival time (informational only; the focused pulse arrives at
        # ``distance / SOS + max_delay_us`` so a meaningful acceptance
        # threshold would have to reference the geometric max delay).
        # D.16 is the arrival-derived depth (max-delay corrected)
        # which IS graded against ``criteria.peak_depth``.
        self.report.set_row(ROW["pnp_at_peak_MPa"],
                            f"Focused Pulse Median PNP ({pnp_voltage_V:g}V/"
                            f"{2 * pnp_voltage_V:g}Vpp)",
                            pnp_MPa, unit="MPa")
        self.report.set_row(ROW["focused_arrival_us"],
                            "Focused Pulse Arrival Time",
                            arrival_us if arrival_us is not None else float("nan"),
                            unit="us")
        self.report.set_row(ROW["focused_depth_mm"],
                            "Focused Pulse Hydrophone Depth",
                            axial_depth_mm, unit="mm")
        logger.info(
            "Waveform at peak: median PNP=%.3f \u00b1 %.3f MPa over %d negative "
            "peaks in %s us (%.0f us pulse) at %g V, arrival=%s, depth=%.2f mm "
            "(sos=%.0f m/s)",
            pnp_MPa, pnp_std_MPa, result["pnp_n_peaks"],
            "%.1f-%.1f" % pnp["window_us"] if pnp else "n/a",
            pnp_duration_us, pnp_voltage_V,
            f"{arrival_us:.2f}us" if arrival_us is not None else "n/a",
            axial_depth_mm, sos_m_per_s,
        )
        # Grade inline so the operator sees the PASS/FAIL verdict
        # immediately after the measurement, not retroactively at
        # the end of the run.
        self._grade_pnp_at_peak()
        self._grade_peak_depth()
        return result

    def sweep_frequency(self, *, duration_usec: Optional[float] = None) -> ScanResult:
        """Sweep pulse frequency around nominal; fill E.2.. with per-freq PNPs.

        The section's PASS/FAIL is graded on the final row (deviation
        of the nominal-frequency PNP from the peak PNP in the sweep),
        which sits after the per-frequency PNP rows because it is
        only computable once the sweep has completed. The individual
        E.2.. per-frequency rows are informational only.
        """
        cfg = self.scan_config
        offsets = cfg.plan_for(self.frequency_kHz).frequency_sweep.offsets_kHz
        freqs = self.frequency_kHz + np.asarray(offsets, dtype=float)
        if duration_usec is None:
            duration_usec = self._pulse_duration_us()
        self._apply_baseline_range()
        logger.info("Frequency sweep across %s kHz...", freqs.tolist())
        result = self.ver.scan_frequency(
            frequencies_kHz=freqs,
            duration_usec=duration_usec,
            n_averages=int(cfg.scope.pnp_n_averages),
            **self._burst_scope_kwargs(duration_usec),
        )
        # Per-freq clean-window median PNP.
        traces = np.atleast_2d(result.traces)
        pnp, pnp_std = self._sweep_pnp_MPa(result.t, traces, freqs,
                                           duration_us=duration_usec)
        self.report.scans["freq_sweep"] = result
        self.report.freq_response = {
            "frequencies_kHz": freqs,
            "pnp_MPa": pnp,
            "pnp_std_MPa": pnp_std,
            "voltage_V": self.voltage_V,
        }
        self.report.set_row("E.1", "Voltage Rail Setting", self.voltage_V, unit="V (+/-)")
        # E.2.. : informational per-frequency PNP values (no grading).
        for i, (f, p) in enumerate(zip(freqs, pnp), start=2):
            row_id = f"E.{i}"
            label = f"Median PNP ({int(round(f))} kHz)"
            self.report.set_row(row_id, label, float(p), unit="MPa")
        # PNP deviation at nominal freq is the graded row and sits at
        # the end of the E section because it is only computed after
        # the sweep completes.
        ROW["freq_deviation_pct"] = f"E.{len(freqs) + 2}"
        # Grade inline so the PASS/FAIL is logged as soon as
        # the sweep finishes.
        self._grade_freq_response()
        return result

    def sweep_voltage(self, *,
                      voltages_V: Optional[np.ndarray] = None) -> ScanResult:
        """Sweep HV rail; fill F.2 - F.7 and compute linearity R^2.

        The scope's vertical range is picked once as the widest
        predicted across all voltages, so every point is captured in a
        single rapid-block pass. The trade-off is coarser vertical
        resolution on the low-voltage points, but the linearity R**2
        computation is unaffected because peak amplitude is what
        matters.

        Args:
            voltages_V: Override the voltages in :attr:`scan_config`.
        """
        cfg = self.scan_config
        vsweep = cfg.plan_for(self.frequency_kHz).voltage_sweep
        volts = np.asarray(
            vsweep.voltages_V if voltages_V is None else voltages_V,
            dtype=float,
        )
        volts = np.sort(volts)
        logger.info("Voltage sweep across %s V...", volts.tolist())

        # Pick the widest predicted scope range so every point fits in
        # one rapid-block pass. Fall back to leaving the scope alone
        # if we can't predict amplitudes yet (no baseline waveform,
        # no hydrophone).
        base_peak_mV = self._predict_peak_mV_at_ref()
        baseline_range_mV = int(cfg.scope.hydrophone_range_mv)
        # If the baseline waveform_at_peak capture saturated the scope,
        # the predicted peak equals the range and every downstream
        # scaling estimate would come out too small (the classic
        # "linear R^2=1.0 straight line clipped to the range ceiling"
        # symptom). Re-probe on progressively wider ranges until the
        # capture is comfortably unclipped, and use that peak instead.
        SATURATION_FRAC = 0.95
        if (base_peak_mV is not None
                and base_peak_mV >= SATURATION_FRAC * baseline_range_mV):
            logger.warning(
                "waveform_at_peak was clipped (%.1f mV >= %.0f%% of "
                "+/-%d mV baseline range); re-probing on wider range "
                "before sizing voltage sweep",
                base_peak_mV, SATURATION_FRAC * 100.0, baseline_range_mV,
            )
            reprobed = self._probe_unclipped_peak_mV(
                saturation_frac=SATURATION_FRAC,
            )
            if reprobed is not None:
                logger.info(
                    "Re-probed unclipped peak = %.1f mV "
                    "(was %.1f mV clipped at +/-%d mV)",
                    reprobed, base_peak_mV, baseline_range_mV,
                )
                base_peak_mV = reprobed
            else:
                logger.warning(
                    "Could not obtain an unclipped peak on any wider "
                    "range; sweep range will fall back to voltage_sweep."
                    "range_mv floor.",
                )
                base_peak_mV = None
        widest_range = None
        if base_peak_mV is not None and self.voltage_V > 0:
            headroom = cfg.scope.voltage_scan_headroom_pct
            widest_range = max(
                choose_range_mv(base_peak_mV * float(v) / float(self.voltage_V),
                                headroom_pct=headroom)
                for v in volts
            )
        # Apply the configured voltage-sweep floor (quantized up to a
        # valid PicoScope range). Guarantees the sweep uses at least
        # this range even when the auto prediction is missing or too
        # small (e.g. clipped baseline waveform, no hydrophone).
        sweep_floor_mV = int(vsweep.range_mv)
        sweep_floor = next((r for r in PICOSCOPE_RANGES_MV
                            if r >= sweep_floor_mV),
                           PICOSCOPE_RANGES_MV[-1])
        widest_range = (sweep_floor if widest_range is None
                        else max(widest_range, sweep_floor))
        if hasattr(self.ver, "set_hydrophone_range"):
            try:
                self.ver.set_hydrophone_range(int(widest_range))
                logger.info(
                    "Voltage sweep scope range \u00b1%d mV",
                    int(widest_range),
                )
            except Exception as e:
                logger.warning("Could not set scope range %s: %s",
                               widest_range, e)

        result = self.ver.scan_voltage(
            voltages_V=volts,
            n_averages=int(cfg.scope.n_averages),
            **self._burst_scope_kwargs(),
        )
        hv_meas = np.ravel(np.asarray(
            (getattr(result, "metadata", None) or {}).get("hv_readback_V", []),
            dtype=float))
        if hv_meas.size == volts.size:
            for v_set, v_meas in zip(volts, hv_meas):
                self.report.hv_readback.append({
                    "label": f"voltage sweep {v_set:g} V",
                    "setpoint_V": float(v_set),
                    "measured_V": None if not np.isfinite(v_meas) else float(v_meas),
                    "time": datetime.datetime.now().isoformat(timespec="seconds"),
                })
        self._read_hv("after voltage sweep")
        # Reset to baseline for anything downstream.
        self._apply_baseline_range()

        traces = np.atleast_2d(result.traces)
        pnp, pnp_std = self._sweep_pnp_MPa(
            result.t, traces, np.full(traces.shape[0], self.frequency_kHz))
        slope, intercept, r2 = _linear_r2(volts, pnp)
        self.report.scans["voltage_sweep"] = result
        self.report.voltage_response = {
            "voltages_V": volts,
            "pnp_MPa": pnp,
            "pnp_std_MPa": pnp_std,
            "slope_MPa_per_V": slope,
            "intercept_MPa": intercept,
            "r2": r2,
        }
        self.report.set_row("F.1", "Frequency Setting", self.frequency_kHz, unit="kHz")
        for i, (v, p) in enumerate(zip(volts, pnp), start=2):
            row_id = f"F.{i}"
            label = f"Median PNP ({int(round(v))}V/{int(round(2*v))}Vpp)"
            self.report.set_row(row_id, label, float(p), unit="MPa")
        # F.8 carries the linearity R**2 (the metric the section's
        # PASS/FAIL is graded on). The individual F.2 - F.7 PNP rows
        # stay ungraded (status="NA") so their values aren't
        # misinterpreted as per-voltage acceptance results.
        self.report.set_row(ROW["voltage_r2"], "Voltage Linearity R**2",
                            float(r2))
        logger.info("Voltage linearity: slope=%.4f MPa/V  R**2=%.4f",
                    slope, r2)
        # Grade inline so R**2 PASS/FAIL is logged as soon as the
        # sweep finishes.
        self._grade_voltage_linearity()
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    #: Extra time (us) kept after the end of the burst's arrival.
    BURST_WINDOW_MARGIN_US = 10.0
    #: Acceptance pulse duration (us); long enough to fully ring up.
    #: Default for frequencies not listed in
    #: :attr:`PULSE_DURATION_US_BY_FREQ_KHZ` (see :meth:`pulse_duration_us_for`).
    PULSE_DURATION_US = 60.0
    #: Per-frequency acceptance pulse duration (us). The 155 kHz modules
    #: ring up more slowly (in us), so their clean PNP window - which
    #: opens once transmission stops - needs a longer burst to land on
    #: full-amplitude cycles.
    PULSE_DURATION_US_BY_FREQ_KHZ = {155.0: 80.0, 400.0: 60.0}
    #: Margins (us) for :func:`clean_pnp_window_us` on every PNP measurement.
    PNP_WINDOW_START_MARGIN_US = 3.0
    PNP_WINDOW_END_MARGIN_US = 3.0
    #: Peak-search grid step (mm) at 400 kHz; scaled with wavelength so
    #: the fit window spans the same fraction of the beam (0.5 mm at 155 kHz).
    PEAK_GRID_STEP_MM_AT_400KHZ = 0.2
    #: Peak-search fit window half-width (grid steps) and averages per point.
    PEAK_FIT_WINDOW = 2
    PEAK_N_AVERAGES = 5

    @classmethod
    def pulse_duration_us_for(cls, frequency_kHz: float) -> float:
        """Acceptance pulse duration (us) for a module frequency."""
        return float(cls.PULSE_DURATION_US_BY_FREQ_KHZ.get(
            float(frequency_kHz), cls.PULSE_DURATION_US))

    def _pulse_duration_us(self) -> float:
        """Acceptance pulse duration (us) requested from the LIFU."""
        return self.pulse_duration_us_for(self.frequency_kHz)

    def _pnp_window_us(self, frequency_kHz: Optional[float] = None,
                       duration_us: Optional[float] = None) -> tuple[float, float]:
        """Clean PNP window at the hydrophone for the acceptance pulse.

        Anchored on the measured focused arrival once
        :meth:`measure_waveform_at_peak` has run, otherwise on the
        array geometry at ``hydrophone_position``.
        """
        f = self.frequency_kHz if frequency_kHz is None else float(frequency_kHz)
        dur = emitted_duration_us(
            self._pulse_duration_us() if duration_us is None else duration_us, f)
        dc = self.report.depth_cal_focused
        if dc:
            arrival_us, max_delay_us = float(dc["arrival_us"]), float(dc["max_delay_us"])
        else:
            pos = self.ver.hydrophone_position
            arrival_us, _, max_delay_us = self.ver.focus_timing_us(
                float(pos[0]), float(pos[1]), float(pos[2]))
        return clean_pnp_window_us(
            duration_us=dur, arrival_us=arrival_us, max_delay_us=max_delay_us,
            start_margin_us=self.PNP_WINDOW_START_MARGIN_US,
            end_margin_us=self.PNP_WINDOW_END_MARGIN_US,
        )

    def _attach_window_pnp(self, scan: ScanResult) -> None:
        """Store per-point clean-window PNP in ``scan.metadata["window_pnp"]``
        so the graders and figures (via ``scan.reduce("pnp")``) use it.

        When the scan kept its per-repeat traces (1-D scans), each point's
        PNP is the median over repeats, so one noisy repeat can't spike
        the profile, and ``metadata["window_pnp_std"]`` holds the
        across-repeat sample std (NaN with fewer than two repeats).
        """
        repeats = scan.metadata.get("repeat_traces")
        try:
            pnp = scan_window_pnp(
                scan, self.ver.focus_timing_us,
                duration_us=emitted_duration_us(self._pulse_duration_us(),
                                                self.frequency_kHz),
                frequency_kHz=self.frequency_kHz,
                start_margin_us=self.PNP_WINDOW_START_MARGIN_US,
                end_margin_us=self.PNP_WINDOW_END_MARGIN_US,
                traces=repeats,
            )
        except (KeyError, ValueError, RuntimeError) as e:
            logger.warning("Scan PNP falls back to the whole-trace minimum: %s", e)
            return
        if repeats is not None:
            scan.metadata["window_pnp_repeats"] = pnp
            n = np.isfinite(pnp).sum(axis=-1)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(pnp, axis=-1)
                std = np.nanstd(pnp, axis=-1, ddof=1)
            scan.metadata["window_pnp_std"] = np.where(n > 1, std, np.nan)
            pnp = med
        n_bad = int(np.count_nonzero(~np.isfinite(pnp)))
        if n_bad:
            logger.warning("%d of %d scan points have no clean PNP window",
                           n_bad, pnp.size)
        scan.metadata["window_pnp"] = pnp

    def _pnp_stats(self, t_us, trace, *, frequency_kHz: Optional[float] = None,
                   duration_us: Optional[float] = None) -> Optional[dict]:
        """:func:`windowed_pnp` over :meth:`_pnp_window_us`, or ``None``
        if no clean window can be formed."""
        f = self.frequency_kHz if frequency_kHz is None else float(frequency_kHz)
        try:
            window = self._pnp_window_us(f, duration_us)
            return windowed_pnp(t_us, trace, window, frequency_kHz=f)
        except (ValueError, RuntimeError) as e:
            logger.warning("Clean-window PNP unavailable: %s", e)
            return None

    def _sweep_pnp_MPa(self, t_us, traces, freqs_kHz, *,
                       duration_us: Optional[float] = None,
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Per-trace clean-window ``(median, std)`` PNP in MPa (NaN if unavailable)."""
        stats = [self._pnp_stats(t_us, row, frequency_kHz=f, duration_us=duration_us)
                 for f, row in zip(freqs_kHz, traces)]
        nan = float("nan")
        median = np.array([s["median"] / 1e6 if s else nan for s in stats])
        std = np.array([s["std"] / 1e6 if s else nan for s in stats])
        return median, std

    def _burst_scope_kwargs(self, duration_usec: Optional[float] = None) -> dict:
        """Scope kwargs with ``time_stop`` extended to cover the full burst.

        The window must reach ``arrival + burst duration + margin``,
        where arrival is at the deepest axial-scan point. The burst
        defaults to :meth:`_pulse_duration_us`. The configured
        ``time_stop_us`` is kept when it is already long enough.
        """
        cfg = self.scan_config
        if duration_usec is None:
            duration_usec = self._pulse_duration_us()
        axial_ext = cfg.plan_for(self.frequency_kHz).axial_1d.extent_mm
        z_mm = float(self.ver.hydrophone_position[2]) + float(axial_ext)
        arrival_us = z_mm / (float(cfg.sos_water_m_per_s) / 1000.0)
        min_stop_us = arrival_us + float(duration_usec) + self.BURST_WINDOW_MARGIN_US
        return cfg.scope_kwargs(min_time_stop_us=min_stop_us)

    def _apply_baseline_range(self) -> None:
        """Reset the scope's hydrophone channel to the configured baseline."""
        rng = int(self.scan_config.scope.hydrophone_range_mv)
        if hasattr(self.ver, "set_hydrophone_range"):
            try:
                self.ver.set_hydrophone_range(rng)
            except Exception as e:
                logger.debug("set_hydrophone_range(%d) failed: %s", rng, e)

    def _apply_baseline_pulse(self) -> None:
        """Re-arm the LIFU with the acceptance pulse settings and
        re-steer to the current ``hydrophone_position``.

        :meth:`VerificationTank.calibrate_hydrophone_depth` mutates the
        LIFU (voltage=30 V, duration=8 us, pulse_count=32,
        trigger_mode="single") AND calls ``set_focus(0, 0, z_focus)``,
        never restoring either. Any phase that fires pulses afterwards
        -- :meth:`find_peak`, the beam scans, the frequency /
        voltage sweeps -- would inherit those stale settings and see
        a transient short-burst field at the wrong rail steered at
        the array center (a sidelobe when the peak is off-axis)
        instead of the steady-state 20-cycle burst focused at the
        empirical peak. This method re-applies the acceptance
        defaults and re-steers to
        ``self.ver.hydrophone_position`` so downstream phases start
        from a clean, peak-centered state.
        """
        if hasattr(self.ver, "apply_pulse"):
            try:
                self.ver.apply_pulse(
                    frequency_kHz=self.frequency_kHz,
                    voltage=self.voltage_V,
                    duration_usec=self._pulse_duration_us(),
                )
            except Exception as e:
                logger.warning(
                    "apply_pulse(freq=%g kHz, voltage=%g V) failed while "
                    "restoring baseline: %s",
                    self.frequency_kHz, self.voltage_V, e,
                )
        if hasattr(self.ver, "set_focus"):
            pos = self.ver.hydrophone_position
            try:
                self.ver.set_focus(float(pos[0]), float(pos[1]),
                                   float(pos[2]))
            except Exception as e:
                logger.warning(
                    "set_focus(%.3f, %.3f, %.3f) failed while restoring "
                    "baseline: %s",
                    float(pos[0]), float(pos[1]), float(pos[2]), e,
                )

    def _trace_peak_mV(self, meas: dict) -> Optional[float]:
        """Single-sided peak of a capture in scope mV, or ``None`` if a
        Pa trace can't be converted back (no hydrophone calibration)."""
        peak = float(np.max(np.abs(np.asarray(meas["trace"], dtype=float))))
        if meas.get("units") != "Pa":
            return peak
        hyd = getattr(self.ver, "hydrophone", None)
        if hyd is None:
            return None
        try:
            pa_per_v = float(hyd.get_frequency_response(self.frequency_kHz * 1e3))
        except Exception:
            return None
        if pa_per_v <= 0:
            return None
        return peak / pa_per_v * 1000.0

    def _predict_peak_mV_at_ref(self) -> Optional[float]:
        """Estimate the single-sided peak hydrophone signal in mV at ``self.voltage_V``.

        Scales the :attr:`report.waveform_at_peak` capture (taken at
        ``pnp_voltage_V``) linearly to ``self.voltage_V``. Returns
        ``None`` if we can't derive one (no waveform captured yet, no
        hydrophone attached, etc.).
        """
        wf = self.report.waveform_at_peak
        if not wf or np.asarray(wf.get("trace")).size == 0:
            return None
        peak_mV = self._trace_peak_mV(wf)
        if peak_mV is None:
            return None
        return peak_mV * self.voltage_V / float(wf["pnp_voltage_V"])

    def _probe_unclipped_peak_mV(self, *,
                                 max_range_mv: int = 5000,
                                 saturation_frac: float = 0.95,
                                 ) -> Optional[float]:
        """Fire a single pulse at the calibrated peak on progressively
        wider scope ranges until the capture is unclipped.

        Used by :meth:`sweep_voltage` when the baseline
        ``waveform_at_peak`` capture appears to have saturated the
        PicoScope. Iterates :data:`PICOSCOPE_RANGES_MV` starting above
        the current baseline range; on each range fires
        :meth:`VerificationTank.measure_pressure` at the calibrated
        hydrophone position (same pulse settings as the acceptance
        run) and returns the peak amplitude in mV as soon as the
        capture stays below ``saturation_frac`` of that range.

        Restores the baseline scope range on return.

        Returns:
            Peak amplitude in mV at the current ``self.voltage_V``, or
            ``None`` if no wider range yielded an unclipped capture
            (e.g. no hydrophone, no scope, or truly saturating at
            ``max_range_mv``).
        """
        if not hasattr(self.ver, "set_hydrophone_range"):
            return None
        pos = self.ver.hydrophone_position
        cfg = self.scan_config
        baseline_range = int(cfg.scope.hydrophone_range_mv)
        scope_kw = self._burst_scope_kwargs()
        hyd = getattr(self.ver, "hydrophone", None)
        pa_per_v: Optional[float] = None
        if hyd is not None:
            try:
                pa_per_v = float(hyd.get_frequency_response(
                    self.frequency_kHz * 1e3))
                if pa_per_v <= 0:
                    pa_per_v = None
            except Exception:
                pa_per_v = None
        try:
            for r in PICOSCOPE_RANGES_MV:
                if r <= baseline_range:
                    continue
                if r > max_range_mv:
                    break
                try:
                    self.ver.set_hydrophone_range(int(r))
                except Exception as e:
                    logger.debug("set_hydrophone_range(%d) failed: %s", r, e)
                    continue
                meas = self.ver.measure_pressure(
                    float(pos[0]), float(pos[1]), float(pos[2]),
                    **scope_kw,
                )
                if meas is None:
                    logger.debug("Probe at +/-%d mV: scope timeout", r)
                    continue
                trace = np.asarray(meas["trace"], dtype=float)
                if trace.size == 0:
                    continue
                if meas.get("units") == "Pa":
                    if pa_per_v is None:
                        continue
                    peak_mV = float(np.max(np.abs(trace))) / pa_per_v * 1e3
                else:
                    peak_mV = float(np.max(np.abs(trace)))
                logger.info(
                    "Probe at +/-%d mV: peak=%.1f mV (%.0f%% of range)",
                    r, peak_mV, 100.0 * peak_mV / float(r),
                )
                if peak_mV < saturation_frac * float(r):
                    return peak_mV
            return None
        finally:
            self._apply_baseline_range()

    # ------------------------------------------------------------------
    # Grading
    # ------------------------------------------------------------------
    # The per-section ``_grade_*`` helpers are called from within the
    # measurement methods themselves so the operator sees a PASS/FAIL
    # verdict for each phase as soon as the underlying data lands.
    # ``grade()`` at the end of the run just aggregates whatever
    # verdicts are already recorded (plus a couple of section-less
    # checks like peak offset).

    def _grade_pnp_at_peak(self) -> Optional[bool]:
        """Stamp the D.7 row with PASS/FAIL and log the verdict."""
        wf = self.report.waveform_at_peak
        if not wf:
            return None
        pnp_MPa = float(wf.get("pnp_MPa", float("nan")))
        ref_V = float(self.criteria.pnp_at_peak.reference_voltage_V)
        meas_V = float(wf["pnp_voltage_V"])
        thr_ref_MPa = self.criteria.pnp_min_MPa_for(self.frequency_kHz)
        thr_MPa = thr_ref_MPa * meas_V / ref_V
        passed = pnp_MPa >= thr_MPa
        note = f"threshold >= {thr_ref_MPa:g} MPa at {ref_V:g} V"
        if meas_V != ref_V:
            note += f" (scaled to {thr_MPa:.3f} MPa at {meas_V:g} V)"
        self.report.grade_row(ROW["pnp_at_peak_MPa"], passed=passed,
                              threshold=thr_MPa, note=note)
        logger.info("[grade] PNP at peak \u2192 %s (measured=%.3f MPa at %g V, %s)",
                    "PASS" if passed else "FAIL", pnp_MPa, meas_V, note)
        return passed

    def _grade_freq_response(self) -> Optional[bool]:
        """Grade the trailing E-section row: how far below the sweep
        peak the PNP at nominal frequency sits, as a percentage of
        the peak. Passes if the deviation is within
        ``criteria.freq_response.max_deviation_pct_for(freq)``. The individual
        per-frequency PNP rows (E.2..) are left informational
        (``status="NA"``)."""
        fr = self.report.freq_response
        pnp = np.asarray(fr.get("pnp_MPa", []), dtype=float)
        freqs = np.asarray(fr.get("frequencies_kHz", []), dtype=float)
        if pnp.size == 0 or freqs.size == 0 or pnp.size != freqs.size:
            return None
        peak = float(np.max(pnp))
        if peak <= 0:
            return None
        # PNP at (or nearest to) the nominal frequency.
        idx_nom = int(np.argmin(np.abs(freqs - self.frequency_kHz)))
        pnp_nom = float(pnp[idx_nom])
        deviation_pct = (peak - pnp_nom) / peak * 100.0
        max_dev = self.criteria.freq_response.max_deviation_pct_for(
            self.frequency_kHz)
        passed = deviation_pct <= max_dev
        note = (f"nominal={pnp_nom:.3f} MPa, peak={peak:.3f} MPa "
                f"@ {freqs[int(np.argmax(pnp))]:.0f} kHz "
                f"(max dev {max_dev:g}%)")
        self.report.set_row(
            ROW["freq_deviation_pct"],
            "PNP Deviation at Nominal Freq",
            float(deviation_pct),
            unit="%",
        )
        self.report.grade_row(ROW["freq_deviation_pct"], passed=passed,
                              threshold=max_dev, note=note)
        logger.info("[grade] Frequency response \u2192 %s "
                    "(deviation=%.2f%%, %s)",
                    "PASS" if passed else "FAIL", deviation_pct, note)
        return passed

    def _grade_voltage_linearity(self) -> Optional[bool]:
        """Stamp the F.8 R**2 row with PASS/FAIL and log the verdict.
        The individual F.2 - F.7 PNP rows are left with ``status="NA"``
        so their values aren't misinterpreted as per-voltage
        acceptance results."""
        vr = self.report.voltage_response
        if vr.get("r2") is None:
            return None
        r2 = float(vr["r2"])
        r2_min = float(self.criteria.voltage_linearity.r2_min)
        passed = r2 >= r2_min
        note = f"R**2 = {r2:.4f} (min {r2_min})"
        if ROW["voltage_r2"] in self.report.rows:
            self.report.grade_row(ROW["voltage_r2"], passed=passed,
                                  threshold=r2_min, note=note)
        logger.info("[grade] Voltage linearity \u2192 %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    def _grade_peak_offset(self) -> Optional[bool]:
        """Peak offset from nominal (0, 0). No dedicated report row --
        log-only for now."""
        fallback = getattr(self, "_peak_fallback", None)
        if fallback is not None and not fallback[1]:
            logger.info("[grade] Peak offset \u2192 FAIL (%s)", fallback[0])
            return False
        if not self.report.peak_xy_mm:
            return None
        off = float(np.hypot(*self.report.peak_xy_mm))
        max_mm = self.criteria.peak_offset.max_mm
        passed = off <= max_mm
        note = f"|peak - (0,0)| = {off:.3f} mm (max {max_mm} mm)"
        logger.info("[grade] Peak offset \u2192 %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    def _grade_peak_xy(self) -> Optional[bool]:
        """Grade D.10 / D.11 on per-axis displacement from (0, 0).

        Passes when both ``|x|`` and ``|y|`` are within
        ``criteria.peak_offset.max_axis_mm_for(frequency)``. Returns the combined
        verdict (both must pass) or ``None`` if the peak has not
        been located yet.
        """
        max_axis = float(self.criteria.peak_offset.max_axis_mm_for(self.frequency_kHz))
        threshold = f"|axis| \u2264 {max_axis} mm"
        fallback = getattr(self, "_peak_fallback", None)
        if fallback is not None and not fallback[1]:
            # The search found no peak: record the failure.
            note = f"{fallback[0]}; continued at (0, 0)"
            for key, axis in ((ROW["peak_x_mm"], "X"), (ROW["peak_y_mm"], "Y")):
                if key not in self.report.rows:
                    self.report.set_row(key, f"Hydrophone {axis} Position",
                                        None, unit="mm")
                self.report.grade_row(key, passed=False, threshold=threshold,
                                      note=note)
                logger.info("[grade] Peak %s \u2192 FAIL (%s)", axis, note)
            return False
        if not self.report.peak_xy_mm:
            return None
        x, y = float(self.report.peak_xy_mm[0]), float(self.report.peak_xy_mm[1])
        x_pass = abs(x) <= max_axis
        y_pass = abs(y) <= max_axis
        suffix = "; continued at the found peak" if fallback is not None else ""
        if ROW["peak_x_mm"] in self.report.rows:
            self.report.grade_row(ROW["peak_x_mm"], passed=x_pass,
                                  threshold=threshold,
                                  note=f"|x| = {abs(x):.3f} mm{suffix}")
        if ROW["peak_y_mm"] in self.report.rows:
            self.report.grade_row(ROW["peak_y_mm"], passed=y_pass,
                                  threshold=threshold,
                                  note=f"|y| = {abs(y):.3f} mm{suffix}")
        logger.info(
            "[grade] Peak X \u2192 %s (|x|=%.3f mm, max %.2f mm)",
            "PASS" if x_pass else "FAIL", abs(x), max_axis,
        )
        logger.info(
            "[grade] Peak Y \u2192 %s (|y|=%.3f mm, max %.2f mm)",
            "PASS" if y_pass else "FAIL", abs(y), max_axis,
        )
        return x_pass and y_pass

    def _grade_peak_depth(self) -> Optional[bool]:
        """Grade D.16 on focused-arrival hydrophone depth vs. nominal.

        Passes when
        ``|depth - nominal_mm(freq)| <= focused_tol_pct% * nominal_mm(freq)``.
        Returns the boolean verdict, or ``None`` if
        ``measure_waveform_at_peak`` has not been called yet. A focused
        arrival that could not be found grades FAIL: the depth was not
        verified, so the check must not drop out of the verdict.
        """
        wf = self.report.waveform_at_peak
        if not wf:
            return None
        crit = self.criteria.peak_depth
        nominal = float(crit.nominal_for(self.frequency_kHz))
        tol_mm = nominal * float(crit.focused_tol_pct) / 100.0
        depth = wf.get("focused_depth_mm", wf.get("axial_depth_mm"))
        if depth is None or not np.isfinite(depth):
            error = wf.get("focused_depth_error")
            if not error:
                return None
            note = f"focused arrival not found: {error}"
            if ROW["focused_depth_mm"] in self.report.rows:
                self.report.grade_row(ROW["focused_depth_mm"], passed=False,
                                      threshold=f"{nominal:.1f} \u00b1 {tol_mm:.2f} mm",
                                      note=note)
            logger.info("[grade] Peak depth \u2192 FAIL (%s)", note)
            return False
        passed = abs(float(depth) - nominal) <= tol_mm
        threshold = f"{nominal:.1f} \u00b1 {tol_mm:.2f} mm"
        note = (f"depth = {float(depth):.3f} mm "
                f"(nominal {nominal:.1f} @ {self.frequency_kHz:g} kHz, "
                f"tol \u00b1{crit.focused_tol_pct:g}%)")
        if ROW["focused_depth_mm"] in self.report.rows:
            self.report.grade_row(ROW["focused_depth_mm"], passed=passed,
                                  threshold=threshold, note=note)
        logger.info("[grade] Peak depth \u2192 %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    # ------------------------------------------------------------------
    # Static (data-independent) graders
    # ------------------------------------------------------------------
    # These grade info already collected during ``collect_test_info`` /
    # ``calibrate_depth_plane_wave`` / ``run_beam_scans`` /
    # ``measure_waveform_at_peak``; each is called inline from the
    # producing method so verdicts land in the log next to the raw
    # measurement.

    def _grade_firmware(self) -> Optional[bool]:
        """Grade B.4 (TXM firmware) and C.3 (console firmware).

        Empty version strings on either side skip that specific
        check (empty ``min_*_version`` disables the criterion; an
        empty *reported* version fails it so a mis-connected device
        can't sneak through). Returns the combined AND of the two
        sub-checks, or ``None`` if collect_test_info hasn't run yet.
        """
        info = self.report.device_info
        if info is None:
            return None
        crit = self.criteria.firmware
        results: list[bool] = []
        self._outdated_firmware: list[tuple[str, str, str]] = []
        for row_key, reported, minimum, label in (
            (ROW["txm_fw_version"],     info.txm_fw_version,
             crit.min_txm_version,     "TXM firmware"),
            (ROW["console_fw_version"], info.console_fw_version,
             crit.min_console_version, "Console firmware"),
        ):
            if not minimum:
                # Check disabled - leave row NA.
                logger.info("[grade] %s \u2192 SKIP (no minimum set)", label)
                continue
            ok = _fw_version_ge(reported, minimum)
            note = f"reported={reported or 'n/a'!s}, minimum={minimum}"
            threshold = f">= {minimum}"
            if row_key in self.report.rows:
                self.report.grade_row(row_key, passed=ok,
                                      threshold=threshold, note=note)
            logger.info("[grade] %s \u2192 %s (%s)",
                        label, "PASS" if ok else "FAIL", note)
            if not ok:
                self._outdated_firmware.append((label, reported, minimum))
            results.append(ok)
        return all(results) if results else None

    def _grade_calibration_dates(self) -> Optional[bool]:
        """Grade A.7 (hydrophone) and A.11 (picoscope) cal dates.

        Ages older than ``criteria.calibration.max_age_years`` fail.
        Unparseable / empty dates are logged as SKIP (row stays NA)
        so we don't punish a bring-up run whose stub metadata lacks
        a date. Returns the AND of the parseable sub-checks, or
        ``None`` if collect_test_info hasn't run yet.
        """
        info = self.report.device_info
        if info is None:
            return None
        max_years = float(self.criteria.calibration.max_age_years)
        today = datetime.date.today()
        results: list[bool] = []
        for row_key, raw, label in (
            (ROW["hydrophone_cal_date"], info.hydrophone_cal_date,
             "Hydrophone cal date"),
            (ROW["picoscope_cal_date"],  info.picoscope_cal_date,
             "PicoScope cal date"),
        ):
            parsed = _parse_cal_date(raw)
            if parsed is None:
                logger.info("[grade] %s \u2192 SKIP (unparseable %r)",
                            label, raw)
                continue
            age_years = (today - parsed).days / 365.25
            ok = age_years <= max_years
            note = (f"cal={parsed.isoformat()}, "
                    f"age={age_years:.2f} y (max {max_years:g} y)")
            threshold = f"age <= {max_years:g} y"
            if row_key in self.report.rows:
                self.report.grade_row(row_key, passed=ok,
                                      threshold=threshold, note=note)
            logger.info("[grade] %s \u2192 %s (%s)",
                        label, "PASS" if ok else "FAIL", note)
            results.append(ok)
        return all(results) if results else None

    def _grade_hydrophone_depth(self) -> Optional[bool]:
        """Grade D.3 (plane-wave hydrophone depth) against LUT nominal.

        Uses ``criteria.peak_depth.nominal_for(freq)`` and the
        absolute ``hydrophone_tol_mm``. Returns the boolean verdict
        (or ``None`` if plane-wave depth calibration hasn't landed
        yet)."""
        row = self.report.rows.get(ROW["plane_wave_depth_mm"])
        fallback = getattr(self, "_depth_fallback", None)
        crit = self.criteria.peak_depth
        nominal = float(crit.nominal_for(self.frequency_kHz))
        tol_mm = float(crit.hydrophone_tol_mm)
        threshold = f"{nominal:.1f} \u00b1 {tol_mm:.2f} mm"
        if row is None or row.value is None:
            if fallback is None:
                return None
            # The calibration produced no depth: record the failure.
            if row is None:
                self.report.set_row(ROW["plane_wave_depth_mm"],
                                    "Plane-Wave Hydrophone Depth", None,
                                    unit="mm")
            note = (f"{fallback[0]}; continued at nominal "
                    f"{fallback[1]:.1f} mm")
            self.report.grade_row(ROW["plane_wave_depth_mm"], passed=False,
                                  threshold=threshold, note=note)
            logger.info("[grade] Hydrophone depth \u2192 FAIL (%s)", note)
            return False
        depth = float(row.value)
        passed = abs(depth - nominal) <= tol_mm
        note = (f"depth = {depth:.3f} mm (nominal {nominal:.1f} @ "
                f"{self.frequency_kHz:g} kHz)")
        dc = self.report.depth_cal_plane_wave or {}
        if dc.get("match_correlation") is not None:
            note += (f"; matched filter, r = {float(dc['match_correlation']):.3f}")
            if dc.get("onset_distance_mm") is not None:
                note += f"; onset pick {float(dc['onset_distance_mm']):.2f} mm"
        focused_reason = getattr(self, "_depth_focused_reason", None)
        if focused_reason is not None:
            note += (f"; from a pulse focused at {nominal:g} mm - plane wave "
                     f"not detected: {focused_reason}")
        if fallback is not None:
            passed = False
            note += f"; continued at nominal {fallback[1]:.1f} mm"
        self.report.grade_row(ROW["plane_wave_depth_mm"], passed=passed,
                              threshold=threshold, note=note)
        # In range, but only via the focused fallback: a warning, not a
        # failure (the plane wave is weak; the depth itself is fine).
        if passed and focused_reason is not None:
            self.report.rows[ROW["plane_wave_depth_mm"]].status = "WARN"
        logger.info("[grade] Hydrophone depth \u2192 %s (%s)",
                    self.report.rows[ROW["plane_wave_depth_mm"]].status, note)
        return passed

    def _grade_1d_peak_offset(self, *, scan_key: str, axis: str,
                               row_key: str, label: str,
                               limits_mm: Optional[tuple[float, float]] = None,
                               reference: str = "2-D peak") -> Optional[bool]:
        """Grade the D.8 / D.10 / D.12 rows (1-D lateral / elevation / axial peak offset).

        ``scan_key`` is the :attr:`TestReport.scans` key
        (``"lateral_1d"`` or ``"elevation_1d"``). ``axis`` is
        ``"x"`` or ``"y"`` and selects which component of the
        ``(x, y)`` peak located by :meth:`find_peak_xy` we compare
        against. The 1-D scan is stored with coordinates relative
        to the 2-D peak (``absolute=False``), so the reference is
        zero and the offset is simply the argmax coordinate of the
        1-D sweep's PNP (the same quantity plotted in the report)."""
        scan = self.report.scans.get(scan_key)
        if scan is None:
            return None
        try:
            coord_arr, _pnp, idx = _1d_scan_pnp_peak(scan)
            peak_coord = float(coord_arr[idx])
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not extract 1-D peak from %s: %s",
                           scan_key, e)
            return None
        # 1-D scans are ``absolute=False`` so the coordinate origin
        # is the 2-D peak. The offset is therefore the peak coord
        # itself.
        offset_mm = float(peak_coord)
        if limits_mm is None:
            max_mm = self.criteria.peak_offset.max_1d_axis_mm_for(self.frequency_kHz)
            lo, hi = -max_mm, max_mm
            threshold = f"|{axis}| \u2264 {max_mm} mm"
        else:
            lo, hi = float(limits_mm[0]), float(limits_mm[1])
            threshold = f"{lo:+g} \u2264 \u0394{axis} \u2264 {hi:+g} mm"
        passed = lo <= offset_mm <= hi
        note = f"1-D peak {axis} = {offset_mm:+.3f} mm from {reference}"
        # The row was created by ``run_beam_scans`` right after the
        # scan completed; grade it in-place.
        if row_key in self.report.rows:
            self.report.grade_row(row_key, passed=passed,
                                  threshold=threshold, note=note)
        logger.info("[grade] %s peak offset \u2192 %s (%s)",
                    label, "PASS" if passed else "FAIL", note)
        return passed

    def _grade_lateral_peak_offset(self) -> Optional[bool]:
        return self._grade_1d_peak_offset(
            scan_key="lateral_1d", axis="x",
            row_key=ROW["lateral_peak_offset_mm"], label="Lateral",
        )

    def _grade_elevation_peak_offset(self) -> Optional[bool]:
        return self._grade_1d_peak_offset(
            scan_key="elevation_1d", axis="y",
            row_key=ROW["elevation_peak_offset_mm"], label="Elevation",
        )

    def _grade_axial_peak_offset(self) -> Optional[bool]:
        """Grade D.12 on the shape of the 1-D axial profile.

        Three checks (thresholds in ``criteria.axial_profile``; see
        :class:`~openlifu_verification.acceptance.AxialProfile`): the
        profile at 0 is at least ``min_rel_at_zero`` of its maximum;
        the profile near -12 mm is
        below its level at 0 (not the shallow-focus state); and no
        step between adjacent points (the field changed state during
        the scan). The row's value is the plateau centre."""
        scan = self.report.scans.get("axial_1d")
        if scan is None:
            return None
        try:
            zs, pnp, _ = _1d_scan_pnp_peak(scan)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not extract the axial profile: %s", e)
            return None
        ap = self.criteria.axial_profile
        m = analyze_axial_profile(zs, pnp, plateau_frac=ap.plateau_frac,
                                  probe_mm=ap.shallow_probe_mm)
        self.report.axial_profile = m
        rel0 = m["rel_at_zero"]
        pos_ok = rel0 is not None and rel0 >= float(ap.min_rel_at_zero)
        ratio = m["shallow_ratio"]
        shape_ok = ratio is None or ratio < float(ap.shallow_ratio_max)
        step_ok = m["step_frac"] <= float(ap.max_step_frac)
        passed = pos_ok and shape_ok and step_ok
        pct = int(round(100 * ap.plateau_frac))
        probe = f"P({ap.shallow_probe_mm:+g})/P(0)"
        threshold = (f"P(0) ≥ {100 * ap.min_rel_at_zero:g}% of max; "
                     f"{probe} < {ap.shallow_ratio_max:g}; "
                     f"no step > {100 * ap.max_step_frac:g}%")
        parts = ["P(0) not scanned" if rel0 is None
                 else f"P(0) = {100 * rel0:.0f}% of max",
                 f"{pct}% plateau centre {m['center_mm']:+.1f} mm "
                 f"({m['plateau_mm'][0]:+g} to {m['plateau_mm'][1]:+g}; "
                 f"highest point {m['argmax_mm']:+g})"]
        parts.append("" if ratio is None else f"{probe} = {ratio:.2f}")
        parts.append(f"largest step {100 * m['step_frac']:.0f}%"
                     + ("" if m["step_at_mm"] is None
                        else f" at {m['step_at_mm']:+.1f} mm"))
        why = []
        if not pos_ok:
            why.append("focus too far from the hydrophone depth"
                       if rel0 is not None else "scan doesn't reach Δz = 0")
        if not shape_ok:
            why.append("profile falls through 0: shallow-focus tank state")
        if not step_ok:
            why.append("abrupt step: the field changed during the scan")
        note = "; ".join(p for p in parts if p)
        if why:
            note += ". FAIL: " + "; ".join(why)
        key = ROW["axial_peak_offset_mm"]
        if key in self.report.rows:
            self.report.rows[key].value = float(m["center_mm"])
            self.report.grade_row(key, passed=passed, threshold=threshold,
                                  note=note)
        logger.info("[grade] Axial peak offset → %s (%s)",
                    "PASS" if passed else "FAIL", note)
        return passed

    def grade(self) -> dict:
        """Aggregate the per-section verdicts into an overall PASS/FAIL.

        Each section is graded eagerly by its own ``_grade_*`` helper
        as soon as the underlying data is available (PNP,
        frequency deviation, voltage linearity), so this method is a
        thin aggregator. It also runs the couple of checks that
        don't have a natural attachment point in a measurement
        method (currently: peak offset).
        """
        summary: dict[str, Optional[bool]] = {}
        summary["firmware"] = self._grade_firmware()
        summary["calibration_dates"] = self._grade_calibration_dates()
        summary["hydrophone_depth"] = self._grade_hydrophone_depth()
        summary["peak_offset"] = self._grade_peak_offset()
        summary["peak_xy"] = self._grade_peak_xy()
        summary["lateral_peak_offset"] = self._grade_lateral_peak_offset()
        summary["elevation_peak_offset"] = self._grade_elevation_peak_offset()
        summary["axial_peak_offset"] = self._grade_axial_peak_offset()
        summary["pnp_at_peak"] = self._grade_pnp_at_peak()
        summary["peak_depth"] = self._grade_peak_depth()
        summary["freq_response"] = self._grade_freq_response()
        summary["voltage_linearity"] = self._grade_voltage_linearity()
        summary["tank_state"] = self._grade_tank_state()
        if summary["tank_state"] is None:
            logger.info("[grade] Tank state → SKIP (no plane-wave match "
                        "for %g kHz)", self.frequency_kHz)
        summary["hv_readback"] = self._grade_hv_readback()
        if summary["hv_readback"] is None:
            logger.info("[grade] HV readback → SKIP (no readings)")

        # Overall pass = all non-None entries pass.
        booleans = [v for v in summary.values() if v is not None]
        self.report.overall_pass = all(booleans) if booleans else False
        logger.info("Overall verdict: %s (%s)",
                    "PASS" if self.report.overall_pass else "FAIL",
                    ", ".join(f"{k}={v}" for k, v in summary.items()))
        return summary

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------
    def _check_abort(self) -> None:
        """Raise :class:`RunAborted` if the run's abort event is set."""
        if self._abort_event is not None and self._abort_event.is_set():
            logger.warning("Abort requested; stopping characterization.")
            raise RunAborted("Characterization aborted by operator.")

    def _failed_rows(self, row_ids: list[str], problem: str) -> Optional[str]:
        """``"<problem>: <why>"`` if any row in ``row_ids`` didn't pass,
        else ``None``."""
        failed = [self.report.rows.get(r) for r in row_ids
                  if getattr(self.report.rows.get(r), "status", None)
                  not in ("PASS", "WARN")]
        if not failed:
            return None
        details = "; ".join(
            f"{row.note} (allowed {row.threshold})" if row is not None
            else "not measured" for row in failed)
        return f"{problem}: {details}"

    def _require_pass(self, row_ids: list[str], problem: str) -> None:
        """Raise :class:`RunHalted` unless every row in ``row_ids`` passed."""
        message = self._failed_rows(row_ids, problem)
        if message is None:
            return
        logger.error("%s. Stopping the run.", message)
        raise RunHalted(f"{message}.")

    def _ask_to_continue(self, failure: SetupFailure,
                         ask: SetupFailureHandler) -> None:
        """Ask ``ask`` about ``failure``; raise
        :class:`OperatorStoppedRun` unless it says to continue."""
        logger.error("%s.", failure.problem)
        if not ask(failure):
            logger.warning("Run stopped by the operator (%s); no report "
                           "written.", failure.title.lower())
            raise OperatorStoppedRun(
                f"Stopped by the operator: {failure.title.lower()}.")
        logger.warning("Continuing at %s for diagnosis; the %s is graded "
                       "FAIL.", failure.fallback, failure.graded)

    def _continue_after_depth_failure(self, problem: str,
                                      ask: SetupFailureHandler) -> None:
        """Ask whether to go on after a failed / out-of-range depth
        calibration; if so, put the hydrophone at the nominal depth and
        grade D.3 FAIL, else raise :class:`OperatorStoppedRun`."""
        nominal = float(self.criteria.peak_depth.nominal_for(self.frequency_kHz))
        self._ask_to_continue(SetupFailure(
            step="depth", title="Hydrophone depth calibration failed",
            problem=problem, fallback=f"the nominal depth of {nominal:.1f} mm",
            continue_label=f"Continue at {nominal:g} mm",
            graded="hydrophone depth"), ask)
        self._depth_fallback = (problem, nominal)
        self.ver.hydrophone_position[2] = nominal
        self._grade_hydrophone_depth()
        # A failed calibration may leave the plane-wave pulse armed;
        # re-arm the acceptance pulse and steer to the nominal depth.
        self._apply_baseline_pulse()

    def _continue_after_peak_failure(self, problem: str,
                                     ask: SetupFailureHandler, *,
                                     measured: bool) -> None:
        """Ask whether to go on after a failed / off-center peak
        search, and if so grade the peak position FAIL, else raise
        :class:`OperatorStoppedRun`.

        ``measured``: the search found a peak, just out of bounds. The
        run then continues at that peak (``find_peak_xy`` already moved
        the hydrophone there), so the beam scans show the real beam.
        Otherwise it continues at the nominal focus (x = y = 0)."""
        if measured:
            x, y = (float(v) for v in self.report.peak_xy_mm)
            fallback = f"the peak it found (x = {x:.2f} mm, y = {y:.2f} mm)"
            label = "Continue at found peak"
        else:
            fallback = "the nominal focus (x = 0, y = 0)"
            label = "Continue at center"
        self._ask_to_continue(SetupFailure(
            step="peak", title="Peak search failed", problem=problem,
            fallback=fallback, continue_label=label, graded="peak position"),
            ask)
        self._peak_fallback = (problem, measured)
        if not measured:
            self.ver.hydrophone_position[0] = 0.0
            self.ver.hydrophone_position[1] = 0.0
        self._grade_peak_offset()
        self._grade_peak_xy()
        self._apply_baseline_pulse()  # re-steer to where the run continues

    def run(self, *,
            skip_2d: bool = False,
            skip_frequency: bool = False,
            skip_voltage: bool = False,
            abort_event: Optional[threading.Event] = None,
            on_setup_failure: Optional[SetupFailureHandler] = None,
            ) -> TestReport:
        """Run every phase in order and grade.

        If ``abort_event`` is given, it is checked between phases and
        handed to the tank (``ver.abort_event``), so a sweep or capture
        in progress stops before its next pulse and a rapid-block wait
        returns at once; :class:`RunAborted` is then raised. HV is
        switched off by the tank's ``__exit__`` as the caller unwinds.

        Raises :class:`FirmwareOutOfDate` (before any measurement) if
        the TXM or console firmware is older than the acceptance
        minimum. Raises :class:`RunHalted` if the connected console's
        hardware ID doesn't match ``expected_console_hwid``.

        If the plane-wave depth calibration or the peak search fails or
        is out of tolerance, every later measurement depends on it, so
        ``on_setup_failure`` is asked (with a :class:`SetupFailure`)
        whether to go on. ``True`` continues with the hydrophone at the
        nominal depth / focus and that step graded FAIL, so the rest of
        the measurements are still recorded for diagnosis; ``False``
        raises :class:`OperatorStoppedRun`. Without a handler the run
        halts (:class:`RunHalted`).
        """
        self._abort_event = abort_event
        prev_tank_event = getattr(self.ver, "abort_event", None)
        self.ver.abort_event = abort_event
        try:
            return self._run_phases(skip_2d=skip_2d,
                                    skip_frequency=skip_frequency,
                                    skip_voltage=skip_voltage,
                                    on_setup_failure=on_setup_failure)
        except ScanAborted as e:
            raise RunAborted("Characterization aborted by operator.") from e
        finally:
            self.ver.abort_event = prev_tank_event

    def _run_phases(self, *, skip_2d: bool, skip_frequency: bool,
                    skip_voltage: bool,
                    on_setup_failure: Optional[SetupFailureHandler],
                    ) -> TestReport:
        """Body of :meth:`run` (see there)."""
        self._check_abort()
        info = self.collect_test_info()
        # Older firmware can't run the test: stop before measuring.
        if self._grade_firmware() is False:
            err = FirmwareOutOfDate(self._outdated_firmware)
            logger.error("%s Stopping the run.", str(err).replace("\n", " "))
            raise err
        expected = self.expected_console_hwid
        if expected and expected not in (info.console_hwid,
                                         info.console_hwid_hex):
            # Consoles registered from older reports hold the legacy
            # 6-byte base58 form: accept it, but ask for the full ID.
            from openlifu_sdk.util.hwid import encode_hwid
            try:
                legacy = encode_hwid(bytes.fromhex(info.console_hwid_hex),
                                     base58=True, legacy_6byte=True)
            except ValueError:
                legacy = ""
            if expected == legacy:
                logger.warning(
                    "Console %s is registered with the legacy 6-byte "
                    "hardware ID %s; re-register it with the full ID %s.",
                    self.prefs.console_sn, expected, info.console_hwid)
            else:
                msg = (f"Connected console hardware ID "
                       f"{info.console_hwid or '(unreadable)'} does not "
                       f"match {expected}, recorded for console "
                       f"{self.prefs.console_sn}")
                logger.error("%s. Stopping the run.", msg)
                raise RunHalted(msg + ".")
        self._check_abort()
        # Refine hydrophone depth via plane-wave arrival BEFORE the
        # peak search so find_peak fires focused pulses at the true
        # array-to-hydrophone distance rather than the operator's
        # rough initial estimate.
        self._depth_fallback = None
        self._depth_focused_reason = None
        self._peak_fallback = None
        failure = None
        try:
            self.calibrate_depth_plane_wave()
        except PlaneWaveShapeMismatch as e:
            # A distorted plane wave is a tank problem (hydrophone tip /
            # array face), not a weak signal: a focused retry would just
            # measure the same bad state. Keep the trace for the report
            # and stop.
            self._record_plane_wave_mismatch(e)
            failure = (f"Plane-wave depth calibration failed: {e}", e)
        except DepthNotFound as e:
            # Weak plane wave: retry with a pulse focused at the nominal
            # depth, whose signal at the hydrophone is far stronger.
            reason = str(e).rstrip(".")
            nominal = float(self.criteria.peak_depth.nominal_for(self.frequency_kHz))
            logger.warning("Plane-wave depth calibration: %s. Retrying with a "
                           "pulse focused at %g mm.", reason, nominal)
            try:
                self.calibrate_depth_plane_wave(focused_fallback_reason=reason)
            except Exception as e2:  # noqa: BLE001 - surfaced to operator
                logger.exception("Focused-pulse depth calibration failed")
                failure = (f"Hydrophone depth calibration failed: the plane "
                           f"wave and a pulse focused at {nominal:g} mm both "
                           f"failed to detect the hydrophone ({e2})", e2)
        except Exception as e:  # noqa: BLE001 - surfaced to operator
            logger.exception("Plane-wave depth calibration failed")
            failure = (f"Plane-wave depth calibration failed: {e}", e)
        if failure is not None:
            problem, exc = failure
            if on_setup_failure is None:
                raise RunHalted(problem) from exc
            self._continue_after_depth_failure(problem, on_setup_failure)
        else:
            if on_setup_failure is None:
                self._require_pass([ROW["plane_wave_depth_mm"]],
                                   "Hydrophone depth is out of range")
            else:
                problem = self._failed_rows([ROW["plane_wave_depth_mm"]],
                                            "Hydrophone depth is out of range")
                if problem is not None:
                    self._continue_after_depth_failure(problem,
                                                       on_setup_failure)
        self._check_abort()
        # Wipe any XY drift from a prior calibration / leftover run
        # so the peak search is guaranteed to start from a known,
        # transducer-centered reference. Axial (z) is left intact
        # because it now encodes the freshly-measured focus depth.
        self.ver.hydrophone_position[0] = 0.0
        self.ver.hydrophone_position[1] = 0.0
        logger.info("Running fresh find_peak from (x=0, y=0, z=%.2f mm).",
                    float(self.ver.hydrophone_position[2]))
        peak_rows = [ROW["peak_x_mm"], ROW["peak_y_mm"]]
        try:
            self.find_peak_xy(x0=0.0, y0=0.0)
        except Exception as e:  # noqa: BLE001 - surfaced to operator
            logger.exception("Peak search failed")
            problem = f"Peak search (find_peak) failed: {e}"
            if on_setup_failure is None:
                raise RunHalted(problem) from e
            self._continue_after_peak_failure(problem, on_setup_failure,
                                              measured=False)
        else:
            if on_setup_failure is None:
                self._require_pass(peak_rows,
                                   "Hydrophone is not centered on the focus")
            else:
                problem = self._failed_rows(
                    peak_rows, "Hydrophone is not centered on the focus")
                if problem is not None:
                    self._continue_after_peak_failure(
                        problem, on_setup_failure, measured=True)
        self._check_abort()
        self._read_hv("after peak search")
        if not skip_2d:
            self.run_beam_scans()
            self._check_abort()
        else:
            logger.info("Skipping beam scans (--skip-2d).")
        # The tank state can change mid-run: re-check the plane wave
        # before the graded pressure measurements and at the end.
        self.check_tank_state("before D14 pressure")
        self._check_abort()
        self._read_hv("before D14 pressure")
        self.measure_waveform_at_peak()
        self._read_hv("after D14 pressure")
        self._check_abort()
        if not skip_frequency:
            self._read_hv("before frequency sweep")
            self.sweep_frequency()
            self._read_hv("after frequency sweep")
            self._check_abort()
        else:
            logger.info("Skipping frequency sweep.")
        if not skip_voltage:
            self.sweep_voltage()
            self._check_abort()
        else:
            logger.info("Skipping voltage sweep.")
        self.check_tank_state("end of run")
        self._check_abort()
        self.grade()
        self.report.finished_at = datetime.datetime.now().isoformat(timespec="seconds")
        return self.report
