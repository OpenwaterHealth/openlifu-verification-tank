"""Acceptance criteria for the TXM characterization report.

Loaded from an editable JSON file (default: ``acceptance.json`` in
the repo root). Each threshold is applied by
:class:`Characterization` after the corresponding phase; the results
are collected as PASS / FAIL / NA per report row.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Nominal drive frequencies (kHz) of the supported TXM modules. Every
#: frequency-dependent setting must have an explicit entry for each.
SUPPORTED_FREQUENCIES_KHZ: tuple[float, ...] = (155.0, 400.0)


def _freq_key(freq_kHz) -> str:
    """JSON key for a frequency (``155.0`` / ``"155"`` -> ``"155"``)."""
    return str(int(round(float(freq_kHz))))


def _require_all_freqs(table: dict, name: str) -> dict[str, float]:
    """Normalize ``table`` keys and require every supported frequency."""
    norm = {_freq_key(k): float(v) for k, v in dict(table).items()}
    missing = [_freq_key(f) for f in SUPPORTED_FREQUENCIES_KHZ
               if _freq_key(f) not in norm]
    if missing:
        raise ValueError(
            f"{name} has no entry for {', '.join(missing)} kHz; every "
            f"frequency-dependent criterion needs a value for each "
            f"supported frequency "
            f"({', '.join(_freq_key(f) for f in SUPPORTED_FREQUENCIES_KHZ)} kHz)"
        )
    return norm


def _lookup_freq(table: dict, freq_kHz: float, name: str) -> float:
    """Strict per-frequency lookup with a clear error."""
    key = _freq_key(freq_kHz)
    if key not in table:
        raise KeyError(f"{name} has no entry for {key} kHz "
                       f"(have: {', '.join(sorted(table))})")
    return float(table[key])


def _filtered(cls, data: dict) -> Any:
    """Instantiate ``cls`` from ``data``, silently dropping unknown
    keys so a JSON file written by a previous version of the schema
    still loads.

    Warns per dropped key so operators notice when their edits
    aren't being applied because they targeted a renamed field."""
    if not data:
        return cls()
    known = {f.name for f in fields(cls)}
    kwargs = {}
    for k, v in data.items():
        if k in known:
            kwargs[k] = v
        else:
            logger.warning(
                "Ignoring unknown %s field %r "
                "(likely a renamed key from an older acceptance.json)",
                cls.__name__, k,
            )
    return cls(**kwargs)


def _peak_depth_from_dict(data: dict) -> "PeakDepth":
    """Load :class:`PeakDepth` with backward-compat for the pre-LUT
    schema where the sole nominal depth was ``nominal_mm`` and the
    tolerance was ``tol_pct``.

    Old shape (single-freq):
        ``{"nominal_mm": 50.0, "tol_pct": 5.0}``

    New shape (per-freq LUT):
        ``{"nominal_by_freq_kHz": {"155": 50.0, "400": 50.0},
           "hydrophone_tol_mm": 2.0,
           "focused_tol_pct": 5.0}``

    A legacy single depth (``nominal_mm`` or ``default_nominal_mm``)
    is applied to every supported frequency when no LUT is given.
    """
    data = dict(data or {})
    # Retired: graded the commanded focus against the depth it was seeded from.
    data.pop("peak_z_focus_tol_pct", None)
    # Migrate legacy keys in place so the filter step below picks them
    # up as their new names.
    legacy = [data.pop(k) for k in ("default_nominal_mm", "nominal_mm")
              if k in data]
    if legacy:
        if "nominal_by_freq_kHz" in data:
            logger.warning("peak_depth: ignoring legacy single nominal depth "
                           "%r; nominal_by_freq_kHz is set", legacy[0])
        else:
            data["nominal_by_freq_kHz"] = {
                _freq_key(f): float(legacy[0]) for f in SUPPORTED_FREQUENCIES_KHZ}
    if "tol_pct" in data and "focused_tol_pct" not in data:
        data["focused_tol_pct"] = data.pop("tol_pct")
    else:
        data.pop("tol_pct", None)
    return _filtered(PeakDepth, data)


@dataclass
class PeakOffset:
    """Max allowed distance from the nominal focal center (mm).

    ``max_mm`` bounds the Euclidean distance ``|(x, y)|`` and is
    reported log-only. ``max_axis_mm_by_freq_kHz`` bounds each axis
    independently (``|x|`` and ``|y|``), per frequency, and is what
    grades the D.5 / D.6 Hydrophone X/Y Position report rows. The
    155 kHz focus is about 2.6x wider than the 400 kHz one, so it
    gets a proportionally wider limit (2 mm vs 1 mm).

    ``max_1d_axis_mm_by_freq_kHz`` is the max separation (per
    frequency, kHz -> mm) between the peak of a 1-D lateral (x) or
    elevation (y) scan and the peak located by the 2-D scan. Grades
    the D-section rows inserted right after the 1-D lateral /
    elevation figures.

    The 1-D axial scan (D.12) is graded by :class:`AxialProfile`.
    """
    max_mm: float = 3.0
    max_axis_mm_by_freq_kHz: dict[str, float] = field(default_factory=lambda: {
        "155": 2.0,
        "400": 1.0,
    })
    max_1d_axis_mm_by_freq_kHz: dict[str, float] = field(default_factory=lambda: {
        "155": 1.0,
        "400": 0.5,
    })

    def __post_init__(self):
        self.max_axis_mm_by_freq_kHz = _require_all_freqs(
            self.max_axis_mm_by_freq_kHz, "peak_offset.max_axis_mm_by_freq_kHz")
        self.max_1d_axis_mm_by_freq_kHz = _require_all_freqs(
            self.max_1d_axis_mm_by_freq_kHz,
            "peak_offset.max_1d_axis_mm_by_freq_kHz")

    def max_axis_mm_for(self, freq_kHz: float) -> float:
        """D.5 / D.6 per-axis peak-position limit (mm) for ``freq_kHz``."""
        return _lookup_freq(self.max_axis_mm_by_freq_kHz, freq_kHz,
                            "peak_offset.max_axis_mm_by_freq_kHz")

    def max_1d_axis_mm_for(self, freq_kHz: float) -> float:
        """1-D peak-offset limit (mm) for ``freq_kHz``."""
        return _lookup_freq(self.max_1d_axis_mm_by_freq_kHz, freq_kHz,
                            "peak_offset.max_1d_axis_mm_by_freq_kHz")


def _peak_offset_from_dict(data: dict) -> "PeakOffset":
    """Load :class:`PeakOffset`, dropping the retired single
    ``max_axis_mm`` (now ``max_axis_mm_by_freq_kHz``) and
    ``axial_1d_window_mm`` (now ``axial_profile.min_rel_at_zero``)."""
    data = dict(data or {})
    if "max_axis_mm" in data:
        logger.info("peak_offset: ignoring retired max_axis_mm=%r; the "
                    "per-frequency max_axis_mm_by_freq_kHz applies",
                    data.pop("max_axis_mm"))
    if "axial_1d_window_mm" in data:
        logger.info("peak_offset: ignoring retired axial_1d_window_mm=%r; "
                    "D.12 position is graded by axial_profile.min_rel_at_zero",
                    data.pop("axial_1d_window_mm"))
    return _filtered(PeakOffset, data)


@dataclass
class AxialProfile:
    """Shape checks on the 1-D axial scan (graded on D.12).

    The axial profile is flat-topped, so its single highest point
    wanders with noise. Three checks replace "argmax in a window":

    * **Position**: focusing at the hydrophone (dz = 0) must give at
      least ``min_rel_at_zero`` of the profile's maximum, both after a
      3-point median filter that removes single-point dropouts and
      spikes. This replaced "plateau centre within -5..+10 mm": the
      plateau runs off the deep end of the +/-20 mm scan in every
      normal 155 kHz run and a quarter of 400 kHz runs, so its centre
      followed the scan range, and a normal deep-focusing 400 kHz unit
      (WLM44QA0053, centre +9) was 1 mm from failing. Normal units
      give 0.95-1.00 at both frequencies; at 0.85 the 400 kHz profile
      can sit 4-7 mm deeper than seen before it fails, 155 kHz about
      15 mm. The plateau (``plateau_frac``) and its centre are still
      reported and drawn.
    * **Shallow focus**: the mean PNP within +/-1 mm of
      ``shallow_probe_mm`` over the mean within +/-1 mm of 0 must stay
      below ``shallow_ratio_max``. A normal focus is still rising at
      -12 mm (R&R and passing PVT units: 0.91-0.99 at 155 kHz,
      0.63-0.72 at 400 kHz); in the shallow-focus tank state the
      profile falls through 0 instead (1.04-1.21).
    * **Stability**: no step between adjacent points larger than
      ``max_step_frac`` of the profile maximum, beyond the local slope.
      A step means the field changed state part-way through the scan
      (0016 day 2: 19%). Normal scans stay under 7%, except an R&R run
      with single-point glitches at the scan end (10%).
    """
    min_rel_at_zero: float = 0.85
    plateau_frac: float = 0.90
    shallow_probe_mm: float = -12.0
    shallow_ratio_max: float = 1.00
    max_step_frac: float = 0.12


@dataclass
class TankState:
    """Plane-wave tank-state checks and HV rail readback.

    The plane-wave pulse is re-fired at checkpoints during the run and
    matched against the frequency's template (its own
    ``min_correlation`` is the gate). ``hv_max_error_V`` bounds the
    difference between the console's measured HV and the programmed
    rail at every readback.
    """
    hv_max_error_V: float = 2.0


@dataclass
class PeakDepth:
    """Focused-arrival axial depth at the located peak, per nominal frequency.

    Both the plane-wave-derived hydrophone depth (D.3) and the
    focused-arrival hydrophone depth (D.14) are graded against
    ``nominal_by_freq_kHz`` for the current drive frequency. D.3
    uses the absolute-tolerance form (``hydrophone_tol_mm``) so
    small nominal shifts don't require re-tuning a percentage; D.14
    uses the percentage form (``focused_tol_pct``) so tighter
    depths automatically get tighter windows.
    """
    # LUT: frequency (kHz) -> nominal hydrophone depth (mm).
    nominal_by_freq_kHz: dict[str, float] = field(default_factory=lambda: {
        "155": 50.0,
        "400": 50.0,
    })
    hydrophone_tol_mm: float = 2.0
    focused_tol_pct: float = 5.0

    def __post_init__(self):
        self.nominal_by_freq_kHz = _require_all_freqs(
            self.nominal_by_freq_kHz, "peak_depth.nominal_by_freq_kHz")

    def nominal_for(self, freq_kHz: float) -> float:
        """Nominal hydrophone depth (mm) for ``freq_kHz``."""
        return _lookup_freq(self.nominal_by_freq_kHz, freq_kHz,
                            "peak_depth.nominal_by_freq_kHz")


@dataclass
class PnpAtPeak:
    """Minimum focused PNP (MPa) at the empirical peak, specified at
    ``reference_voltage_V`` (HV rail, +/-) and keyed by nominal freq
    (kHz). The PNP is measured at the reference voltage; a capture at
    any other voltage is graded against the threshold scaled by
    ``voltage / reference_voltage_V``."""
    reference_voltage_V: float = 50.0
    min_MPa_by_freq_kHz: dict[str, float] = field(default_factory=lambda: {
        "155": 0.41,
        "400": 0.66,
    })

    def __post_init__(self):
        self.min_MPa_by_freq_kHz = _require_all_freqs(
            self.min_MPa_by_freq_kHz, "pnp_at_peak.min_MPa_by_freq_kHz")


@dataclass
class FreqResponse:
    """Deviation of the nominal-frequency PNP from the peak PNP in the
    frequency sweep, expressed as a percentage of the peak, keyed by
    nominal freq (kHz)."""
    max_deviation_pct_by_freq_kHz: dict[str, float] = field(default_factory=lambda: {
        "155": 40.0,
        "400": 15.0,
    })

    def __post_init__(self):
        self.max_deviation_pct_by_freq_kHz = _require_all_freqs(
            self.max_deviation_pct_by_freq_kHz,
            "freq_response.max_deviation_pct_by_freq_kHz")

    def max_deviation_pct_for(self, freq_kHz: float) -> float:
        """Max nominal-vs-peak PNP deviation (%) for ``freq_kHz``."""
        return _lookup_freq(self.max_deviation_pct_by_freq_kHz, freq_kHz,
                            "freq_response.max_deviation_pct_by_freq_kHz")


@dataclass
class VoltageLinearity:
    """Linear-fit quality across the voltage sweep."""
    r2_min: float = 0.99


@dataclass
class Temperature:
    """TX board temperature during scans."""
    max_C: float = 35.0


@dataclass
class Firmware:
    """Minimum firmware versions (dotted semver strings, e.g. ``"1.2.4"``).

    Empty strings disable the check for that device -- useful during
    bring-up when a device may report ``""`` for its firmware
    version. Version comparison uses tuple-of-ints ordering after
    stripping a leading ``"v"`` and ignoring build/pre-release
    suffixes.
    """
    min_txm_version: str = "2.0.8"
    min_console_version: str = "1.2.7"


@dataclass
class Calibration:
    """Age limit for factory calibration certificates.

    ``max_age_years`` is applied identically to the hydrophone and
    picoscope calibration dates parsed out of the device metadata.
    """
    max_age_years: float = 5.0


@dataclass
class AcceptanceCriteria:
    """Complete threshold set.

    Load with :meth:`from_file`; missing / partial JSON entries fall
    back to the defaults defined on each subsection.
    """
    peak_offset: PeakOffset = field(default_factory=PeakOffset)
    axial_profile: AxialProfile = field(default_factory=AxialProfile)
    tank_state: TankState = field(default_factory=TankState)
    peak_depth: PeakDepth = field(default_factory=PeakDepth)
    pnp_at_peak: PnpAtPeak = field(default_factory=PnpAtPeak)
    freq_response: FreqResponse = field(default_factory=FreqResponse)
    voltage_linearity: VoltageLinearity = field(default_factory=VoltageLinearity)
    temperature: Temperature = field(default_factory=Temperature)
    firmware: Firmware = field(default_factory=Firmware)
    calibration: Calibration = field(default_factory=Calibration)

    @classmethod
    def from_dict(cls, data: dict) -> "AcceptanceCriteria":
        """Construct criteria from a plain dict; unknown keys ignored."""
        data = data or {}
        return cls(
            peak_offset=_peak_offset_from_dict(data.get("peak_offset", {})),
            axial_profile=_filtered(AxialProfile, data.get("axial_profile", {})),
            tank_state=_filtered(TankState, data.get("tank_state", {})),
            peak_depth=_peak_depth_from_dict(data.get("peak_depth", {})),
            pnp_at_peak=_filtered(PnpAtPeak, data.get("pnp_at_peak", {})),
            freq_response=_filtered(FreqResponse, data.get("freq_response", {})),
            voltage_linearity=_filtered(VoltageLinearity,
                                        data.get("voltage_linearity", {})),
            temperature=_filtered(Temperature, data.get("temperature", {})),
            firmware=_filtered(Firmware, data.get("firmware", {})),
            calibration=_filtered(Calibration, data.get("calibration", {})),
        )

    @classmethod
    def from_file(cls, path: Optional[Path] = None) -> "AcceptanceCriteria":
        """Load criteria from ``path``; unknown keys are ignored."""
        if path is None:
            return cls()
        path = Path(path)
        if not path.is_file():
            logger.warning(
                "acceptance file %s does not exist; using defaults", path,
            )
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def load_or_create(cls, path: Path) -> "AcceptanceCriteria":
        """Load criteria, seeding ``path`` with defaults if missing.

        On first-time run the file is written from the built-in
        defaults so the operator has an editable copy to tweak.
        """
        path = Path(path)
        if path.is_file():
            return cls.from_file(path)
        crit = cls()
        crit.save(path)
        logger.info("Seeded default acceptance criteria at %s", path)
        return crit

    def save(self, path: Path) -> Path:
        """Serialize criteria to ``path`` as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "peak_offset":      {"max_mm":        self.peak_offset.max_mm,
                                 "max_axis_mm_by_freq_kHz": dict(
                                     self.peak_offset.max_axis_mm_by_freq_kHz),
                                 "max_1d_axis_mm_by_freq_kHz": dict(
                                     self.peak_offset.max_1d_axis_mm_by_freq_kHz)},
            "axial_profile":    {"min_rel_at_zero":   self.axial_profile.min_rel_at_zero,
                                 "plateau_frac":      self.axial_profile.plateau_frac,
                                 "shallow_probe_mm":  self.axial_profile.shallow_probe_mm,
                                 "shallow_ratio_max": self.axial_profile.shallow_ratio_max,
                                 "max_step_frac":     self.axial_profile.max_step_frac},
            "tank_state":       {"hv_max_error_V": self.tank_state.hv_max_error_V},
            "peak_depth":       {"nominal_by_freq_kHz": dict(self.peak_depth.nominal_by_freq_kHz),
                                 "hydrophone_tol_mm":   self.peak_depth.hydrophone_tol_mm,
                                 "focused_tol_pct":     self.peak_depth.focused_tol_pct},
            "pnp_at_peak":      {"reference_voltage_V": self.pnp_at_peak.reference_voltage_V,
                                 "min_MPa_by_freq_kHz": dict(
                                     self.pnp_at_peak.min_MPa_by_freq_kHz)},
            "freq_response":    {"max_deviation_pct_by_freq_kHz": dict(
                                     self.freq_response.max_deviation_pct_by_freq_kHz)},
            "voltage_linearity":{"r2_min":      self.voltage_linearity.r2_min},
            "temperature":      {"max_C":       self.temperature.max_C},
            "firmware":         {"min_txm_version":     self.firmware.min_txm_version,
                                 "min_console_version": self.firmware.min_console_version},
            "calibration":      {"max_age_years": self.calibration.max_age_years},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def pnp_min_MPa_for(self, freq_kHz: float) -> float:
        """Minimum PNP (MPa) at the peak at ``pnp_at_peak.reference_voltage_V``."""
        return _lookup_freq(self.pnp_at_peak.min_MPa_by_freq_kHz, freq_kHz,
                            "pnp_at_peak.min_MPa_by_freq_kHz")
