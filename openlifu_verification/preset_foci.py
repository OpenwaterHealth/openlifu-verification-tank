"""The released diathermy preset as the array runs it: per-focus delays,
apodization and the focus positions they encode.

A preset settings file (``<name>_settings.json`` in the diathermy
application's ``preset_settings``) holds, per focus, one row of 64 delays (s)
and 64 apodization weights, in transmitter-channel order. The SDK compiles
those rows unchanged into the firmware image
(``openlifu_sdk.io.LIFUTXPresets.compile_preset`` ->
``build_solution_registers``, the same build ``txdevice.set_solution``
uses), so loading a row here with ``set_solution`` programs the array
exactly as the released preset does for that focus.

The file does not list focus positions. They are recovered by fitting each
row to geometric focusing: element ``i`` fires at ``d_i = t0 - r_i / c``
with ``r_i`` the distance from the element to the focus. For the released
preset (diathermy application ``next`` @ 942c937) the fit is exact
(0.00 ns RMS at c = 1500 m/s): a centre focus and 15 foci on a 3.35 mm
ring at z = 35.0 mm, 24 degrees apart.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

PRESET_SOS_M_S = 1500.0  # the speed of sound the preset delays were computed with (fit: exact)
BUNDLED_PRESET = Path(__file__).parent / "presets" / "diathermy_soft_tissue_settings.json"
BUNDLED_PRESET_SOURCE = ("OpenwaterHealth/openlifu-diathermy-application next @ 942c937, "
                         "preset_settings/clinical/diathermy_soft_tissue/diathermy_soft_tissue_settings.json")
_TRANSDUCER_1X = Path(__file__).parent / "setup_data_template" / "transducers" / "openlifu_1x.json"


@dataclass
class Focus:
    index: int          # 1-based, the preset's row (delay profile) number
    x_mm: float
    y_mm: float
    z_mm: float
    t0_us: float        # fitted firing-time origin (d_i = t0 - r_i / c)
    fit_rms_ns: float
    n_active: int
    d_min_us: float     # first active element fires (emission of this focus starts)
    d_max_us: float     # last active element fires

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Preset:
    path: str
    sha256: str
    data: dict
    delays_s: np.ndarray        # (n_foci, 64), channel order
    apodization: np.ndarray     # (n_foci, 64)

    @property
    def n_foci(self) -> int:
        return int(self.delays_s.shape[0])

    @property
    def voltage(self) -> float:
        return float(self.data["voltage"])

    @property
    def voltage_range(self) -> tuple[float, float]:
        lo, hi = self.data.get("voltage_range", [self.voltage, self.voltage])
        return float(lo), float(hi)

    @property
    def frequency_khz(self) -> float:
        return float(self.data["frequency_khz"])

    @property
    def pulse_length_us(self) -> float:
        return float(self.data["pulse_length_us"])

    @property
    def pulse_interval_ms(self) -> float:
        return float(self.data["pulse_interval_ms"])

    @property
    def duty(self) -> float:
        """Fraction of time any focus is transmitting in the clinical sequence."""
        return self.pulse_length_us * 1e-3 / self.pulse_interval_ms

    def row(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Delays (s) and apodization of focus ``k`` (1-based) as 1 x 64 arrays."""
        return self.delays_s[[k - 1]], self.apodization[[k - 1]]


def load_preset(path: Optional[str | Path] = None) -> Preset:
    p = Path(path) if path else BUNDLED_PRESET
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    delays = np.atleast_2d(np.asarray(data["delays"], dtype=float))
    apod = np.atleast_2d(np.asarray(data["apodization"], dtype=float))
    if delays.shape != apod.shape:
        raise ValueError(f"{p}: delays {delays.shape} and apodization {apod.shape} differ")
    return Preset(path=str(p), sha256=hashlib.sha256(raw).hexdigest(), data=data,
                  delays_s=delays, apodization=apod)


# The array fixture on the AIMS tank holds the array turned a quarter turn: the array's +x
# runs along SONIQ's -y (bench, 14 Dec: preset focus 2 at array (3.35, 0) was found at SONIQ
# (0.25, -3.09)). Every array is mounted the same way, so the turn is fixed here; element
# positions, and so every focus, steered axis and arrival time, come out in SONIQ's frame.
ARRAY_XY_TO_SONIQ = np.array([[0.0, 1.0], [-1.0, 0.0]])  # [x_s, y_s] = M @ [x_a, y_a]


def element_positions_mm(transducer_json: Optional[str | Path] = None) -> np.ndarray:
    """Element centres (mm, SONIQ frame as mounted, see ARRAY_XY_TO_SONIQ) in transmitter-channel
    order (sorted by pin)."""
    t = json.loads(Path(transducer_json or _TRANSDUCER_1X).read_text(encoding="utf-8"))
    els = t["elements"] if "elements" in t else t["modules"][0]["elements"]
    pos = np.array([el["position"] for el in els], dtype=float)
    pins = np.array([el.get("pin", i + 1) for i, el in enumerate(els)])
    pos = pos[np.argsort(pins)]
    pos[:, :2] = pos[:, :2] @ ARRAY_XY_TO_SONIQ.T
    return pos


def fit_foci(preset: Preset, positions_mm: Optional[np.ndarray] = None,
             sos_m_s: float = PRESET_SOS_M_S) -> list[Focus]:
    """Focus position of every preset row, fitted to its active elements' delays."""
    from scipy.optimize import least_squares
    P = element_positions_mm() if positions_mm is None else np.asarray(positions_mm, float)
    c = sos_m_s * 1e-3  # mm/us
    out = []
    for k in range(preset.n_foci):
        on = preset.apodization[k] > 0
        d_us = preset.delays_s[k] * 1e6

        def res(q):
            r = np.linalg.norm(P[on] - q[:3], axis=1)
            return (q[3] - r / c) - d_us[on]

        z0 = float(preset.data.get("depth_mm", 30.0))
        s = least_squares(res, [0.0, 0.0, z0, float(d_us[on].max()) + z0 / c])
        out.append(Focus(index=k + 1, x_mm=float(s.x[0]), y_mm=float(s.x[1]), z_mm=float(s.x[2]),
                         t0_us=float(s.x[3]), fit_rms_ns=float(np.sqrt(np.mean(s.fun ** 2)) * 1e3),
                         n_active=int(on.sum()), d_min_us=float(d_us[on].min()),
                         d_max_us=float(d_us[on].max())))
    return out


def arrival_timing_us(preset: Preset, k: int, hydrophone_mm, positions_mm: Optional[np.ndarray] = None,
                      sos_m_s: float = 1484.0) -> dict:
    """When focus ``k``'s element wavefronts reach a hydrophone (emission frame, us).

    Element ``i`` fires at its delay ``d_i`` (t = 0 is the firing time of a
    zero delay, which the transmit-delay calibration places) and its wave
    arrives ``r_i / c`` later. Returns the first and last arrival over the
    active elements and the first and last firing times.
    """
    P = element_positions_mm() if positions_mm is None else np.asarray(positions_mm, float)
    on = preset.apodization[k - 1] > 0
    d = preset.delays_s[k - 1][on] * 1e6
    r = np.linalg.norm(P[on] - np.asarray(hydrophone_mm, float), axis=1)
    a = d + r / (sos_m_s * 1e-3)
    return {"first_arrival_us": float(a.min()), "last_arrival_us": float(a.max()),
            "d_min_us": float(d.min()), "d_max_us": float(d.max())}


def axis_preset(preset: Preset, z_mm, sos_m_s: float = 1484.0, positions_mm: Optional[np.ndarray] = None,
                like_focus: int = 1) -> Preset:
    """Foci on the array axis at depths ``z_mm``, one row each, for the tilt check.

    Each row uses focus ``like_focus``'s elements (its apodization) with
    delays focusing at (0, 0, z): ``d_i = t0 - r_i / c``, with t0 set so the
    first element fires when focus ``like_focus``'s first element does. The
    rows are not part of the released preset; everything else (voltage,
    frequency, module_invert) is the preset's.
    """
    P = element_positions_mm() if positions_mm is None else np.asarray(positions_mm, float)
    apod = preset.apodization[like_focus - 1]
    on = apod > 0
    d0 = float(preset.delays_s[like_focus - 1][on].min())
    rows = []
    for z in z_mm:
        tof = np.linalg.norm(P - np.array([0.0, 0.0, float(z)]), axis=1) * 1e-3 / sos_m_s  # s
        d = np.where(on, tof[on].max() - tof + d0, 0.0)
        rows.append(d)
    n = len(rows)
    return replace(preset, path=f"{preset.path}#axis", delays_s=np.array(rows),
                   apodization=np.repeat(apod[None, :], n, axis=0))
