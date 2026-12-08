"""IEC 60601-2-5 equivalent field metrics for the Valdara 16-focus pattern.

Implements the definitions in "Valdara 16-focus pattern: IEC 60601-2-5
equivalent analysis" (Claude Doc, 2026-12-01), which follow Peter Hollender's
notebook PatternPlannerDiathermySim.ipynb (cell 5, "rose" area):

  I_TA(x,y,z) = D * mean_k I_PA,k(x,y,z)                    (16 foci, D = 0.5)
  A_BCS       = smallest 4-lobe rose holding 75 % of sum(I_TA) on the plane
  A_ER        = 1.354 * A_BCS  (same rose, r0 scaled by sqrt(1.354))
  P           = sum(I_TA) * dx * dy on the plane    (or a radiation-force value)
  I_E         = P / A_ER
  R_BN        = max(I_TA on plane) / mean(I_TA inside the A_ER rose)
  R_BN_abs    = max(I_TA anywhere) / mean(I_TA inside the A_ER rose)

Inputs are plain numpy arrays so the same code runs on simulated fields and on
hydrophone raster data. Units: positions in mm, intensities in W/cm^2.

Copied unchanged (apart from this note) from the IEC 60601-2-5 simulation
hand-over (iec25-sim-scripts/iec2_5_metrics.py, 7 Dec 2026), so VER-14's
measured planes use the same definitions as the simulation report.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

ERA_FACTOR = 1.354          # IEC 61689 / 60601-2-5 A_ER = 1.354 * A_BCS
N_LOBES = 4                 # set by the square 8x8 element grid
BCS_FRACTION = 0.75         # A_BCS holds 75 % of the plane's mean-square pressure
RHO_C_WATER = 1.48e6        # kg m^-2 s^-1, characteristic impedance used for p^2/(2 rho c)


# --------------------------------------------------------------------------
# Intensity from pressure
# --------------------------------------------------------------------------
def pulse_average_intensity_from_waveform(p_pa: np.ndarray, rho_c: float = RHO_C_WATER) -> np.ndarray:
    """Pulse-average intensity (W/cm^2) from a steady-state pressure window.

    ``p_pa`` is pressure in Pa with time on the last axis, already cut to an
    integer number of cycles inside the 50 ms burst (skip the ring-up). For a
    sinusoid this equals p_amp^2 / (2 rho c), the convention openlifu uses.
    """
    p = np.asarray(p_pa, dtype=float)
    p = p - p.mean(axis=-1, keepdims=True)
    return (p ** 2).mean(axis=-1) / rho_c * 1e-4


def pulse_average_intensity_from_amplitude(p_amp_pa: np.ndarray, rho_c: float = RHO_C_WATER) -> np.ndarray:
    """Pulse-average intensity (W/cm^2) from a pressure amplitude (e.g. PNP), Pa."""
    return np.asarray(p_amp_pa, dtype=float) ** 2 / (2 * rho_c) * 1e-4


def time_average(per_focus_ipa: np.ndarray, duty: float = 0.5, counts: np.ndarray | None = None) -> np.ndarray:
    """I_TA from per-focus pulse-average intensity maps.

    ``per_focus_ipa`` has the focus index on axis 0. ``counts`` is how many
    pulses each focus gets per train (all 1 for the released preset). The foci
    fire at different times, so intensities add; pressures are never summed.
    """
    ipa = np.asarray(per_focus_ipa, dtype=float)
    if counts is None:
        counts = np.ones(ipa.shape[0])
    w = np.asarray(counts, dtype=float) / np.sum(counts)
    return duty * np.tensordot(w, ipa, axes=(0, 0))


# --------------------------------------------------------------------------
# Rose area
# --------------------------------------------------------------------------
def rose_radius(theta, r0, a, theta0, n_lobes: int = N_LOBES):
    return r0 * (1 + a * np.cos(n_lobes * (theta - theta0)))


def rose_area_cm2(r0_cm, a):
    return np.pi * r0_cm ** 2 * (1 + a ** 2 / 2)


def rose_mask(X, Y, r0, a, theta0, xc=0.0, yc=0.0):
    R = np.hypot(X - xc, Y - yc)
    TH = np.arctan2(Y - yc, X - xc)
    return R <= rose_radius(TH, r0, a, theta0)


def _r0_for_fraction(I, X, Y, a, theta0, frac, xc, yc, tol=1e-3):
    total = I.sum()
    lo, hi = 0.0, float(np.hypot(X - xc, Y - yc).max()) / (1 - a)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if I[rose_mask(X, Y, mid, a, theta0, xc, yc)].sum() < frac * total:
            lo = mid
        else:
            hi = mid
    return hi


def fit_rose(I, x_cm, y_cm, frac=BCS_FRACTION, a_grid=None, theta_grid=None, center=(0.0, 0.0)):
    """Smallest rose (r0, a, theta0) holding ``frac`` of sum(I). Same search as the notebook."""
    if a_grid is None:
        a_grid = np.linspace(0, 0.6, 13)
    if theta_grid is None:
        theta_grid = np.linspace(0, 2 * np.pi / N_LOBES, 12, endpoint=False)
    X, Y = np.meshgrid(x_cm, y_cm, indexing="ij")
    best = None
    for a in a_grid:
        for th0 in theta_grid:
            r0 = _r0_for_fraction(I, X, Y, a, th0, frac, *center)
            A = rose_area_cm2(r0, a)
            if best is None or A < best[0]:
                best = (A, r0, a, th0)
    return dict(A_cm2=best[0], r0_cm=best[1], a=best[2], theta0_rad=best[3])


def fit_circle(I, x_cm, y_cm, frac=BCS_FRACTION, step=0.1, center=(0.0, 0.0)):
    """Notebook cell 4 circle: grow r in ``step`` cm until it holds ``frac``."""
    X, Y = np.meshgrid(x_cm, y_cm, indexing="ij")
    R = np.hypot(X - center[0], Y - center[1])
    total, r = I.sum(), 1.0
    while I[R <= r].sum() < frac * total:
        r += step
    return dict(A_cm2=np.pi * r ** 2, r_cm=r)


def pixel_min_area(I, dx_cm, dy_cm, frac=BCS_FRACTION):
    """IEC 61689 literal minimum area: brightest pixels until ``frac`` of the sum."""
    v = np.sort(np.ravel(I))[::-1]
    n = int(np.searchsorted(np.cumsum(v), frac * v.sum()) + 1)
    return n * dx_cm * dy_cm


# --------------------------------------------------------------------------
# The 2-5 quantities
# --------------------------------------------------------------------------
@dataclass
class PlaneMetrics:
    z_mm: float
    A_BCS_cm2: float
    A_ER_cm2: float
    r0_cm: float
    a: float
    theta0_deg: float
    P_W: float
    P_source: str
    I_E_Wcm2: float
    I_TA_plane_max_Wcm2: float
    I_TA_mean_in_ER_Wcm2: float
    R_BN: float
    I_TA_abs_max_Wcm2: float | None
    R_BN_abs: float | None
    # sensitivity, not the definition
    R_BN_61689_form: float
    A_BCS_circle_cm2: float
    A_BCS_pixel_cm2: float

    def as_dict(self):
        return asdict(self)


def plane_metrics(ita_plane_Wcm2, x_mm, y_mm, z_mm, P_W=None, ita_abs_max_Wcm2=None,
                  center_mm=(0.0, 0.0), a_grid=None, theta_grid=None) -> PlaneMetrics:
    """All 2-5 equivalent quantities for one I_TA plane (axis 0 = x, axis 1 = y).

    ``P_W``: pass the radiation-force-balance time-average power to use it for
    I_E; if None the plane sum is used (the notebook's choice).
    ``ita_abs_max_Wcm2``: the largest I_TA anywhere (from the xz/xy scans at the
    overlap peak) for R_BN_abs.
    """
    I = np.asarray(ita_plane_Wcm2, dtype=float)
    x_cm, y_cm = np.asarray(x_mm) / 10, np.asarray(y_mm) / 10
    dx, dy = float(np.mean(np.diff(x_cm))), float(np.mean(np.diff(y_cm)))
    c_cm = (center_mm[0] / 10, center_mm[1] / 10)
    rose = fit_rose(I, x_cm, y_cm, a_grid=a_grid, theta_grid=theta_grid, center=c_cm)
    A_BCS = rose["A_cm2"]
    A_ER = ERA_FACTOR * A_BCS
    X, Y = np.meshgrid(x_cm, y_cm, indexing="ij")
    er_mask = rose_mask(X, Y, rose["r0_cm"] * np.sqrt(ERA_FACTOR), rose["a"], rose["theta0_rad"], *c_cm)
    P_plane = float(I.sum() * dx * dy)
    P = P_plane if P_W is None else float(P_W)
    I_E = P / A_ER
    i_max = float(I.max())
    i_mean = float(I[er_mask].mean())
    return PlaneMetrics(
        z_mm=float(z_mm), A_BCS_cm2=A_BCS, A_ER_cm2=A_ER, r0_cm=rose["r0_cm"], a=rose["a"],
        theta0_deg=float(np.degrees(rose["theta0_rad"])), P_W=P,
        P_source="plane sum" if P_W is None else "supplied (RFB)",
        I_E_Wcm2=I_E, I_TA_plane_max_Wcm2=i_max, I_TA_mean_in_ER_Wcm2=i_mean,
        R_BN=i_max / i_mean,
        I_TA_abs_max_Wcm2=None if ita_abs_max_Wcm2 is None else float(ita_abs_max_Wcm2),
        R_BN_abs=None if ita_abs_max_Wcm2 is None else float(ita_abs_max_Wcm2) / i_mean,
        R_BN_61689_form=i_max * A_ER / P,
        A_BCS_circle_cm2=fit_circle(I, x_cm, y_cm, center=c_cm)["A_cm2"],
        A_BCS_pixel_cm2=pixel_min_area(I, dx, dy),
    )


# --------------------------------------------------------------------------
# Hydrophone spatial averaging (E3)
# --------------------------------------------------------------------------
def disc_average(field_ipa, x_mm, y_mm, diameter_mm):
    """Average a pulse-average-intensity plane over a disc (the hydrophone element).

    A hydrophone averages pressure, not intensity, over its face; for a
    phase-coherent single-focus field the right model averages complex
    pressure. Averaging intensity is the conservative (smaller-loss) bound
    used here to size the E3 effect from simulated magnitude-only fields.
    """
    from scipy.ndimage import convolve
    dx = float(np.mean(np.diff(x_mm)))
    dy = float(np.mean(np.diff(y_mm)))
    r = diameter_mm / 2
    nx, ny = int(np.ceil(r / dx)), int(np.ceil(r / dy))
    gx, gy = np.meshgrid(np.arange(-nx, nx + 1) * dx, np.arange(-ny, ny + 1) * dy, indexing="ij")
    # 10x supersampled disc weights so a 2.5 mm disc on a 1 mm grid is not a single pixel
    ss = 10
    k = np.zeros_like(gx)
    for i in range(ss):
        for j in range(ss):
            ox = (i + 0.5) / ss - 0.5
            oy = (j + 0.5) / ss - 0.5
            k += np.hypot(gx + ox * dx, gy + oy * dy) <= r
    k /= k.sum()
    return convolve(np.asarray(field_ipa, float), k, mode="nearest")
