"""Shape analysis of the 1-D axial scan (graded on D.12).

The axial PNP profile is flat-topped, so its single highest point moves
around with noise and is a poor estimate of where the focus is. It also
says nothing about the shape of the profile, which is what changes in
the shallow-focus tank state seen on the 155 kHz PVT units (the profile
peaks 9-14 mm short and falls through 0 instead of rising to it).

:func:`analyze_axial_profile` returns the measures used by
:meth:`Characterization._grade_axial_peak_offset`:

* ``rel_at_zero`` -- the 3-point-median-filtered profile at 0 over its
  maximum: how much of the best on-axis pressure focusing at the
  hydrophone delivers;
* ``center_mm`` -- centre of the top plateau (points around the maximum
  within ``plateau_frac`` of it), reported only: the plateau often
  runs off the deep end of the scan, so its centre tracks the scan
  range as much as the focus;
* ``shallow_ratio`` -- mean PNP near ``probe_mm`` over mean PNP near 0;
* ``step_frac`` -- the largest jump between adjacent points, beyond the
  local slope, as a fraction of the profile maximum.

Thresholds come from :class:`~openlifu_verification.acceptance.AxialProfile`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _median3(y: np.ndarray) -> np.ndarray:
    """3-point running median; the end points use the 3 nearest points."""
    n = y.size
    if n < 3:
        return y.copy()
    out = np.empty_like(y)
    for i in range(n):
        a = min(max(i - 1, 0), n - 3)
        out[i] = np.median(y[a:a + 3])
    return out


def _mean_near(z: np.ndarray, y: np.ndarray, at_mm: float,
               half_mm: float) -> Optional[float]:
    """Mean of the linearly interpolated profile over ``at +/- half``;
    ``None`` if that interval isn't inside the scan."""
    if at_mm - half_mm < z[0] - 1e-9 or at_mm + half_mm > z[-1] + 1e-9:
        return None
    zz = np.linspace(at_mm - half_mm, at_mm + half_mm, 21)
    return float(np.mean(np.interp(zz, z, y)))


def analyze_axial_profile(dz_mm, pnp, *, plateau_frac: float = 0.90,
                          probe_mm: float = -12.0, probe_half_mm: float = 1.0,
                          ) -> dict:
    """Measure the axial profile ``pnp`` (any units) against ``dz_mm``.

    Returns a dict with ``argmax_mm``, ``center_mm``, ``plateau_mm``
    (``(lo, hi)``), ``rel_at_zero`` (``None`` if the scan doesn't span
    0), ``shallow_ratio`` (``None`` if the scan doesn't
    reach ``probe_mm``), ``step_frac`` and ``step_at_mm``.
    """
    z = np.asarray(dz_mm, dtype=float).ravel()
    y = np.asarray(pnp, dtype=float).ravel()
    ok = np.isfinite(z) & np.isfinite(y)
    z, y = z[ok], y[ok]
    if z.size < 3:
        raise ValueError("axial profile needs at least 3 finite points")
    order = np.argsort(z)
    z, y = z[order], y[order]

    f = _median3(y)
    i = int(np.argmax(f))
    thr = float(plateau_frac) * f[i]
    lo = i
    while lo > 0 and f[lo - 1] >= thr:
        lo -= 1
    hi = i
    while hi < f.size - 1 and f[hi + 1] >= thr:
        hi += 1
    center = 0.5 * (z[lo] + z[hi])
    fmax = float(f[i])
    rel0 = (float(np.interp(0.0, z, f)) / fmax
            if z[0] <= 0.0 <= z[-1] and fmax > 0 else None)

    num = _mean_near(z, y, probe_mm, probe_half_mm)
    den = _mean_near(z, y, 0.0, probe_half_mm)
    ratio = None if num is None or den is None or den <= 0 else num / den

    # Step: an adjacent-point change that stands out from the local
    # slope (median of the two changes on each side). The first and
    # last changes are skipped: with neighbours on one side only, the
    # steep, curved flanks of a 400 kHz profile look like steps.
    d = np.diff(f) / max(float(np.max(f)), 1e-30)
    step, step_at = 0.0, None
    for k in range(1, d.size - 1):
        nb = [d[j] for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < d.size]
        e = abs(d[k] - float(np.median(nb)))
        if e > step:
            step, step_at = e, 0.5 * (z[k] + z[k + 1])

    return {
        "argmax_mm": float(z[int(np.argmax(y))]),
        "center_mm": float(center),
        "plateau_mm": (float(z[lo]), float(z[hi])),
        "rel_at_zero": rel0,
        "shallow_ratio": None if ratio is None else float(ratio),
        "step_frac": float(step),
        "step_at_mm": None if step_at is None else float(step_at),
    }
