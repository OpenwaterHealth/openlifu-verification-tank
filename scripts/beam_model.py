"""Fast steady-state model of the diathermy array, for predicting beams before they are scanned.

Each element is a square piston whose edges may be softened by a Gaussian blur, summed over the array at the
hydrophone (homogeneous water). Options tried against the 18-22 Dec 2026 tank data:
  xt               openlifu's crosstalk: a real, in-step fraction added to the 4 edge neighbours, driven or not
  load, load_deg   neighbour loading: each driven element gains load * (sum of its driven edge neighbours), lagging
                   load_deg. Measured 22 Dec: 0.137 at 141 deg, i.e. a driven neighbour takes output away
  blur             element edge softness (Gaussian sigma, mm)
  taper            amplitude exp(-taper * (r / 17.5 mm)^2)
The parameter sets are in beam_models.json; they are frozen, and beam_scan.py stores their hash.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).with_name("beam_models.json")


def load_models(path: Path = MODELS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["models"]


def neighbours(pos: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return ((d > 0.1) & (d < 5.05)).astype(float)


def drive(m: dict, pos, delays_s, apod, voltage: float) -> np.ndarray:
    """Element face pressure (Pa, complex; e^{+jwt}), elements x beams."""
    N = neighbours(pos); on = np.asarray(apod).T
    r2 = (pos[:, :2] ** 2).sum(1) / 17.5 ** 2
    A = m["sens"] * voltage * np.exp(-m.get("taper", 0.0) * r2)[:, None] * on * np.exp(-2j * np.pi * m["f0"] * np.asarray(delays_s).T)
    if m.get("phase_lag_deg") is not None:
        A = A * np.exp(-1j * np.radians(m["phase_lag_deg"]))[:, None]
    if m.get("load"):
        A = A + m["load"] * np.exp(-1j * np.radians(m["load_deg"])) * (on > 0) * (N @ A)
    return A + m.get("xt", 0.0) * N @ A


def green(m: dict, pts, pos, c: float, ns: int = 2, chunk: int = 4000) -> np.ndarray:
    """Pressure at pts (mm; z from the face) per unit face pressure, points x elements."""
    k = 2 * np.pi * m["f0"] / c
    w = m["width"] / ns
    u = (np.arange(ns) - (ns - 1) / 2) * w
    pts = np.asarray(pts, float); G = np.zeros((len(pts), len(pos)), complex)
    for i in range(0, len(pts), chunk):
        for a in u:
            for b in u:
                D = (pts[i:i + chunk, None] - pos[None] - np.array([a, b, -m.get("dz", 0.0)])) * 1e-3
                R = np.linalg.norm(D, axis=-1); sx, sy = D[..., 0] / R, D[..., 1] / R
                q = k * w * 1e-3 / 2 / np.pi
                G[i:i + chunk] += (1j * k / (2 * np.pi)) * (w * 1e-3) ** 2 * np.exp(-1j * k * R) / R * np.sinc(q * sx) * np.sinc(q * sy) \
                    * np.exp(-0.5 * (k * m.get("blur", 0.0) * 1e-3) ** 2 * (sx ** 2 + sy ** 2))
    return G


def predict(m: dict, pts, pos, delays_s, apod, voltage: float, c: float) -> np.ndarray:
    """|pressure| in MPa, points x beams."""
    return np.abs(green(m, pts, pos, c) @ drive(m, pos, delays_s, apod, voltage)) * 1e-6
