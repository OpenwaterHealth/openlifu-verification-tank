"""Plane-wave matched-filter depth estimate and tank-state check.

The onset picker (:mod:`.arrival_time`) looks for the first carrier
crest and walks back to its onset. At 155 kHz the 8 us plane wave rings
up slowly, so the first crest is small and noise or a change in pulse
shape moves the pick by a whole carrier period (~9.6 mm).

This module fits the whole received waveform instead. With every
element firing at once, the hydrophone at depth ``z`` on axis receives

    P(t; z) = sum_i p(t - r_i(z) / c) / r_i(z),   r_i = |x_i - (0, 0, z)|

where ``p`` is one element's pulse. ``p`` is stored per frequency
(``assets/plane_wave_pulse_<f>kHz.json``), learned once from plane-wave
traces taken in a known-good tank. The depth is the ``z`` whose
template best matches the averaged trace (normalized correlation,
no free time shift), refined to 0.01 mm.

The peak correlation doubles as a check on the tank: in a healthy tank
the template matches at r >= 0.90; with something on the hydrophone or
the array face (the "shallow-focus" state seen at 155 kHz) the trace
loses its ring-down and r falls to <= 0.67. Below
:attr:`PlaneWaveTemplate.min_correlation` the depth is not trusted.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PlaneWaveTemplate:
    """One element's plane-wave pulse at one frequency.

    Attributes:
        frequency_kHz: Carrier frequency.
        duration_usec: Burst duration the pulse was learned at; the
            template only applies to bursts of this length.
        dt_us: Sample interval of :attr:`pulse`.
        t0_us: Time of ``pulse[0]`` relative to emission.
        pulse: Single-element pulse, peak-normalized.
        sos_m_per_s: Speed of sound the time origin was pinned with.
        system_transmit_delay_us: Trigger-to-emission delay of the time
            axis the pulse was learned on. If the instrument's value
            changes, the template's origin moves with it.
        min_correlation: Peak correlation below which the trace is not
            a healthy plane wave (tank-state gate).
        window_rel_us: Correlation window, relative to the on-axis
            arrival time at the centre of the depth search. The pulse is
            only known over the window it was learned in, and
            ``min_correlation`` was set over it, so keep the two together.
        source: Free-text provenance.
    """
    frequency_kHz: float
    duration_usec: float
    dt_us: float
    t0_us: float
    pulse: np.ndarray
    sos_m_per_s: float
    system_transmit_delay_us: Optional[float] = None
    min_correlation: float = 0.85
    window_rel_us: tuple[float, float] = (-7.5, 78.5)
    source: str = ""

    @property
    def length_us(self) -> float:
        return self.dt_us * (self.pulse.size - 1)

    def received(self, t_us: np.ndarray, z_mm: float,
                 positions_mm: np.ndarray,
                 sos_m_per_s: Optional[float] = None) -> np.ndarray:
        """Template ``P(t; z)`` sampled at ``t_us`` for an on-axis
        hydrophone ``z_mm`` from the array plane."""
        c = (self.sos_m_per_s if sos_m_per_s is None else sos_m_per_s) * 1e-3
        pos = np.asarray(positions_mm, dtype=float)
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + (z_mm - pos[:, 2]) ** 2)
        tp = self.t0_us + self.dt_us * np.arange(self.pulse.size)
        u = np.asarray(t_us, dtype=float)[None, :] - (r / c)[:, None]
        p = np.interp(u.ravel(), tp, self.pulse, left=0.0, right=0.0)
        return (p.reshape(u.shape) / r[:, None]).sum(axis=0)


@dataclass
class MatchResult:
    """Output of :func:`match_plane_wave_depth`.

    Attributes:
        distance_mm: Best-matching array-to-hydrophone depth.
        correlation: Normalized correlation at that depth (1 = exact
            shape match).
        window_us: Trace window the correlation was taken over.
        template: The best-matching template on ``t_us`` of that
            window, scaled to the trace (least squares) for plotting.
        t_us: Time axis of ``template``.
    """
    distance_mm: float
    correlation: float
    window_us: tuple[float, float]
    template: np.ndarray
    t_us: np.ndarray


_CACHE: dict[float, Optional[PlaneWaveTemplate]] = {}


def load_template(frequency_kHz: float) -> Optional[PlaneWaveTemplate]:
    """The stored template for ``frequency_kHz``, or ``None`` if there
    is none (the caller then falls back to the onset picker)."""
    key = float(frequency_kHz)
    if key in _CACHE:
        return _CACHE[key]
    name = f"plane_wave_pulse_{key:g}kHz.json"
    tpl = None
    try:
        res = Path(__file__).resolve().parent / "assets" / name
        if res.is_file():
            d = json.loads(res.read_text(encoding="utf-8"))
            tpl = PlaneWaveTemplate(
                frequency_kHz=float(d["frequency_kHz"]),
                duration_usec=float(d["duration_usec"]),
                dt_us=float(d["dt_us"]),
                t0_us=float(d["t0_us"]),
                pulse=np.asarray(d["pulse"], dtype=float),
                sos_m_per_s=float(d["sos_m_per_s"]),
                system_transmit_delay_us=d.get("system_transmit_delay_us"),
                min_correlation=float(d.get("min_correlation", 0.85)),
                window_rel_us=tuple(float(v) for v in d["window_rel_us"]),
                source=str(d.get("source", "")),
            )
    except Exception as e:  # noqa: BLE001 - a bad asset must not stop the run
        logger.warning("Could not load plane-wave template %s: %s", name, e)
        tpl = None
    _CACHE[key] = tpl
    return tpl


def _scan(tpl, t, yn, positions_mm, zgrid, sos):
    sc = np.empty(zgrid.size)
    for k, z in enumerate(zgrid):
        P = tpl.received(t, float(z), positions_mm, sos)
        n = float(np.linalg.norm(P))
        sc[k] = float(np.dot(P, yn)) / n if n > 0 else 0.0
    i = int(np.argmax(sc))
    z, r = float(zgrid[i]), float(sc[i])
    if 0 < i < sc.size - 1:
        y0, y1, y2 = sc[i - 1:i + 2]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
            z += frac * float(zgrid[1] - zgrid[0])
    return z, r, i


def match_plane_wave_depth(t_us: np.ndarray,
                           trace: np.ndarray,
                           positions_mm: np.ndarray,
                           template: PlaneWaveTemplate,
                           *,
                           z_lo_mm: float,
                           z_hi_mm: float,
                           window_us: Optional[tuple[float, float]] = None,
                           sos_m_per_s: Optional[float] = None,
                           ) -> Optional[MatchResult]:
    """Depth whose plane-wave template best matches ``trace``.

    Args:
        t_us: Time from emission (us) of each sample.
        trace: Averaged, baseline-subtracted hydrophone trace (any units).
        positions_mm: ``(n_elements, 3)`` element positions (mm), array
            axis along +z.
        template: The frequency's :class:`PlaneWaveTemplate`.
        z_lo_mm, z_hi_mm: Depth range to search.
        window_us: Trace window to correlate over. Default: the
            template's :attr:`~PlaneWaveTemplate.window_rel_us` around
            the arrival from the middle of the depth range, clipped to
            the trace.
        sos_m_per_s: Speed of sound; default the template's.

    Returns:
        :class:`MatchResult`, or ``None`` if the window is empty or the
        trace is flat.
    """
    t_us = np.asarray(t_us, dtype=float)
    trace = np.asarray(trace, dtype=float)
    sos = float(template.sos_m_per_s if sos_m_per_s is None else sos_m_per_s)
    c = sos * 1e-3
    if window_us is None:
        t_mid = 0.5 * (float(z_lo_mm) + float(z_hi_mm)) / c
        window_us = (max(float(t_us[0]), t_mid + template.window_rel_us[0]),
                     min(float(t_us[-1]), t_mid + template.window_rel_us[1]))
    lo, hi = float(window_us[0]), float(window_us[1])
    m = (t_us >= lo) & (t_us <= hi)
    if int(m.sum()) < 8:
        return None
    t, y = t_us[m], trace[m]
    ny = float(np.linalg.norm(y))
    if ny <= 0:
        return None
    yn = y / ny
    coarse = np.arange(float(z_lo_mm), float(z_hi_mm) + 1e-9, 0.1)
    z, r, _ = _scan(template, t, yn, positions_mm, coarse, sos)
    fine = np.arange(z - 0.3, z + 0.3 + 1e-9, 0.01)
    z, r, _ = _scan(template, t, yn, positions_mm, fine, sos)
    P = template.received(t, z, positions_mm, sos)
    pp = float(np.dot(P, P))
    scale = float(np.dot(P, y)) / pp if pp > 0 else 0.0
    return MatchResult(distance_mm=float(z), correlation=float(r),
                       window_us=(lo, hi), template=scale * P, t_us=t)
