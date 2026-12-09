"""Clean one SONIQ-digitized hydrophone record with the verification-tank method.

A shot is one record taken by SONIQ's scope after a single transmit pulse
(see :func:`openlifu_verification.soniq_client.capture_shot`). This module
turns its raw volts into pressure and reports:

* the baseline (DC offset), from the samples before emission, or, when the
  record starts after emission, from the quiet tail after ring-down;
* PNP and PPP as the medians of the per-cycle peaks inside the clean window
  (:func:`openlifu_verification.pnp.clean_pnp_window_us`): after
  transmission has stopped on every element and before the arrival ends,
  so free of transmit pickup;
* pulse-average intensity of the pulse body as the mean of p^2 over whole
  cycles in the clean window (at least one), divided by rho c, after a
  zero-phase band-pass filter (0.05-2.0 MHz);
* the effective pulse length: the filtered p^2 integrated over the whole
  arrival, less the in-band noise power measured between the start of
  emission and the first arrival (pickup, no sound), divided by the body
  intensity. Pulse length minus effective length is the ring-up/ring-down
  shortfall, constant for any pulse long enough to reach steady state;

The transmit pickup is switching noise: a spike at every level change of
every transmitter (four per cycle), shifted by each element's delay. It is
not repeated from pulse to pulse, so it is uncorrelated with the sound and
its power can be subtracted; averaging records lowers it. It stops shortly
after the last element stops switching, which sets the clean window's start
margin (measured by the VER-14 `rfcheck` step, :func:`switching_settle_us`).
* SONIQ's own whole-record values and the same values recomputed here from
  the transferred record, so a mismatch in the data path shows up;
* flags: clipping, a large baseline, a clean window under 3 cycles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .pnp import clean_pnp_window_us, windowed_pnp
from .soniq_client import PARAM_PNP, PARAM_PPP, Waveform

RHO_C_WATER = 1.48e6  # Pa s / m (rayl), water near 22 C
PRE_EMISSION_GUARD_US = 0.5
MIN_BASELINE_SAMPLES = 16
TAIL_GUARD_US = 30.0
BASELINE_WARN_KPA = 20.0  # Rev D template, section G
MIN_WINDOW_CYCLES = 1.0  # intensity needs one whole cycle; under 3, PNP is the median of few peaks
CLEAN_START_MARGIN_US = 2.0  # after the last switching edge, until the pickup has died away
CLEAN_END_MARGIN_US = 1.25  # half a cycle before the first element's sound starts to fall
BAND_MHZ = (0.05, 2.0)  # up to the 5th harmonic; a low edge at 0.2 MHz ripples the burst by +-4 % near its ends
ARRIVAL_PAD_US = 5.0  # before the first arrival and after the last ring-down
RINGDOWN_US = 20.0
CLIP_FRACTION = 0.98


@dataclass
class ShotTiming:
    """Emission-frame timing of the arrival at the hydrophone (us)."""
    duration_us: float
    first_arrival_us: float
    last_arrival_us: float
    max_delay_us: float
    #: first element starts firing (a preset's delays start above 0; plane waves at 0)
    emission_start_us: float = 0.0


@dataclass
class ShotResult:
    pnp_mpa: float = float("nan")
    ppp_mpa: float = float("nan")
    isppa_w_cm2: float = float("nan")  # body mean-square pressure / rho c
    prms_mpa: float = float("nan")
    isppa_from_pnp_w_cm2: float = float("nan")  # PNP^2 / 2 rho c, for comparison
    noise_inband_kpa_rms: float = float("nan")
    effective_pulse_us: float = float("nan")
    ringup_shortfall_us: float = float("nan")
    n_neg_peaks: int = 0
    window_us: Optional[tuple] = None
    window_cycles: float = 0.0
    baseline_v: float = float("nan")
    baseline_kpa: float = float("nan")
    baseline_source: str = "none"
    soniq_pnp_mpa: float = float("nan")
    soniq_ppp_mpa: float = float("nan")
    whole_record_pnp_mpa: float = float("nan")
    whole_record_pnp_meansub_mpa: float = float("nan")
    whole_record_ppp_mpa: float = float("nan")
    data_path_ratio: float = float("nan")
    clipped: bool = False
    flags: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _as_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def bandpass(p: np.ndarray, dt_us: float, band_mhz=BAND_MHZ) -> np.ndarray:
    """Zero-phase 4th-order Butterworth band-pass; the top edge is held below Nyquist."""
    from scipy.signal import butter, sosfiltfilt
    nyq = 0.5 / dt_us  # MHz
    lo, hi = band_mhz[0], min(band_mhz[1], 0.9 * nyq)
    sos = butter(4, [lo, hi], btype="bandpass", fs=2 * nyq, output="sos")
    return sosfiltfilt(sos, p)


def effective_bits(volts: np.ndarray, full_scale_v: float) -> float:
    """Digitizer resolution seen in a raw record: log2(span / smallest step).

    A PicoScope at 8 bits on 20 mV/div steps by 0.8 mV; at 14 bits by 0.012 mV.
    Returns nan when the record has fewer than two distinct values.
    """
    u = np.unique(np.asarray(volts, dtype=float))
    steps = np.diff(u)
    steps = steps[steps > 1e-12]
    if not steps.size or not full_scale_v:
        return float("nan")
    return float(np.log2(2.0 * full_scale_v / steps.min()))


def pickup_onset_us(t_us: np.ndarray, volts: np.ndarray, duration_us: float) -> float:
    """Start of the transmit pickup in the emission frame; it should be at 0 us.

    The pickup is electrical, so it starts with emission whatever the depth.
    A record taken with other scope settings (a stale record) or a wrong
    trigger-to-emission delay puts it elsewhere. Returns nan if the record
    does not cover emission.
    """
    t_us, v = np.asarray(t_us, float), np.asarray(volts, float)
    pre = t_us < -2.0
    if pre.sum() < 8:
        return float("nan")
    v = v - v[pre].mean()
    # Only the first microseconds of emission: no sound reaches the hydrophone
    # that soon (7 us at 11 mm), so the largest thing here is the pickup.
    win = (t_us >= -10.0) & (t_us <= min(5.0, duration_us))
    if not win.any():
        return float("nan")
    peak = np.max(np.abs(v[win]))
    if peak <= 4.0 * max(np.std(v[pre]), 1e-12):
        return float("nan")  # no pickup visible (e.g. fully shielded): nothing to check
    thr = 0.3 * peak
    above = np.flatnonzero(win & (np.abs(v) > thr))
    return float(t_us[above[0]]) if above.size else float("nan")


def emission_time_us(wf: Waveform, transmit_delay_us: float) -> np.ndarray:
    """Sample times relative to the start of emission."""
    return wf.time_from_trigger_us() - float(transmit_delay_us)


def analyze_shot(wf: Waveform, timing: ShotTiming, *, transmit_delay_us: float,
                 frequency_kHz: float, v_per_mpa: float, rho_c: float = RHO_C_WATER,
                 start_margin_us: float = CLEAN_START_MARGIN_US,
                 end_margin_us: float = CLEAN_END_MARGIN_US) -> tuple[ShotResult, dict]:
    """Clean one record. Returns the result and the arrays used, for plotting."""
    r = ShotResult()
    v = np.asarray(wf.volts, dtype=float)
    t = emission_time_us(wf, transmit_delay_us)

    # SONIQ's own numbers, and the same whole-record numbers from the transferred data.
    r.soniq_pnp_mpa = _as_float(wf.soniq_params.get(PARAM_PNP))
    r.soniq_ppp_mpa = _as_float(wf.soniq_params.get(PARAM_PPP))
    r.whole_record_pnp_mpa = float(-v.min() / v_per_mpa)
    r.whole_record_ppp_mpa = float(v.max() / v_per_mpa)
    r.whole_record_pnp_meansub_mpa = float(-(v - v.mean()).min() / v_per_mpa)
    if np.isfinite(r.soniq_pnp_mpa) and r.soniq_pnp_mpa:
        # SONIQ subtracts the record mean only if the Config/Options box is ticked;
        # compare with whichever recomputation is closer and report the ratio.
        cands = [r.whole_record_pnp_mpa, r.whole_record_pnp_meansub_mpa]
        best = min(cands, key=lambda c: abs(c / r.soniq_pnp_mpa - 1))
        r.data_path_ratio = float(best / r.soniq_pnp_mpa)

    fs = wf.full_scale_v()
    if np.any(np.abs(v) >= CLIP_FRACTION * fs):
        r.clipped = True
        r.flags.append(f"clipped: |v| reached {CLIP_FRACTION:.0%} of {fs:.3g} V full scale")

    # Baseline: before emission if the record has it, else the quiet tail.
    pre = t < -PRE_EMISSION_GUARD_US
    tail = t > timing.last_arrival_us + timing.duration_us + TAIL_GUARD_US
    if pre.sum() >= MIN_BASELINE_SAMPLES:
        r.baseline_v, r.baseline_source = float(v[pre].mean()), "pre-emission"
    elif tail.sum() >= MIN_BASELINE_SAMPLES:
        r.baseline_v, r.baseline_source = float(v[tail].mean()), "post-ring-down tail"
    else:
        r.baseline_v = 0.0
        r.flags.append("no baseline: record has no pre-emission or quiet-tail samples")
    r.baseline_kpa = r.baseline_v / v_per_mpa * 1e3
    if abs(r.baseline_kpa) > BASELINE_WARN_KPA:
        r.flags.append(f"baseline {r.baseline_kpa:.1f} kPa exceeds {BASELINE_WARN_KPA:g} kPa")

    p_mpa = (v - r.baseline_v) / v_per_mpa
    pf = bandpass(p_mpa, wf.dt_us)
    arrays = {"t_us": t, "p_mpa": p_mpa, "p_filt_mpa": pf}

    try:
        lo, hi = clean_pnp_window_us(
            duration_us=timing.duration_us, arrival_us=timing.first_arrival_us,
            last_arrival_us=timing.last_arrival_us, max_delay_us=timing.max_delay_us,
            start_margin_us=start_margin_us, end_margin_us=end_margin_us)
    except ValueError as e:
        r.flags.append(f"no clean window: {e}")
        return r, arrays
    r.window_us = (lo, hi)
    r.window_cycles = (hi - lo) * frequency_kHz / 1000.0
    if r.window_cycles < MIN_WINDOW_CYCLES:
        r.flags.append(f"clean window holds {r.window_cycles:.1f} cycles (< {MIN_WINDOW_CYCLES:g}): no reading")
    elif r.window_cycles < 3:
        r.flags.append(f"short clean window: {r.window_cycles:.1f} cycles (< 3)")
    if lo < t[0] or hi > t[-1]:
        r.flags.append(f"clean window {lo:.1f}..{hi:.1f} us is outside the record "
                       f"{t[0]:.1f}..{t[-1]:.1f} us: adjust delay/timebase")
        return r, arrays
    try:
        neg = windowed_pnp(t, p_mpa, (lo, hi), frequency_kHz=frequency_kHz)
        pos = windowed_pnp(t, -p_mpa, (lo, hi), frequency_kHz=frequency_kHz)
    except ValueError as e:
        r.flags.append(str(e))
        return r, arrays
    r.pnp_mpa, r.ppp_mpa, r.n_neg_peaks = neg["median"], pos["median"], neg["n_peaks"]
    if not (neg["n_peaks"] and pos["n_peaks"]):
        # A short window (1-2 cycles) may hold its trough or crest at an end, where the
        # peak finder does not look; a whole cycle always holds one, so take the extreme.
        r.pnp_mpa = r.pnp_mpa if neg["n_peaks"] else neg["pnp"]
        r.ppp_mpa = r.ppp_mpa if pos["n_peaks"] else pos["pnp"]
        r.flags.append("short window: PNP/PPP from the window's extreme (a peak sits at its end)")
    r.isppa_from_pnp_w_cm2 = (r.pnp_mpa * 1e6) ** 2 / (2 * rho_c) / 1e4

    # Body intensity: mean of p^2 over a whole number of cycles in the clean window.
    period = 1000.0 / frequency_kHz
    n_cyc = int(np.floor((hi - lo) / period))
    if n_cyc >= 1:
        body = (t >= lo) & (t < lo + n_cyc * period)
        ms_body = float(np.mean(pf[body] ** 2))  # MPa^2
        r.prms_mpa = float(np.sqrt(ms_body))
        r.isppa_w_cm2 = ms_body * 1e12 / rho_c / 1e4
        # Effective pulse length from the whole arrival, less the in-band pickup power.
        noise = (t > max(1.0, timing.emission_start_us + 0.5)) & (t < timing.first_arrival_us - 1.0)
        a0 = timing.first_arrival_us - ARRIVAL_PAD_US
        a1 = timing.last_arrival_us + timing.duration_us + RINGDOWN_US
        if noise.sum() >= MIN_BASELINE_SAMPLES and t[0] <= a0 and t[-1] >= a1:
            ms_noise = float(np.mean(pf[noise] ** 2))
            r.noise_inband_kpa_rms = float(np.sqrt(ms_noise) * 1e3)
            arr = (t >= a0) & (t <= a1)
            # The switching noise is not repeated pulse to pulse, so it adds power to the
            # sound: subtract its power for the part of the arrival while elements switch.
            emitting = (t >= timing.emission_start_us) & (t <= timing.duration_us + timing.max_delay_us)
            energy = float((np.sum(pf[arr] ** 2) - ms_noise * (arr & emitting).sum()) * wf.dt_us)  # MPa^2 us
            r.effective_pulse_us = energy / ms_body
            r.ringup_shortfall_us = timing.duration_us - r.effective_pulse_us
        else:
            r.flags.append("effective pulse length not computed: record does not cover "
                           "emission start to the end of the ring-down")
    arrays["neg_peaks"] = (neg["peak_t_us"], -neg["peak_values"])
    arrays["pos_peaks"] = (pos["peak_t_us"], pos["peak_values"])
    return r, arrays


RINGUP_US = 5.0  # after the last wavefront arrives, before the body is steady


def emission_window_intensity(arrays: dict, timing: ShotTiming, *, frequency_kHz: float,
                              rho_c: float = RHO_C_WATER) -> dict:
    """Pulse-average intensity of the steady body while elements still switch.

    The body is taken over the whole steady part of the arrival, from
    RINGUP_US after the last wavefront arrives to 3 us before the first one
    stops, on the band-passed pressure. The switching noise is in the same
    band; its power, measured between the start of emission and the first
    arrival (switching, no sound yet), is subtracted for the part of the
    window during which an element is still switching. That holds if the
    noise is not repeated pulse to pulse. VER-14 reports this next to the
    clean-window reading as a comparison (`rfcheck`); it is not the result.
    """
    t, pf = arrays["t_us"], arrays["p_filt_mpa"]
    period = 1000.0 / frequency_kHz
    out = {"isppa_em_w_cm2": float("nan"), "em_window_cycles": 0.0, "em_noise_fraction": float("nan"),
           "em_flag": ""}
    lo = timing.last_arrival_us + RINGUP_US
    hi = timing.first_arrival_us + timing.duration_us - 3.0
    n_cyc = int(np.floor((hi - lo) / period))
    if n_cyc < 3:
        out["em_flag"] = f"steady body under 3 cycles ({max(hi - lo, 0) / period:.1f})"
        return out
    if lo < t[0] or lo + n_cyc * period > t[-1]:
        out["em_flag"] = "steady body outside the record"
        return out
    body = (t >= lo) & (t < lo + n_cyc * period)
    noise = (t > timing.emission_start_us + 0.5) & (t < timing.first_arrival_us - 0.5)
    if (timing.first_arrival_us - 0.5) - (timing.emission_start_us + 0.5) < period:
        out["em_flag"] = "under one cycle between emission and arrival to measure the pickup"
        return out
    ms_noise = float(np.mean(pf[noise] ** 2))
    emitting = body & (t <= timing.duration_us + timing.max_delay_us)
    frac_emitting = float(emitting.sum()) / float(body.sum())
    ms_raw = float(np.mean(pf[body] ** 2))
    ms = ms_raw - ms_noise * frac_emitting
    out.update(isppa_em_w_cm2=ms * 1e12 / rho_c / 1e4, em_window_cycles=float(n_cyc),
               em_noise_fraction=float(ms_noise * frac_emitting / ms_raw) if ms_raw > 0 else float("nan"))
    return out


def plot_shot(arrays: dict, result: ShotResult, path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    for ax, zoom in zip(axs, (False, True)):
        ax.plot(arrays["t_us"], arrays["p_mpa"], lw=0.6, color="0.3")
        if result.window_us:
            ax.axvspan(*result.window_us, color="tab:green", alpha=0.15, label="clean window")
            if zoom:
                lo, hi = result.window_us
                pad = max(5.0, 0.3 * (hi - lo))
                ax.set_xlim(lo - pad, hi + pad)
        for key, colour in (("neg_peaks", "tab:blue"), ("pos_peaks", "tab:red")):
            if key in arrays:
                ax.plot(*arrays[key], "o", ms=3, color=colour)
        ax.set_xlabel("time from emission (us)")
        ax.set_ylabel("pressure (MPa)")
    axs[0].set_title(f"{title}  PNP {result.pnp_mpa:.4g} MPa  PPP {result.ppp_mpa:.4g} MPa  "
                     f"SONIQ PNP {result.soniq_pnp_mpa:.4g}  baseline {result.baseline_kpa:.2g} kPa")
    axs[0].legend(loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def switching_settle_us(t_us: np.ndarray, p_filt: np.ndarray, *, last_switch_us: float, until_us: float,
                        frequency_kHz: float, quiet_before_us: float = -1.0, factor: float = 1.5) -> float:
    """How long after the last switching edge the pickup takes to die away.

    For a record with no sound between ``last_switch_us`` and ``until_us``
    (a short pulse, hydrophone far from the array; keep ``until_us`` a few
    microseconds before the arrival, since the zero-phase filter spreads the
    sound's onset earlier). The one-cycle rms of the band-passed pressure is
    followed after the last edge until it stays under ``factor`` times the
    largest one-cycle rms of the quiet stretch before emission (before
    ``quiet_before_us``). Measured on the band-passed record, so it includes
    the filter's own spreading of the last spikes, as the clean window does.
    Returns that time less ``last_switch_us``; nan if the record lacks a quiet
    stretch or the pickup has not died away by ``until_us``.
    """
    t, p = np.asarray(t_us, float), np.asarray(p_filt, float)
    dt = float(t[1] - t[0])
    n = max(2, int(round(1000.0 / frequency_kHz / dt)))  # one cycle
    rms = np.sqrt(np.convolve(p ** 2, np.ones(n) / n, mode="same"))
    quiet = t < quiet_before_us - n * dt
    w = (t >= last_switch_us) & (t <= until_us)
    if quiet.sum() < 4 * n or w.sum() < 2 * n:
        return float("nan")
    limit = factor * float(np.max(rms[quiet]))
    loud = np.flatnonzero(w & (rms > limit))
    if not loud.size:
        return 0.0
    t_settle = float(t[loud[-1]]) + 0.5 * n * dt
    return t_settle - last_switch_us if t_settle < until_us - n * dt else float("nan")


def averaging_gain(traces: list, mask: np.ndarray) -> list[tuple[int, float]]:
    """rms inside ``mask`` of the mean of the first n records, for n = 1, 2, 4, ...

    Noise that is not repeated pulse to pulse falls as 1/sqrt(n); a part
    that repeats stays. Returns (n, rms) pairs up to the number of records.
    """
    out, n = [], 1
    while n <= len(traces):
        out.append((n, float(np.sqrt(np.mean(np.mean(traces[:n], axis=0)[mask] ** 2)))))
        n *= 2
    return out
