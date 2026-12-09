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
  cycles in the clean window, divided by rho c, after a zero-phase band-pass
  filter (0.2-2.0 MHz) that removes switching noise outside the band;
* the effective pulse length: the filtered p^2 integrated over the whole
  arrival, less the in-band noise power measured between the start of
  emission and the first arrival (pickup, no sound), divided by the body
  intensity. Pulse length minus effective length is the ring-up/ring-down
  shortfall, constant for any pulse long enough to reach steady state;
* SONIQ's own whole-record values and the same values recomputed here from
  the transferred record, so a mismatch in the data path shows up;
* flags: clipping, a large baseline, a clean window under 3 cycles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .pnp import clean_pnp_window_us, windowed_pnp
from .pulse_align import estimate_lag_samples, shift_trace
from .soniq_client import PARAM_PNP, PARAM_PPP, Waveform

RHO_C_WATER = 1.48e6  # Pa s / m (rayl), water near 22 C
PRE_EMISSION_GUARD_US = 0.5
MIN_BASELINE_SAMPLES = 16
TAIL_GUARD_US = 30.0
BASELINE_WARN_KPA = 20.0  # Rev D template, section G
MIN_WINDOW_CYCLES = 3.0
BAND_MHZ = (0.2, 2.0)  # 400 kHz fundamental to the 5th harmonic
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


def pickup_model(t_us: np.ndarray, p: np.ndarray, window_us: tuple, frequency_kHz: float,
                 harmonics: int = 3):
    """Least-squares sum of the drive frequency and its harmonics fitted to ``p`` inside
    ``window_us``, evaluated over the whole record; None if the window is under a cycle."""
    lo, hi = window_us
    if (hi - lo) * frequency_kHz / 1000.0 < 1.0:
        return None
    w = (t_us >= lo) & (t_us <= hi)
    cols = []
    for h in range(1, harmonics + 1):
        ph = 2 * np.pi * h * frequency_kHz / 1000.0 * t_us
        cols += [np.cos(ph), np.sin(ph)]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A[w], p[w], rcond=None)
    return A @ coef


def emission_time_us(wf: Waveform, transmit_delay_us: float) -> np.ndarray:
    """Sample times relative to the start of emission."""
    return wf.time_from_trigger_us() - float(transmit_delay_us)


def analyze_shot(wf: Waveform, timing: ShotTiming, *, transmit_delay_us: float,
                 frequency_kHz: float, v_per_mpa: float, rho_c: float = RHO_C_WATER,
                 start_margin_us: float = 3.0, end_margin_us: float = 3.0) -> tuple[ShotResult, dict]:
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
        r.flags.append(f"clean window holds {r.window_cycles:.1f} cycles (< {MIN_WINDOW_CYCLES:g})")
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
            # The pickup is locked to the drive, so it adds to or cancels the sound rather
            # than adding power: fit it where it is alone and steady (every element
            # transmitting, no sound yet) and take it out while elements transmit.
            emitting = (t >= timing.emission_start_us) & (t <= timing.duration_us + timing.max_delay_us)
            pick = pickup_model(t, pf, (timing.max_delay_us + 0.5, timing.first_arrival_us - 1.0), frequency_kHz)
            if pick is not None:
                energy = float(np.sum((pf - pick * emitting)[arr] ** 2) * wf.dt_us)  # MPa^2 us
            else:
                energy = float((np.sum(pf[arr] ** 2) - ms_noise * (arr & emitting).sum()) * wf.dt_us)
                r.flags.append("effective pulse length: pickup power subtracted (no steady pickup-only stretch)")
            r.effective_pulse_us = energy / ms_body
            r.ringup_shortfall_us = timing.duration_us - r.effective_pulse_us
        else:
            r.flags.append("effective pulse length not computed: record does not cover "
                           "emission start to the end of the ring-down")
    arrays["neg_peaks"] = (neg["peak_t_us"], -neg["peak_values"])
    arrays["pos_peaks"] = (pos["peak_t_us"], pos["peak_values"])
    return r, arrays


RINGUP_US = 5.0  # after the last wavefront arrives, before the body is steady
PICKUP_ITERATIONS = 3  # dither_average: average, estimate the pickup, remove it, repeat


def emission_window_intensity(arrays: dict, timing: ShotTiming, *, frequency_kHz: float,
                              rho_c: float = RHO_C_WATER) -> dict:
    """Pulse-average intensity of the steady body, for points with no clean window.

    Close to the array (the 11 mm plane) transmission is still going on for
    most of the arrival, so the pickup-free clean window holds under 3 cycles.
    Here the body is taken over the whole steady part of the arrival, from
    RINGUP_US after the last wavefront arrives to 3 us before the first one
    stops, on the band-passed pressure. Pickup is in the same band, so its
    power, measured between the start of emission and the first arrival
    (pickup, no sound yet), is subtracted for the part of the window during
    which an element is still transmitting. This assumes the pickup and the
    sound are uncorrelated, which they are not (the pickup is locked to the
    drive), so VER-14 keeps it as a comparison only and uses
    :func:`dither_average` where the clean window is too short.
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


def needs_dither(timing: ShotTiming, frequency_kHz: float) -> bool:
    """True where the pickup-free clean window would hold under 3 cycles."""
    try:
        lo, hi = clean_pnp_window_us(duration_us=timing.duration_us, arrival_us=timing.first_arrival_us,
                                     last_arrival_us=timing.last_arrival_us, max_delay_us=timing.max_delay_us)
    except ValueError:
        return True
    return (hi - lo) * frequency_kHz / 1000.0 < MIN_WINDOW_CYCLES


def dither_average(t_us: np.ndarray, traces: list, timings: list, *, dz_mm: list, sos_m_s: float,
                   frequency_kHz: float, rho_c: float = RHO_C_WATER) -> dict:
    """Correlation-averaged body of records taken at small z offsets, free of transmit pickup.

    The pickup is electrical: it sits at the same time in every record
    whatever the hydrophone depth. The sound moves by about dz / c. Each
    record is shifted so its sound lines up with the centre record's, by
    the lag that best correlates the falling edges of the sound (after every
    element has stopped, so pickup-free); then the records are averaged. The
    sound adds in step; the pickup, now shifted by those lags, does not. With
    offsets of -1/3, 0, +1/3 wavelength its fundamental lands 120 degrees
    apart and largely cancels, and a straight-line change of the sound with
    depth cancels too. What the average does not explain, taken back in each
    record's own time, is the pickup; it is removed and the average taken
    again (PICKUP_ITERATIONS times), which also removes its harmonics.

    ``traces`` are band-passed pressure (MPa) on the common emission-frame
    axis ``t_us``; ``timings`` and ``dz_mm`` go with them; the record with
    dz = 0 is the centre. Also fits each record's steady-body phasor at the
    working frequency as sound * exp(-i w lag) + pickup: ``pickup_to_sound``
    is how big the pickup was, and ``dither_fit_residual`` how well that
    model fits (lag error, and the sound changing over the offsets).
    """
    t = np.asarray(t_us, float)
    dt = float(t[1] - t[0])
    c = timings[int(np.argmin(np.abs(dz_mm)))]
    centre = int(np.argmin(np.abs(dz_mm)))
    period = 1000.0 / frequency_kHz
    w = 2 * np.pi * frequency_kHz / 1000.0  # rad / us
    geo_us = np.array([d / (sos_m_s * 1e-3) for d in dz_mm])
    out = {"isppa_dither_w_cm2": float("nan"), "pnp_dither_mpa": float("nan"), "ppp_dither_mpa": float("nan"),
           "dither_lag_method": "", "dither_lags_us": [], "dither_geometric_us": geo_us.round(4).tolist(),
           "pickup_f0_mpa": float("nan"), "sound_f0_mpa": float("nan"), "pickup_to_sound": float("nan"),
           "dither_fit_residual": float("nan"), "dither_flag": ""}

    # Lags from the clean tails (pickup has stopped; the sound is still arriving).
    # The window covers every record's falling edge, and is tapered so where it is
    # cut (in steady sound) does not pull the lag.
    t_lo = max(max(tm.duration_us + tm.max_delay_us for tm in timings) + 1.0,
               min(tm.first_arrival_us + tm.duration_us for tm in timings) - period)
    t_hi = max(tm.last_arrival_us + tm.duration_us for tm in timings) + period
    tail = (t >= t_lo) & (t <= t_hi)
    max_shift = int(np.ceil((np.max(np.abs(geo_us)) + period / 2) / dt))
    if (t_hi - t_lo) >= 1.5 * period and tail.sum() > 8:
        taper = np.hanning(int(tail.sum()))
        lags = np.array([estimate_lag_samples(p[tail] * taper, traces[centre][tail] * taper,
                                              max_shift=max_shift) * dt for p in traces])
        out["dither_lag_method"] = "correlation"
        off = np.abs(lags - geo_us) > 0.25 * period
        if off.any():
            out["dither_flag"] = "correlated lag differs from the depth step by over a quarter period"
    else:
        lags = geo_us
        out["dither_lag_method"] = "geometric"
    out["dither_lags_us"] = lags.round(4).tolist()

    # Steady body, in the centre record's frame, clear of every record's ramps.
    pad = float(np.max(np.abs(lags)))
    lo = c.last_arrival_us + RINGUP_US + pad
    hi = c.first_arrival_us + c.duration_us - 3.0 - pad
    n_cyc = int(np.floor((hi - lo) / period))
    if n_cyc < 3 or lo < t[0] or lo + n_cyc * period > t[-1]:
        out["dither_flag"] = f"steady body under 3 cycles or outside the record ({max(hi - lo, 0) / period:.1f})"
        return out
    body = (t >= lo) & (t < lo + n_cyc * period)

    # Average with the sound lined up; then take what the average does not explain
    # (in each record's own time) as the pickup, remove it, and average again.
    pick = np.zeros_like(t)
    for _ in range(PICKUP_ITERATIONS):
        aligned = np.mean([shift_trace(p - pick, lag / dt) for p, lag in zip(traces, lags)], axis=0)
        pick = np.mean([p - shift_trace(aligned, -lag / dt) for p, lag in zip(traces, lags)], axis=0)
    ms = float(np.mean(aligned[body] ** 2))
    out["isppa_dither_w_cm2"] = ms * 1e12 / rho_c / 1e4
    neg = windowed_pnp(t, aligned, (lo, lo + n_cyc * period), frequency_kHz=frequency_kHz)
    pos = windowed_pnp(t, -aligned, (lo, lo + n_cyc * period), frequency_kHz=frequency_kHz)
    out["pnp_dither_mpa"], out["ppp_dither_mpa"] = float(neg["median"]), float(pos["median"])

    # Phasor check: R_j = S exp(-i w lag_j) + P over the same raw-time body.
    e = np.exp(-1j * w * t[body])
    R = np.array([2.0 * np.mean(p[body] * e) for p in traces])
    M = np.column_stack([np.exp(-1j * w * lags), np.ones(len(traces))])
    (S, P), *_ = np.linalg.lstsq(M, R, rcond=None)
    out["sound_f0_mpa"], out["pickup_f0_mpa"] = float(abs(S)), float(abs(P))
    out["pickup_to_sound"] = float(abs(P) / abs(S)) if abs(S) else float("nan")
    if len(traces) > 2 and abs(S):
        out["dither_fit_residual"] = float(np.linalg.norm(R - M @ np.array([S, P])) / np.sqrt(len(traces)) / abs(S))
    return out
