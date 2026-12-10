"""Learn a plane-wave pulse template for the matched-filter depth calibration.

Run on the ``raw/depth_cal_plane_wave.npz`` files of several runs taken
in a known-good tank (normal focus depth and pressure) at one frequency,
with the standard 8 us plane-wave burst:

    python scripts/learn_plane_wave_pulse.py --frequency 400 \
        --out openlifu_verification/assets/plane_wave_pulse_400kHz.json \
        reports/*/raw/depth_cal_plane_wave.npz

Model: the hydrophone on axis at depth z receives
``sum_i p(t - r_i(z)/c) / r_i(z)``. Starting from each run's onset-picker
depth, the script alternates between fitting the single-element pulse
``p`` to all runs (regularized least squares) and re-fitting each run's
depth with that pulse. The time origin is then set so the runs' mean
matched-filter depth equals their mean onset-picker depth (or
``--pin-mm``).

That origin is late. At the plane wave's first arrival only the four
central elements contribute, so the pulse's weak first half-cycle is
lost in the noise and the onset pick (and the learned pulse, which starts
there) begins after the true first motion. With ``--focused`` the
origin is instead set from each run's focused shot
(``raw/depth_cal_focused.npz``, next to the plane-wave file), where all
elements arrive together: the template, with the focused firing delays,
is fitted to the main focused arrival, and the time by which the trace
leaves the noise before the template's start is added to ``t0_us``. At
400 kHz that is about 0.56 us (0.84 mm shallower depths).

It prints each run's correlation and depth. Every training run should
match at r >= 0.95; check the result on runs that were not used for
training before shipping the template.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openlifu_verification.plane_wave_match import (  # noqa: E402
    PlaneWaveTemplate, match_plane_wave_depth,
)


def _grid_positions(n=8, pitch_mm=5.0):
    e = (np.arange(n) - (n - 1) / 2) * pitch_mm
    return np.c_[np.repeat(e, n), np.tile(e, n), np.zeros(n * n)]


def _operator(t, z, pos, c, tp):
    """Matrix A with (A @ p)(t) = sum_i p(t - r_i/c) / r_i, p on grid tp."""
    dt = tp[1] - tp[0]
    r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + (z - pos[:, 2]) ** 2)
    A = np.zeros((t.size, tp.size))
    rows = np.arange(t.size)
    for ri in r:
        u = (t - ri / c - tp[0]) / dt
        k = np.floor(u).astype(int)
        fr = u - k
        ok = (k >= 0) & (k < tp.size - 1)
        A[rows[ok], k[ok]] += (1 - fr[ok]) / ri
        A[rows[ok], k[ok] + 1] += fr[ok] / ri
    return A


def _focused_gap_us(tpl, npz, pos, c, *, window_us=(-3.0, 8.0),
                    span_mm=3.0, noise_k=10.0):
    """Fit ``tpl`` to a focused shot; return ``(gap_us, r, z_mm)``,
    where ``gap_us`` is how long before the template's start the trace
    leaves the noise (its first motion)."""
    with np.load(npz) as d:
        t, y = d["t_us"].astype(float), d["mean_trace"].astype(float)
        zf, z0 = float(d["z_focus_mm"]), float(d["distance_mm"])
        max_delay = float(d["max_delay_us"])
    rf = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + zf ** 2)
    delays = (rf.max() - rf) / c
    if abs(delays.max() - max_delay) > 0.05:
        raise ValueError(f"{npz}: focus delays don't match the 8x8 grid "
                         f"({delays.max():.3f} vs {max_delay:.3f} us)")
    tp = tpl.t0_us + tpl.dt_us * np.arange(tpl.pulse.size)

    def model(tt, z):
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + z ** 2)
        u = tt[None, :] - (delays + r / c)[:, None]
        return (np.interp(u.ravel(), tp, tpl.pulse, left=0, right=0)
                .reshape(u.shape) / r[:, None]).sum(axis=0)

    best = (-2.0, z0)
    for z in np.arange(z0 - span_mm, z0 + span_mm, 0.01):
        t_ref = delays.max() + z / c
        m = (t >= t_ref + window_us[0]) & (t <= t_ref + window_us[1])
        a, b = model(t[m], z), y[m]
        a, b = a - a.mean(), b - b.mean()
        r = float(a @ b / np.sqrt((a @ a) * (b @ b)))
        if r > best[0]:
            best = (r, float(z))
    r_fit, z_fit = best
    t_start = float((delays + np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2
                                      + z_fit ** 2) / c).min()) + tpl.t0_us
    pre = t < t_start - 8.0
    y = y - float(np.mean(y[pre]))
    noise = float(np.std(y[pre]))
    i = int(np.argmax((t > t_start - 3.0) & (np.abs(y) > noise_k * noise)))
    j = i
    while j > 0 and np.sign(y[j - 1]) == np.sign(y[i]) and abs(y[j - 1]) > noise:
        j -= 1
    return t_start - float(t[j]), r_fit, z_fit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("--frequency", type=float, required=True, help="kHz")
    ap.add_argument("--duration-us", type=float, default=8.0)
    ap.add_argument("--nominal-mm", type=float, default=50.0,
                    help="depth the window is set around (default 50)")
    ap.add_argument("--window-us", type=float, nargs=2, default=(26.0, 112.0),
                    help="trace window fitted, for a hydrophone at --nominal-mm")
    ap.add_argument("--pulse-us", type=float, default=80.0,
                    help="pulse length learned")
    ap.add_argument("--smooth", type=float, default=3e-2,
                    help="second-difference regularization weight")
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--pin-mm", type=float, default=None,
                    help="mean true depth of the runs (default: mean onset depth)")
    ap.add_argument("--focused", action="store_true",
                    help="set the time origin from each run's focused shot "
                         "(raw/depth_cal_focused.npz) instead of the onset pick")
    ap.add_argument("--min-correlation", type=float, default=0.85)
    ap.add_argument("--sos", type=float, default=1490.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.focused and a.pin_mm is not None:
        ap.error("--focused and --pin-mm both set the time origin; use one")

    c = a.sos * 1e-3
    pos = _grid_positions()
    lo, hi = a.window_us
    runs = []
    for f in a.npz:
        with np.load(f) as d:
            t, y = d["t_us"], d["mean_trace"]
            z0 = float(d["onset_distance_mm"] if "onset_distance_mm" in d
                       else d["distance_mm"])
            delay = float(d["system_transmit_delay_us"]) if "system_transmit_delay_us" in d else None
        m = (t >= lo) & (t <= hi)
        runs.append(dict(name=str(f), t=t[m], y=y[m] / np.linalg.norm(y[m]),
                         z=z0, onset=z0, delay=delay))
    if len(runs) < 3:
        ap.error("need at least 3 runs")

    tp = np.arange(0.0, a.pulse_us, 0.1)
    D2 = np.diff(np.eye(tp.size), 2, axis=0) * a.smooth * np.sqrt(len(runs))
    p = None
    for it in range(a.iterations + 1):
        As = [_operator(r["t"], r["z"], pos, c, tp) for r in runs]
        if p is None:
            gains = np.ones(len(runs))
        else:
            gains = [float(np.dot(A @ p, r["y"]) / max(np.dot(A @ p, A @ p), 1e-12))
                     for A, r in zip(As, runs)]
        M = np.vstack([g * A for g, A in zip(gains, As)] + [D2])
        b = np.concatenate([r["y"] for r in runs] + [np.zeros(D2.shape[0])])
        p = np.linalg.lstsq(M, b, rcond=None)[0]
        p /= np.abs(p).max()
        tpl = PlaneWaveTemplate(a.frequency, a.duration_us, 0.1, 0.0, p, a.sos,
                                window_rel_us=(lo - a.nominal_mm / c, hi - a.nominal_mm / c))
        for r in runs:
            res = match_plane_wave_depth(r["t"], r["y"], pos, tpl, z_lo_mm=r["z"] - 3,
                                         z_hi_mm=r["z"] + 3, window_us=(lo, hi), sos_m_per_s=a.sos)
            r["z"], r["r"] = res.distance_mm, res.correlation
        print(f"iteration {it}: depth spread {np.std([r['z'] for r in runs]):.3f} mm, "
              f"min r {min(r['r'] for r in runs):.3f}")

    target = a.pin_mm if a.pin_mm is not None else float(np.mean([r["onset"] for r in runs]))

    def mean_depth(shift):
        tpl_s = PlaneWaveTemplate(a.frequency, a.duration_us, 0.1, -shift, p, a.sos,
                                  window_rel_us=(lo - a.nominal_mm / c, hi - a.nominal_mm / c))
        zs = [match_plane_wave_depth(r["t"], r["y"], pos, tpl_s,
                                     z_lo_mm=a.nominal_mm - 10, z_hi_mm=a.nominal_mm + 10,
                                     window_us=(lo, hi), sos_m_per_s=a.sos).distance_mm
              for r in runs]
        return float(np.mean(zs)) - target, zs

    s0 = (target - np.mean([r["z"] for r in runs])) / c
    s1 = s0 * 1.05 + 1e-3
    f0, f1 = mean_depth(s0)[0], mean_depth(s1)[0]
    for _ in range(6):
        if abs(f1) < 1e-4 or f1 == f0:
            break
        s0, s1, f0 = s1, s1 - f1 * (s1 - s0) / (f1 - f0), f1
        f1 = mean_depth(s1)[0]
    _, zs = mean_depth(s1)
    for r, z in zip(runs, zs):
        print(f"  {r['name']}: r={r['r']:.3f}  matched {z:.2f} mm  onset {r['onset']:.2f} mm")

    rel = (lo - a.nominal_mm / c, hi - a.nominal_mm / c)
    keep = np.flatnonzero(np.abs(p) > 1e-4)
    p = p[keep[0]:]
    t0 = float(tp[keep[0]] - s1)
    origin = f"time origin pinned to mean depth {target:.3f} mm"
    if a.focused:
        tpl0 = PlaneWaveTemplate(a.frequency, a.duration_us, 0.1, t0, p, a.sos)
        gaps = []
        for r in runs:
            fz = Path(r["name"]).with_name("depth_cal_focused.npz")
            if not fz.exists():
                print(f"  {fz}: missing, skipped")
                continue
            g, rf, zf = _focused_gap_us(tpl0, fz, pos, c)
            print(f"  {fz}: focused fit r={rf:.3f} at {zf:.2f} mm, "
                  f"first motion {g:.2f} us before the template start")
            if rf < 0.95:
                print("    (fit below 0.95, not used)")
                continue
            gaps.append(g)
        if not gaps:
            ap.error("--focused: no usable depth_cal_focused.npz next to the inputs")
        t0 += float(np.mean(gaps))
        origin = (f"time origin from the first motion in {len(gaps)} focused "
                  f"shots ({np.mean(gaps):.3f} +/- {np.std(gaps):.3f} us before "
                  f"the plane-wave onset scale, {np.mean(gaps) * c:.2f} mm)")
        print(f"time origin moved {np.mean(gaps):.3f} us later: matched depths "
              f"{np.mean(gaps) * c:.2f} mm shallower than the onset scale")
    delays = {r["delay"] for r in runs if r["delay"] is not None}
    out = {
        "frequency_kHz": a.frequency, "duration_usec": a.duration_us, "dt_us": 0.1,
        "t0_us": round(t0, 5), "sos_m_per_s": a.sos,
        "system_transmit_delay_us": delays.pop() if len(delays) == 1 else None,
        "min_correlation": a.min_correlation,
        "window_rel_us": [round(v, 3) for v in rel],
        "source": (f"Learned {datetime.date.today().isoformat()} by "
                   f"scripts/learn_plane_wave_pulse.py from {len(runs)} runs; "
                   f"{origin}."),
    }
    txt = json.dumps(out, indent=1)[:-2]
    txt += ',\n "pulse": [' + ", ".join(f"{v:.5g}" for v in p) + "]\n}\n"
    a.out.write_text(txt)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
