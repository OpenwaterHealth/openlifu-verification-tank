"""One element at a time: a shallow plane scan for crosstalk, element size and edge radiation.

Why: the k-Wave model fit to the 18 Dec ONDA maps (kwave-onda-fit/REPORT.md, section 5) rejects
openlifu's crosstalk model (12 % of each element's drive copied onto its 4 neighbours) and wants
either ~5.6 mm effective elements or a radiating 1.5 mm border instead. The summed-sequence maps
cannot tell those apart. Driving each element alone and back-projecting a shallow plane to the face
(element_scan_analysis.py) can:

  crosstalk          separate patches on the neighbouring elements, carrying the driven element's phase
  bigger element     one wider patch, nothing on the neighbours
  radiating border   edge and corner elements' patches run past the array outline

How: a VER-14 session that has passed `depth` and `align` (so SONIQ's z is the distance from the face
and x/y = 0 is on the array axis). The transmitter holds 16 delay profiles, so the elements go in
passes of 16. Each pass loads a 16-row "preset" built from the session's clinical preset (same
voltage, frequency and module_invert): row i fires one element, all delays zero. The pass then scans
the plane with that 16-slot train (the `maps --mode train` machinery: one record per point, each slot
cut out of it). By default it scans one quadrant's 16 elements (x, y > 0 in the array frame): by the
array's symmetry they include interior, edge and corner elements, so one pass covers every kind.

Per point and element the reading is the complex amplitude at the working frequency from the record's
clean tail: after the element's drive (and its switching pickup, which sits at the same frequency)
stops and before the last steady sound has passed the hydrophone, i.e. [end of drive + start margin,
end of drive + R_min / c], with R_min the hydrophone's distance to the nearest point of the array face.
At z = 12 mm (the default) that is about 2.9 cycles with a 0.5 us start margin. Phase is relative to the emission (trigger-locked), so the
planes can be back-projected.

Safety and checks:
  * the scope range is fixed (--vdiv, no auto-range down; it steps up and retakes only on a clip),
    and capture_ranged's range-step check stays on;
  * a reference point (0, 0, z) is read at the start of each pass and every --ref-every points; a
    change of more than 1 dB (median over the pass's elements) stops the scan (14 Dec);
  * the hydrophone never goes closer than ver14_acoustic.MIN_Z_MM (9 mm) to the face.

Usage:
  python scripts/element_scan.py --session <VER-14 session> [--z 10] [--half 25] [--step 1.5]
      [--elements quadrant|all|1-16,23] [--vdiv 0.01] [any ver14_acoustic option, e.g. --transmit-delay-us]
  python scripts/element_scan.py --session <tmp> --fake ...     (simulated tank)

Writes <session>/element_scan/: plane_z<z>_p<n>.csv (one row per point and element), ref_check.csv,
elements_p<n>.json (the pass's preset rows), raw train records every --keep-every points. Resumes
where it stopped. Then run scripts/element_scan_analysis.py <session>.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _ver14():
    if "ver14_acoustic" in sys.modules:
        return sys.modules["ver14_acoustic"]
    spec = importlib.util.spec_from_file_location("ver14_acoustic", Path(__file__).with_name("ver14_acoustic.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ver14_acoustic"] = mod
    spec.loader.exec_module(mod)
    return mod


v14 = _ver14()
from openlifu_verification.preset_foci import ARRAY_XY_TO_SONIQ, Preset, element_positions_mm, load_preset  # noqa: E402

logger = logging.getLogger("element_scan")

PROFILES = 16           # the transmitter's delay profiles: elements per pass
FACE_HALF_MM = 21.35    # array outline incl. the 1.5 mm inactive border (8 x 5 mm pitch, 4.7 mm elements)
TAIL_END_GUARD_US = 0.25
REF_TOL_DB = 1.0
MIN_TAIL_CYCLES = 1.0


# ---------------------------------------------------------------- elements and presets
def parse_elements(text: str, positions_mm: np.ndarray) -> list[int]:
    """1-based channel numbers. 'quadrant': the 16 with x, y > 0 in the array frame (SONIQ frame turned
    back); 'all': 1-64; else a list like '1-16,23'."""
    t = text.strip().lower()
    if t == "all":
        return list(range(1, len(positions_mm) + 1))
    if t == "quadrant":
        xy_array = positions_mm[:, :2] @ np.linalg.inv(ARRAY_XY_TO_SONIQ).T   # SONIQ frame -> array frame
        return [int(i) + 1 for i in np.where((xy_array[:, 0] > 0) & (xy_array[:, 1] > 0))[0]]
    return v14.parse_foci(text)


def element_passes(base: Preset, elements: list[int]) -> list[Preset]:
    """Presets of up to 16 rows; row i fires elements[i] alone, all delays zero."""
    out = []
    n_el = base.apodization.shape[1]
    for p0 in range(0, len(elements), PROFILES):
        chunk = [int(e) for e in elements[p0:p0 + PROFILES]]
        apod = np.zeros((len(chunk), n_el))
        for i, e in enumerate(chunk):
            apod[i, e - 1] = 1.0
        delays = np.zeros_like(apod)
        data = {k: v for k, v in base.data.items() if k not in ("analysis",)}
        data.update(label=f"element scan: elements {chunk[0]}..{chunk[-1]}", elements=chunk,
                    delays=delays.tolist(), apodization=apod.tolist(), pulse_count=len(chunk),
                    derived_from_sha256=base.sha256)
        raw = json.dumps(data, sort_keys=True).encode()
        out.append(Preset(path=f"{base.path}#elements{chunk[0]}-{chunk[-1]}", sha256=hashlib.sha256(raw).hexdigest(),
                          data=data, delays_s=delays, apodization=apod))
    return out


# ---------------------------------------------------------------- grid and timing
def plane_points(z: float, half: float, step: float) -> list[dict]:
    """Serpentine raster over x, y in [-half, half], ``step`` apart."""
    ax = np.round(np.arange(-half, half + 1e-9, step), 6)
    pts = []
    for j, y in enumerate(ax):
        for x in (ax if j % 2 == 0 else ax[::-1]):
            pts.append({"x": float(x), "y": float(y), "z": float(z)})
    return pts


def r_min_mm(h) -> float:
    """Distance from the hydrophone to the nearest point of the array face (incl. border)."""
    dx = max(abs(h[0]) - FACE_HALF_MM, 0.0)
    dy = max(abs(h[1]) - FACE_HALF_MM, 0.0)
    return math.sqrt(dx * dx + dy * dy + h[2] * h[2])


def tail_window_us(h, drive_us: float, sos_m_s: float, start_margin_us: float) -> tuple[float, float]:
    """Clean tail (emission frame): the drive and its pickup have stopped; the steady sound is still arriving."""
    return drive_us + start_margin_us, drive_us + r_min_mm(h) / (sos_m_s * 1e-3) - TAIL_END_GUARD_US


def lockin(t_us: np.ndarray, v: np.ndarray, f_khz: float, lo: float, hi: float) -> complex:
    """Complex amplitude A at f over [lo, hi] (v ~ Re(A e^{j w t}) + offset); NaN if under a cycle."""
    s = (t_us >= lo) & (t_us <= hi)
    if s.sum() < 8 or (hi - lo) * f_khz / 1000.0 < MIN_TAIL_CYCLES - 1e-9:
        return complex("nan")
    w = 2 * np.pi * f_khz / 1000.0  # rad/us
    tt = t_us[s]
    B = np.stack([np.cos(w * tt), np.sin(w * tt), np.ones_like(tt)], 1)
    (a, b, _), *_ = np.linalg.lstsq(B, v[s], rcond=None)
    return complex(a, -b)


# ---------------------------------------------------------------- fake tank
def _fake_transmitter(args, world):
    """The fake tank's transmitter, made to radiate the element-scan rows (the stock fake uses the clinical preset)."""
    class T(v14.FakePresetTransmitter):
        def load_train(self, preset, *, voltage, duration_us, interval_ms=v14.TRAIN_INTERVAL_MS, shots=1,
                       repeat_ms=v14.TRAIN_REPEAT_MS):
            out = super().load_train(preset, voltage=voltage, duration_us=duration_us, interval_ms=interval_ms,
                                     shots=shots, repeat_ms=repeat_ms)
            self.world.preset = preset
            self.world.state["preset"] = preset
            return out
    return T(args, world)


# ---------------------------------------------------------------- acquisition
def read_point(ctx, h, pass_preset: Preset, duration_us: float, *, label: str, point: int, keep: bool,
               elements: list[int], el_pos: np.ndarray) -> list[dict]:
    ctx.load_train(duration_us)
    T = ctx.args.train_interval_ms * 1e3
    n, _ = v14.whole_cycles(duration_us, pass_preset.frequency_khz)
    f = ctx.frequency_khz
    drive_us = n * 1000.0 / pass_preset.frequency_khz
    lo, hi = tail_window_us(h, drive_us, ctx.sos, ctx.start_margin_us)
    far = math.hypot(math.hypot(abs(h[0]) + FACE_HALF_MM, abs(h[1]) + FACE_HALF_MM), h[2]) / (ctx.sos * 1e-3)
    windows = [(k * T - 1.0, k * T + drive_us + far + 5.0) for k in range(len(elements))]
    wf, cap = v14.capture_ranged(ctx, windows)
    ctx.last_wf = wf
    rows = []
    for i, e in enumerate(elements):
        seg = v14.segment(wf, i + 1, T, ctx.args.transmit_delay_us)
        t = seg.time_from_trigger_us() - ctx.args.transmit_delay_us
        a_tail = lockin(t, seg.volts, f, lo, hi)
        r_el = float(np.linalg.norm(el_pos[e - 1] - np.asarray(h)))
        a_body = lockin(t, seg.volts, f, r_el / (ctx.sos * 1e-3) + 10.0, drive_us - 1.0)  # includes the pickup
        pre = seg.volts[(t > -18.0) & (t < -1.0)]
        noise_v = float(np.std(pre)) if pre.size else float("nan")
        s = 1.0 / ctx.v_per_mpa  # V -> MPa
        rows.append({"label": label, "pass_elements": f"{elements[0]}-{elements[-1]}", "slot": i + 1, "element": e,
                     "element_x_mm": float(el_pos[e - 1, 0]), "element_y_mm": float(el_pos[e - 1, 1]),
                     "point": point, "x_mm": h[0], "y_mm": h[1], "z_mm": h[2], "vdiv": seg.volts_per_div,
                     "re_mpa": a_tail.real * s, "im_mpa": a_tail.imag * s, "amp_mpa": abs(a_tail) * s,
                     "phase_deg": float(np.degrees(np.angle(a_tail))) if np.isfinite(a_tail) else float("nan"),
                     "tail_lo_us": lo, "tail_hi_us": hi, "tail_cycles": (hi - lo) * f / 1000.0,
                     "body_amp_mpa": abs(a_body) * s, "noise_mpa_rms": noise_v * s,
                     "noise_div_rms": noise_v / seg.volts_per_div, "averages": ctx.averages,
                     "fires": cap["fires"], "record_s": round(cap["record_s"], 3)})
    if keep:
        ctx.step.add_shot(wf, {"label": label, "mode": "element_train", "point": point, "position": h,
                               "elements": elements, "interval_us": T, "drive_us": drive_us, "tail_us": [lo, hi],
                               "capture": cap, "dt_us": wf.dt_us,
                               "t_first_us": float(wf.time_from_trigger_us()[0] - ctx.args.transmit_delay_us)})
    ctx.soniq.idle()
    return rows


def reference(ctx, step_dir: Path, pass_preset, z: float, d: float, elements, el_pos, tag: str,
              first: dict | None) -> dict:
    """Read (0, 0, z); against the pass's first reading, stop on a level change over REF_TOL_DB."""
    ctx.soniq.move_abs(x=0.0, y=0.0, z=z)
    rows = read_point(ctx, (0.0, 0.0, z), pass_preset, d, label="ref", point=-1, keep=False, elements=elements,
                      el_pos=el_pos)
    amp = {r["element"]: r["amp_mpa"] for r in rows}
    noise = float(np.nanmedian([r["noise_mpa_rms"] for r in rows]))
    out = {"tag": tag, "z_mm": z, "pass_elements": rows[0]["pass_elements"], "time": time.strftime("%H:%M:%S"),
           "vdiv": rows[0]["vdiv"], "noise_mpa_rms": noise, "noise_div_rms": rows[0]["noise_div_rms"], "amp": amp}
    if first is not None:
        # the elements that read well above the noise there (at least 3 of them)
        order = sorted(amp, key=lambda e: -first["amp"][e])
        ok = [e for e in order if first["amp"][e] > 10 * noise and amp[e] > 0] or \
            [e for e in order[:3] if first["amp"][e] > 3 * noise and amp[e] > 0]
        change = float(np.median([20 * np.log10(amp[e] / first["amp"][e]) for e in ok])) if ok else float("nan")
        out["change_db"] = change
        out["n_elements"] = len(ok)
        v14.write_csv(step_dir / "ref_check.csv", [{k: v for k, v in out.items() if k != "amp"}], append=True)
        if not ok:
            logger.warning("reference point: no element reads 3x above the noise there; level not checked")
        elif not abs(change) <= REF_TOL_DB:
            raise SystemExit(f"STOPPED: the reference point (0, 0, {z:g}) reads {change:+.2f} dB against the start of this "
                             f"pass (limit +/-{REF_TOL_DB:g} dB, median over {len(ok)} elements): the measuring chain changed (bubble, drive, scope "
                             "range). Fix it and run the same command again; the scan resumes where it stopped.")
    else:
        v14.write_csv(step_dir / "ref_check.csv", [{**{k: v for k, v in out.items() if k != "amp"}, "change_db": 0.0,
                                                    "n_elements": len(amp)}], append=True)
    return out


def scan(parts, args, step):
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = v14.Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = v14.session_state(Path(args.session))
    if not args.fake and not (st.get("depth_ok") and st.get("tilt_ok")):
        raise SystemExit("element_scan needs a session that has passed `depth` and `align` (z from the face, x/y = 0 "
                         "on the array axis)")
    for z in args.z:
        if z < v14.MIN_Z_MM:
            raise SystemExit(f"z {z:g} mm is closer to the face than {v14.MIN_Z_MM:g} mm")
    ctx.set_averages(args.averages)
    el_pos = element_positions_mm()
    elements = parse_elements(args.elements, el_pos)
    if args.order_seed is not None:   # so an element's place in the train is not tied to its place on the face
        elements = [int(e) for e in np.random.default_rng(args.order_seed).permutation(elements)]
    passes = element_passes(preset, elements)
    d = args.pulse_us
    pts_all = {z: plane_points(z, args.half, args.step_mm) for z in args.z}
    n_pts = sum(len(p) for p in pts_all.values()) * len(passes)
    sps = float(st.get("seconds_per_train_record") or (v14.SECONDS_PER_RECORD + ctx.fire_period_s())) + 2.5
    logger.info("element scan: %d elements in %d pass(es) of up to %d; plane(s) z = %s mm, +/-%g mm, %g mm step: "
                "%d records, about %.1f h at %.1f s each", len(elements), len(passes), PROFILES,
                ", ".join(f"{z:g}" for z in args.z), args.half, args.step_mm, n_pts, n_pts * sps / 3600, sps)
    for z in args.z:
        pts = pts_all[z]
        cyc = [np.diff(tail_window_us(h, 0.0, ctx.sos, ctx.start_margin_us))[0] * preset.frequency_khz / 1000.0
               for h in ((0.0, 0.0, z), (args.half, args.half, z))]
        logger.info("z %g mm: clean tail %.2f cycles over the array, %.2f at the plane's corners", z, *cyc)
        if cyc[0] < 2.0:
            logger.warning("under 2 clean cycles over the array at z %g mm: the phase reading gets noisy; "
                           "consider a deeper plane", z)
        for n, pp in enumerate(passes, 1):
            els = pp.data["elements"]
            ef = step.path / f"elements_z{z:g}_p{n}.json"
            if ef.exists() and json.loads(ef.read_text())["elements"] != els:
                raise SystemExit(f"{ef.name} in this session was taken with other elements or another order; give the same "
                                 "--elements and --order-seed to resume it, or use a new session")
            step.json(ef.name, pp.data)
            ctx.preset = pp
            ctx.loaded = None
            ctx.vdiv = args.vdiv
            v14.prepare_record(ctx, duration_us=d, z_max_mm=z, train=True)
            stem = f"plane_z{z:g}_p{n}"
            csv_path = step.path / f"{stem}.csv"
            done = {int(r["point"]) for r in v14.read_csv(csv_path)} if csv_path.exists() else set()
            todo = [(i, p) for i, p in enumerate(pts) if i not in done]
            if not todo:
                logger.info("%s already complete", stem)
                continue
            logger.info("%s: elements %s, %d of %d points to take", stem, els, len(todo), len(pts))
            first = reference(ctx, step.path, pp, z, d, els, el_pos, f"{stem} start", None)
            t0, buf = time.perf_counter(), []
            step.records, step.meta = [], []
            for j, (i, p) in enumerate(todo, 1):
                soniq.move_abs(**p)
                buf += read_point(ctx, (p["x"], p["y"], p["z"]), pp, d, label=stem, point=i,
                                  keep=args.keep_every > 0 and i % args.keep_every == 0, elements=els, el_pos=el_pos)
                if len(buf) >= 20 * len(els):
                    v14.write_csv(csv_path, buf, append=True)
                    buf = []
                if args.ref_every and j % args.ref_every == 0:
                    v14.write_csv(csv_path, buf, append=True)
                    buf = []
                    reference(ctx, step.path, pp, z, d, els, el_pos, f"{stem} after {j}", first)
                if j % 50 == 0:
                    el = time.perf_counter() - t0
                    logger.info("%s: %d/%d points, %.1f min left (%.2f s per point)", stem, j, len(todo),
                                el / j * (len(todo) - j) / 60, el / j)
            v14.write_csv(csv_path, buf, append=True)
            reference(ctx, step.path, pp, z, d, els, el_pos, f"{stem} end", first)
            if step.records:
                k = len(list(step.path.glob(f"{stem}_records*.npz")))
                v14.save_records(step.path / f"{stem}_records{k:02d}.npz", step.records, step.meta)
            step.records, step.meta, step.rows = [], [], []
            logger.info("%s: %d points in %.1f min", stem, len(todo), (time.perf_counter() - t0) / 60)
    logger.info("element scan complete. Next: python scripts/element_scan_analysis.py %s", args.session)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--session", required=True)
    p.add_argument("--z", type=float, nargs="+", default=[12.0],
                   help="plane depth(s), mm from the face (>= 9; 12 gives ~2.9 clean cycles with a 0.5 us start margin)")
    p.add_argument("--half", type=float, default=25.0, help="plane half-width, mm")
    p.add_argument("--step-mm", "--grid-step", dest="step_mm", type=float, default=1.5,
                   help="grid step, mm (keep <= 1.8, half a wavelength)")
    p.add_argument("--elements", default="quadrant", help="'quadrant' (16, one pass), 'all' (64, four passes) or a list")
    p.add_argument("--order-seed", type=int, default=None, help="shuffle the firing order (default: channel order)")
    p.add_argument("--pulse-us", type=float, default=100.0, help="drive per element, us (39-40 cycles)")
    p.add_argument("--vdiv", type=float, default=0.01, help="fixed scope range, V/div (steps up only on a clip)")
    p.add_argument("--averages", type=int, default=1, help="SONIQ averages per record (> 1 needs a passed `acq`)")
    p.add_argument("--keep-every", type=int, default=25, help="save the raw train record every n points (0: none)")
    p.add_argument("--ref-every", type=int, default=150, help="re-read the reference point every n points (0: never)")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args, rest = build_parser().parse_known_args(argv)
    # everything else (scope, SONIQ, timing, --fake ...) is ver14_acoustic's, as for `maps --mode train`
    a14 = v14.build_parser().parse_args(["maps", "--session", args.session, "--mode", "train", "--vdiv", str(args.vdiv),
                                         *rest])
    for k, v in vars(args).items():
        setattr(a14, k, v)
    a14.autorange_down = False
    a14.allow_full_drive = True
    a14.foci_list = []
    v14.sd.STOP_BELOW_BITS = None if a14.allow_low_bits else 12
    logging.basicConfig(level=logging.DEBUG if a14.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    session = Path(args.session)
    session.mkdir(parents=True, exist_ok=True)
    st = v14.session_state(session)
    preset = load_preset(a14.preset or st.get("preset_path"))
    if st.get("preset_sha256") not in (None, preset.sha256):
        raise SystemExit("this session was started with a different preset file (sha256 differs)")
    step = v14.Step(session, "element_scan", a14)
    step.json(f"args_{time.strftime('%Y%m%d-%H%M%S')}.json", vars(a14))
    world = v14.FakePresetWorld(a14) if a14.fake else None
    if a14.fake and st.get("fake_stage"):
        world.soniq.pos.update({int(k): v for k, v in st["fake_stage"]["pos"].items()})
        world.soniq.label_off.update({int(k): v for k, v in st["fake_stage"]["label_off"].items()})
    soniq = v14.SoniqClient(world.soniq) if a14.fake else v14.SoniqClient(dll_path=a14.dll, host=a14.host)
    try:
        with soniq:
            soniq.call("SetXdcrFreqMHz", a14.frequency_khz / 1000.0)
            v_per_mpa = soniq.call("GetHydrophoneVperMPa")
            if not v_per_mpa or not np.isfinite(v_per_mpa):
                raise v14.SoniqError("SONIQ reports no hydrophone sensitivity at this frequency")
            info = soniq.info()
            tx = _fake_transmitter(a14, world) if a14.fake else v14.PresetTransmitter(a14)
            with tx:
                try:
                    v14.check_tilt("maps", st)
                    scan((soniq, tx, preset, v_per_mpa, info), a14, step)
                finally:
                    tx.stop()
    finally:
        step.close()


if __name__ == "__main__":
    main()
