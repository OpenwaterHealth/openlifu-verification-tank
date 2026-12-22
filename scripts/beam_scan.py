"""Blind beam test: scan 16 steered beams the array model has never seen, with its predictions locked first.

One train fires 16 beams (three apertures, several focus points), so every point reads them all:
  block      6 x 6 solid block (36 elements): neighbours load each other most
  checker    checkerboard (32): no two adjacent elements fire, so no neighbour loading
  ring       outer ring (28): edge elements and the corners
Planes: x-z and y-z through the axis, and x-y at two depths. Default 1,178 points, about 2.5 h.

Before the first record it writes predictions.npz for every model in beam_models.json, at the exact scan
points, delays, voltage and sound speed of this session, and their hash to plan.json. The analysis refuses
a session whose predictions changed. --dry-run stops there: nothing is moved or fired.

Limits: at most 37 elements per pulse (as the clinical preset), the preset's voltage range, 100 us pulses,
z >= 9 mm, and no beam predicted above the preset's own highest focal pressure by more than 10 %.

  python scripts/beam_scan.py --session <VER-14 session, depth and align passed> [--dry-run]
  python scripts/beam_scan_analysis.py <session>

Writes <session>/beam_scan/. Resumes where it stopped.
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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


es = _load("element_scan")
bm = _load("beam_model")
v14 = es.v14
from openlifu_verification.preset_foci import Preset, element_positions_mm, load_preset  # noqa: E402

logger = logging.getLogger("beam_scan")
MAX_ACTIVE = 37
PRESSURE_MARGIN = 1.10
REF_TOL_DB = 1.0
REF_POINT = (0.0, 0.0, 35.0)
BEAMS = [("block", (0, 0, 30)), ("block", (0, 0, 50)), ("block", (10, 0, 35)), ("block", (0, 10, 35)), ("block", (15, 0, 35)),
         ("block", (10, 10, 35)), ("block", (-12, 8, 50)),
         ("checker", (0, 0, 30)), ("checker", (0, 0, 50)), ("checker", (10, 0, 35)), ("checker", (10, 10, 35)),
         ("checker", (-12, 8, 50)),
         ("ring", (0, 0, 30)), ("ring", (0, 0, 50)), ("ring", (10, 0, 35)), ("ring", (15, 0, 35))]


# ---------------------------------------------------------------- beams
def apertures(pos: np.ndarray) -> dict[str, np.ndarray]:
    m = np.abs(pos[:, :2]).max(1)
    ij = np.round((pos[:, :2] - pos[:, :2].min(0)) / 5.0).astype(int)
    return {"block": m < 15, "checker": ij.sum(1) % 2 == 0, "ring": m > 15}


def beam_preset(base: Preset, pos: np.ndarray, sos_m_s: float) -> Preset:
    ap = apertures(pos)
    apod = np.array([ap[a] for a, _ in BEAMS], float)
    if apod.sum(1).max() > MAX_ACTIVE:
        raise SystemExit(f"a beam fires more than {MAX_ACTIVE} elements")
    delays = np.zeros_like(apod)
    for i, (_, f) in enumerate(BEAMS):
        on = apod[i] > 0
        R = np.linalg.norm(np.array(f, float) - pos, axis=1)
        delays[i, on] = (R[on].max() - R[on]) * 1e-3 / sos_m_s
    data = {k: v for k, v in base.data.items() if k != "analysis"}
    data.update(label="blind beam test", delays=delays.tolist(), apodization=apod.tolist(), pulse_count=len(BEAMS),
                beams=[dict(aperture=a, focus_mm=list(f)) for a, f in BEAMS], derived_from_sha256=base.sha256)
    return Preset(path=f"{base.path}#beams", sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
                  data=data, delays_s=delays, apodization=apod)


def check_pressure(base: Preset, beams: Preset, pos, voltage: float, sos: float, model: dict) -> tuple[float, float]:
    """Highest predicted pressure of the beams against the clinical preset's, both from the primary model."""
    def peak(p, span):
        x = np.arange(-span, span + 0.1, 2.0); z = np.arange(10.0, 66.0, 3.0)
        g = np.stack(np.meshgrid(x, x, z, indexing="ij"), -1).reshape(-1, 3)
        return float(bm.predict(model, g, pos, p.delays_s, p.apodization, voltage, sos).max())
    new, ref = peak(beams, 18.0), peak(base, 18.0)
    if new > PRESSURE_MARGIN * ref:
        raise SystemExit(f"a beam is predicted at {new:.3f} MPa, above the clinical preset's {ref:.3f} MPa by more than "
                         f"{100 * (PRESSURE_MARGIN - 1):.0f} %")
    return new, ref


# ---------------------------------------------------------------- points
def scan_points(half: float, step: float, xy_step: float, z_xy) -> list[dict]:
    pts = []
    ax = np.round(np.arange(-half, half + 1e-9, step), 6)
    for plane in ("xz", "yz"):
        for j, z in enumerate(np.arange(65.0, 9.9, -5.0)):
            for u in (ax if j % 2 == 0 else ax[::-1]):
                pts.append(dict(plane=plane, x=float(u) if plane == "xz" else 0.0, y=float(u) if plane == "yz" else 0.0, z=float(z)))
    ax = np.round(np.arange(-half, half + 1e-9, xy_step), 6)
    for z in z_xy:
        for j, y in enumerate(ax):
            for x in (ax if j % 2 == 0 else ax[::-1]):
                pts.append(dict(plane=f"xy{z:g}", x=float(x), y=float(y), z=float(z)))
    return pts


def steady_window_us(h, delays_us, pos_on, drive_us: float, sos: float, margin: float) -> tuple[float, float]:
    """All of the beam's elements have arrived, and none has stopped arriving (emission frame of the pulse)."""
    t = np.asarray(delays_us) + np.linalg.norm(pos_on - np.asarray(h), axis=1) / (sos * 1e-3)
    return float(t.max() + max(margin, 5.0)), float(t.min() + drive_us - 1.0)


def write_predictions(path: Path, pts, pos, preset: Preset, voltage: float, sos: float) -> str:
    h = np.array([(p["x"], p["y"], p["z"]) for p in pts])
    out = {name: bm.predict(m, h, pos, preset.delays_s, preset.apodization, voltage, sos).astype(np.float32)
           for name, m in bm.load_models().items()}
    np.savez(path, points=h, plane=np.array([p["plane"] for p in pts]), **out)
    return predictions_hash(path)


def models_hash(models: dict) -> str:
    return hashlib.sha256(json.dumps(models, sort_keys=True).encode()).hexdigest()


def predictions_hash(path: Path) -> str:
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- scan
def read_beams(ctx, h, pp: Preset, pos, *, keep: bool, tag: dict) -> list[dict]:
    a = ctx.args
    ctx.load_train(a.pulse_us)
    T = a.train_interval_ms * 1e3
    n, _ = v14.whole_cycles(a.pulse_us, pp.frequency_khz)
    drive_us = n * 1000.0 / pp.frequency_khz
    far = math.hypot(math.hypot(abs(h[0]) + es.FACE_HALF_MM, abs(h[1]) + es.FACE_HALF_MM), h[2]) / (ctx.sos * 1e-3)
    d_max = float(pp.delays_s.max() * 1e6)
    wf, cap = v14.capture_ranged(ctx, [(k * T - 1.0, k * T + drive_us + d_max + far + 5.0) for k in range(pp.n_foci)])
    rows = []
    for k in range(pp.n_foci):
        seg = v14.segment(wf, k + 1, T, a.transmit_delay_us)
        t = seg.time_from_trigger_us() - a.transmit_delay_us
        on = pp.apodization[k] > 0
        lo, hi = steady_window_us(h, pp.delays_s[k][on] * 1e6, pos[on], drive_us, ctx.sos, ctx.start_margin_us)
        A = es.lockin(t, seg.volts, ctx.frequency_khz, lo, hi) / ctx.v_per_mpa
        pre = seg.volts[(t > -18.0) & (t < -1.0)]
        rows.append({**tag, "beam": k, "x_mm": h[0], "y_mm": h[1], "z_mm": h[2], "amp_mpa": abs(A), "re_mpa": A.real, "im_mpa": A.imag,
                     "noise_mpa_rms": float(np.std(pre)) / ctx.v_per_mpa, "win_lo_us": lo, "win_hi_us": hi,
                     "vdiv": seg.volts_per_div, "fires": cap["fires"]})
    if keep:
        ctx.step.add_shot(wf, {**tag, "mode": "beam_train", "position": h, "interval_us": T, "drive_us": drive_us, "capture": cap,
                               "dt_us": wf.dt_us, "t_first_us": float(wf.time_from_trigger_us()[0] - a.transmit_delay_us)})
    ctx.soniq.idle()
    return rows


def reference(ctx, step, pp, pos, first, tag: str):
    ctx.soniq.move_abs(x=REF_POINT[0], y=REF_POINT[1], z=REF_POINT[2])
    rows = read_beams(ctx, REF_POINT, pp, pos, keep=False, tag=dict(point=-1, plane="ref"))
    amp = np.array([r["amp_mpa"] for r in rows])
    first = amp if first is None else first
    ok = first > 0.3 * first.max()
    change = float(np.median(20 * np.log10(amp[ok] / first[ok])))
    v14.write_csv(step.path / "ref_check.csv", [dict(tag=tag, time=time.strftime("%H:%M:%S"), change_db=change, n_beams=int(ok.sum()),
                                                     **{f"beam{i}": float(a) for i, a in enumerate(amp)})], append=True)
    if not abs(change) <= REF_TOL_DB:
        raise SystemExit(f"STOPPED: the reference point reads {change:+.2f} dB against the start of the scan (limit {REF_TOL_DB:g} dB): "
                         "the measuring chain changed (bubble, drive, scope range). Fix it and run the same command again; it resumes.")
    return first


def plan(ctx, preset, args, step) -> tuple[Preset, list[dict], np.ndarray]:
    pos = element_positions_mm()
    pts = scan_points(args.half, args.step_mm, args.xy_step_mm, args.z_xy)
    if min(p["z"] for p in pts) < v14.MIN_Z_MM:
        raise SystemExit(f"a plane is closer to the face than {v14.MIN_Z_MM:g} mm")
    settings = dict(half=args.half, step_mm=args.step_mm, xy_step_mm=args.xy_step_mm, z_xy=list(args.z_xy), pulse_us=args.pulse_us)
    f = step.path / "plan.json"
    if f.exists():
        old = json.loads(f.read_text())
        same = old["settings"] == settings and old["voltage"] == ctx.voltage and old["preset_sha256"] == preset.sha256 and \
            abs(old["sos_m_s"] - ctx.sos) < 0.01
        if not same:
            raise SystemExit("this session already holds a beam scan with other settings, voltage or sound speed; use a new session "
                             f"or move {step.path} aside")
        if predictions_hash(step.path / "predictions.npz") != old["predictions_sha256"]:
            raise SystemExit("predictions.npz changed since it was locked; this session is no longer blind")
        return beam_preset(preset, pos, old["sos_m_s"]), pts, pos
    pp = beam_preset(preset, pos, ctx.sos)
    models = bm.load_models()
    primary = json.loads(bm.MODELS.read_text(encoding="utf-8"))["primary"]
    v14.check_train_drive(pp, ctx.voltage, args.pulse_us, ctx.args.train_interval_ms, ctx.args.train_repeat_ms)
    new, ref = check_pressure(preset, pp, pos, ctx.voltage, ctx.sos, models[primary])
    sha = write_predictions(step.path / "predictions.npz", pts, pos, pp, ctx.voltage, ctx.sos)
    step.json("plan.json", dict(settings=settings, voltage=ctx.voltage, sos_m_s=ctx.sos, preset_sha256=preset.sha256,
                                beams=pp.data["beams"], delays_s=pp.delays_s.tolist(), apodization=pp.apodization.tolist(),
                                primary=primary, models_sha256=models_hash(models),
                                predictions_sha256=sha, locked_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                                predicted_peak_mpa=new, clinical_peak_mpa=ref))
    logger.info("predictions locked (%s...): highest beam %.3f MPa, clinical preset %.3f MPa by the same model", sha[:12], new, ref)
    return pp, pts, pos


def scan(ctx, preset, args, step):
    pp, pts, pos = plan(ctx, preset, args, step)
    logger.info("beam scan: %d beams, %d points, about %.1f h", pp.n_foci, len(pts), len(pts) * 7.6 / 3600)
    if args.dry_run:
        logger.info("dry run: nothing moved or fired")
        return
    ctx.preset, ctx.loaded, ctx.vdiv = pp, None, args.vdiv
    v14.prepare_record(ctx, duration_us=args.pulse_us, z_max_mm=max(p["z"] for p in pts), train=True)
    out = step.path / "readings.csv"
    done = {int(r["point"]) for r in v14.read_csv(out)} if out.exists() else set()
    todo = [(i, p) for i, p in enumerate(pts) if i not in done]
    # after a break the first reference reading of the scan still counts
    rc = step.path / "ref_check.csv"
    first = np.array([float(v14.read_csv(rc)[0][f"beam{i}"]) for i in range(pp.n_foci)]) if rc.exists() else None
    if todo:
        first = reference(ctx, step, pp, pos, first, "start")
    t0, buf = time.perf_counter(), []
    for j, (i, p) in enumerate(todo, 1):
        ctx.soniq.move_abs(x=p["x"], y=p["y"], z=p["z"])
        buf += read_beams(ctx, (p["x"], p["y"], p["z"]), pp, pos, keep=args.keep_every > 0 and i % args.keep_every == 0,
                          tag=dict(point=i, plane=p["plane"]))
        if len(buf) >= 10 * pp.n_foci or j == len(todo):
            v14.write_csv(out, buf, append=True)
            buf = []
        if args.ref_every and j % args.ref_every == 0:
            if buf:
                v14.write_csv(out, buf, append=True)
                buf = []
            reference(ctx, step, pp, pos, first, f"after {j}")
        if j % 50 == 0:
            s = (time.perf_counter() - t0) / j
            logger.info("%d/%d points, %.0f min left (%.1f s per point)", j, len(todo), s * (len(todo) - j) / 60, s)
    if todo:
        reference(ctx, step, pp, pos, first, "end")
    if step.records:
        v14.save_records(step.path / f"records{len(list(step.path.glob('records*.npz'))):02d}.npz", step.records, step.meta)
        step.records, step.meta = [], []
    logger.info("beam scan complete. Next: python scripts/beam_scan_analysis.py %s", args.session)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--session", required=True)
    p.add_argument("--dry-run", action="store_true", help="lock the plan and predictions, then stop")
    p.add_argument("--half", type=float, default=24.0, help="half-width of every plane, mm")
    p.add_argument("--step-mm", type=float, default=2.0, help="lateral step of the x-z and y-z planes (z step 5 mm)")
    p.add_argument("--xy-step-mm", type=float, default=3.0)
    p.add_argument("--z-xy", type=float, nargs="+", default=[35.0, 50.0], help="depths of the x-y planes")
    p.add_argument("--pulse-us", type=float, default=100.0)
    p.add_argument("--vdiv", type=float, default=0.02, help="scope range, V/div (steps up only)")
    p.add_argument("--keep-every", type=int, default=25)
    p.add_argument("--ref-every", type=int, default=150)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args, rest = build_parser().parse_known_args(argv)
    a14 = v14.build_parser().parse_args(["maps", "--session", args.session, "--mode", "train", "--vdiv", str(args.vdiv), *rest])
    for k, v in vars(args).items():
        setattr(a14, k, v)
    a14.autorange_down, a14.allow_full_drive, a14.foci_list = False, True, []
    v14.sd.STOP_BELOW_BITS = None if a14.allow_low_bits else 12
    logging.basicConfig(level=logging.DEBUG if a14.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = Path(args.session)
    st = v14.session_state(session)
    if not a14.fake and not (st.get("depth_ok") and st.get("tilt_ok")):
        raise SystemExit("beam_scan needs a session that has passed `depth` and `align`")
    preset = load_preset(a14.preset or st.get("preset_path"))
    if st.get("preset_sha256") not in (None, preset.sha256):
        raise SystemExit("this session was started with a different preset file (sha256 differs)")
    step = v14.Step(session, "beam_scan", a14)
    if args.dry_run:   # no instruments: the plan needs only the session's own numbers
        try:
            scan(v14.Ctx(None, None, a14, preset, float("nan"), step), preset, a14, step)
        finally:
            step.close()
        return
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
            tx = es._fake_transmitter(a14, world) if a14.fake else v14.PresetTransmitter(a14)
            with tx:
                try:
                    v14.check_tilt("maps", st)
                    ctx = v14.Ctx(soniq, tx, a14, preset, v_per_mpa, step)
                    ctx.set_averages(1)
                    scan(ctx, preset, a14, step)
                finally:
                    tx.stop()
    finally:
        step.close()


if __name__ == "__main__":
    main()
