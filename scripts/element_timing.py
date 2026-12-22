"""Relative timing and level of every element, by firing it together with a reference element.

Why: the 21 Dec element scan found the outer elements ~60 deg ahead of the centre, but each pulse's
emission also moves ~0.2 us (sd) against the trigger, so a phase read against the trigger is noisy, and any
fixed offset between pulses of a train would look like an element's own timing. Here the timing is
read from loudness instead. For element e and reference r, three pulses:

    e alone,   e + r together,   e + r with r delayed a quarter period

|e + r|^2 = |e|^2 + |r|^2 + 2|e||r| cos(phase), and the delayed pair gives the sine. A shift of the
whole pulse cancels, so trigger jitter and pulse-position effects cannot enter.

Then whole groups fire together (centre 4 x 4, centre 6 x 6, outer ring, and a 4 x 4 at the corner):
if the array moves differently when many elements drive at once (a flexible middle, supply droop),
the group reads differently from the sum of its elements.

The hydrophone sits still at a few deep points (default z 55 mm: the centre and +/-12 mm in x and y).
Deep points give ~14 clean cycles after the drive stops, all elements at similar level, and little
sensitivity to position; several points separate a sideways offset from element timing. The firing
order is shuffled, differently on each of --orders passes, and repeated. No plane scan: under an hour.

Limits: at most 37 elements per pulse (what the clinical preset fires), the preset's voltage, 100 us
pulses, never closer than ver14_acoustic.MIN_Z_MM. The scope range is fixed for the single elements
and pairs; it can only step up, and the louder groups go last.

  python scripts/element_timing.py --session <VER-14 session, depth and align passed>
  python scripts/element_timing_analysis.py <session>

Writes <session>/element_timing/readings.csv (one row per pulse) and plan.json. Resumes.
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


def _element_scan():
    if "element_scan" in sys.modules:
        return sys.modules["element_scan"]
    spec = importlib.util.spec_from_file_location("element_scan", Path(__file__).with_name("element_scan.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["element_scan"] = mod
    spec.loader.exec_module(mod)
    return mod


es = _element_scan()
v14 = es.v14
from openlifu_verification.preset_foci import Preset, element_positions_mm, load_preset  # noqa: E402

logger = logging.getLogger("element_timing")
MAX_ACTIVE = 37     # the most elements any row of the clinical preset fires
PER_TRAIN = 5       # elements per train: 5 x 3 pulses + the reference alone = 16


def groups(pos: np.ndarray) -> dict[str, list[int]]:
    m = np.abs(pos[:, :2]).max(1)
    x, y = pos[:, 0], pos[:, 1]
    g = {"centre4x4": m < 10, "centre6x6": m < 15, "outer_ring": m > 15, "corner4x4": (x > 0) & (y > 0)}
    return {k: [int(i) + 1 for i in np.where(v)[0]] for k, v in g.items()}


def make_plan(pos: np.ndarray, ref: int, orders: int, seed: int) -> list[dict]:
    """Trains of up to 16 pulses. Pulse: {kind: ref|single|pair|pair90|group, element, elements}."""
    trains = []
    for o in range(orders):
        rng = np.random.default_rng(seed + o)
        els = [int(e) for e in rng.permutation([e for e in range(1, len(pos) + 1) if e != ref])]
        for i in range(0, len(els), PER_TRAIN):
            p = [dict(kind="ref", element=ref, elements=[ref])]
            for e in els[i:i + PER_TRAIN]:
                p += [dict(kind="single", element=e, elements=[e]), dict(kind="pair", element=e, elements=[e, ref]),
                      dict(kind="pair90", element=e, elements=[e, ref])]
            trains.append(dict(order=o, part="elements", pulses=[p[j] for j in rng.permutation(len(p))]))
    rng = np.random.default_rng(seed + 1000)
    gp = [dict(kind="ref", element=ref, elements=[ref])] * 2
    for name, e in groups(pos).items():
        gp += [dict(kind="group", element=0, name=name, elements=e)] * 3
    trains.append(dict(order=orders, part="groups", pulses=[gp[j] for j in rng.permutation(len(gp))]))
    return trains


def train_preset(base: Preset, train: dict, ref: int, tag: str) -> Preset:
    n = len(train["pulses"])
    apod = np.zeros((n, base.apodization.shape[1]))
    delays = np.zeros_like(apod)
    for i, p in enumerate(train["pulses"]):
        if len(p["elements"]) > MAX_ACTIVE:
            raise SystemExit(f"{len(p['elements'])} elements in one pulse; the clinical preset fires at most {MAX_ACTIVE}")
        apod[i, np.array(p["elements"]) - 1] = 1.0
        if p["kind"] == "pair90":
            delays[i, ref - 1] = 0.25 / (base.frequency_khz * 1e3)
    data = {k: v for k, v in base.data.items() if k != "analysis"}
    data.update(label=f"element timing {tag}", delays=delays.tolist(), apodization=apod.tolist(), pulse_count=n,
                derived_from_sha256=base.sha256)
    return Preset(path=f"{base.path}#timing-{tag}", sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
                  data=data, delays_s=delays, apodization=apod)


def _fake_world(args):
    """The fake tank with a bowed face (outer elements nearer the hydrophone) and emission jitter."""
    class W(v14.FakePresetWorld):
        def _row(self, k, t, h, v_out):
            super()._row(k, t - self.rng.normal(0, args.fake_jitter_ns * 1e-3), h, v_out)
    w = W(args)
    r2 = (w.P[:, :2] ** 2).sum(1) / 17.5 ** 2
    w.P = w.P.copy()
    w.P[:, 2] += args.fake_bow_mm * r2
    return w


def run(parts, args, step):
    soniq, tx, preset, v_per_mpa = parts
    ctx = v14.Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = v14.session_state(Path(args.session))
    if not args.fake and not (st.get("depth_ok") and st.get("tilt_ok")):
        raise SystemExit("element_timing needs a session that has passed `depth` and `align`")
    if args.z < max(v14.MIN_Z_MM, 30.0):
        raise SystemExit("element_timing needs a deep point (z >= 30 mm) so every element reads well")
    ctx.set_averages(1)
    pos = element_positions_mm()
    plan = make_plan(pos, args.ref, args.orders, args.seed)
    f = step.path / "plan.json"
    head = dict(ref=args.ref, orders=args.orders, seed=args.seed, z_mm=args.z, offset_mm=args.offset, pulse_us=args.pulse_us)
    if f.exists() and json.loads(f.read_text())["settings"] != head:
        raise SystemExit("this session already holds an element_timing run with other settings; use another session "
                         f"or move {step.path} aside")
    step.json("plan.json", dict(settings=head, voltage=ctx.voltage, sos_m_s=ctx.sos, frequency_khz=ctx.frequency_khz, trains=plan))
    d, a = args.offset, args.z
    points = [(0.0, 0.0, a), (d, 0.0, a), (-d, 0.0, a), (0.0, d, a), (0.0, -d, a)]
    out = step.path / "readings.csv"
    done = {(int(r["train"]), int(r["point"]), int(r["repeat"])) for r in v14.read_csv(out)} if out.exists() else set()
    n, _ = v14.whole_cycles(args.pulse_us, preset.frequency_khz)
    drive_us = n * 1000.0 / preset.frequency_khz
    T = args.train_interval_ms * 1e3
    todo = len(plan) * len(points) * args.repeats - len(done)
    logger.info("element timing: %d trains x %d points x %d repeats: %d records left, about %.0f min", len(plan), len(points),
                args.repeats, todo, (todo * 7.6 + len(plan) * 15) / 60)
    rows, taken = [], 0
    for j, tr in enumerate(plan):
        if all((j, q, r) in done for q in range(len(points)) for r in range(args.repeats)):
            continue
        pp = train_preset(preset, tr, args.ref, f"{j}")
        ctx.preset, ctx.loaded = pp, None
        if j == 0 or taken == 0:
            ctx.vdiv = args.vdiv
        v14.prepare_record(ctx, duration_us=args.pulse_us, z_max_mm=a, train=True)
        for q, h in enumerate(points):
            soniq.move_abs(x=h[0], y=h[1], z=h[2])
            for r in range(args.repeats):
                if (j, q, r) in done:
                    continue
                ctx.load_train(args.pulse_us)
                far = math.hypot(math.hypot(abs(h[0]) + es.FACE_HALF_MM, abs(h[1]) + es.FACE_HALF_MM), h[2]) / (ctx.sos * 1e-3)
                wf, cap = v14.capture_ranged(ctx, [(k * T - 1.0, k * T + drive_us + far + 5.0) for k in range(len(tr["pulses"]))])
                lo, hi = es.tail_window_us(h, drive_us, ctx.sos, ctx.start_margin_us)
                lo += float(pp.delays_s.max() * 1e6)
                for k, p in enumerate(tr["pulses"]):
                    seg = v14.segment(wf, k + 1, T, args.transmit_delay_us)
                    t = seg.time_from_trigger_us() - args.transmit_delay_us
                    A = es.lockin(t, seg.volts, ctx.frequency_khz, lo, hi) / v_per_mpa * 1e3
                    rows.append(dict(train=j, order=tr["order"], point=q, repeat=r, slot=k + 1, kind=p["kind"], element=p["element"],
                                     name=p.get("name", ""), n_on=len(p["elements"]), x_mm=h[0], y_mm=h[1], z_mm=h[2],
                                     vdiv=seg.volts_per_div, amp_kpa=abs(A), phase_deg=math.degrees(np.angle(A)),
                                     tail_lo_us=lo, tail_hi_us=hi, fires=cap["fires"]))
                soniq.idle()
                taken += 1
                v14.write_csv(out, rows, append=True)
                rows = []
        logger.info("train %d of %d done", j + 1, len(plan))
    logger.info("element timing complete. Next: python scripts/element_timing_analysis.py %s", args.session)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--session", required=True)
    p.add_argument("--ref", type=int, default=36, help="reference element (channel); 36 is next to the centre")
    p.add_argument("--z", type=float, default=55.0, help="depth of the measuring points, mm")
    p.add_argument("--offset", type=float, default=12.0, help="sideways offset of the four outer points, mm")
    p.add_argument("--orders", type=int, default=2, help="passes over all elements, each in its own random order")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pulse-us", type=float, default=100.0)
    p.add_argument("--vdiv", type=float, default=0.005)
    p.add_argument("--fake-bow-mm", type=float, default=0.0, help="--fake only: face height at 17.5 mm radius")
    p.add_argument("--fake-jitter-ns", type=float, default=200.0, help="--fake only")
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
    preset = load_preset(a14.preset or st.get("preset_path"))
    if st.get("preset_sha256") not in (None, preset.sha256):
        raise SystemExit("this session was started with a different preset file (sha256 differs)")
    step = v14.Step(session, "element_timing", a14)
    world = _fake_world(a14) if a14.fake else None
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
                    run((soniq, tx, preset, v_per_mpa), a14, step)
                finally:
                    tx.stop()
    finally:
        step.close()


if __name__ == "__main__":
    main()
