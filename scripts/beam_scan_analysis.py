"""Score the locked predictions of beam_scan.py against what was measured.

  python scripts/beam_scan_analysis.py <session> [--out <dir>]

Two scores, both with one overall level per model shared by all 16 beams:
  blind        the predictions exactly as locked
  registered   after one rigid stage shift (at most 1.5 mm in x, y, z), shared by all beams and allowed to every
               model alike: the depth step can leave z ~1 mm off, and that is not the model's error
The pass marks apply to the registered score; the blind one is always reported beside it. Per beam:
  shape_db     rms difference over the points within 20 dB of the beam's measured peak
  level_pct    pressure near the peak (top 3 dB), measured against predicted
  focus_mm     sideways distance between measured and predicted spot (x-y plane nearest the focus)
  lobe_db      strongest lobe outside the main spot in that plane, re the peak: predicted minus measured
Pass marks (agreed 22 Dec 2026, before any scan): shape 1.5 dB per aperture, focus 1 mm, level 10 %, lobe 2 dB, and the
primary model beats the others on the block and ring beams. Writes beams.csv, summary.json and figures.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

MARKS = dict(shape_db=1.5, focus_mm=1.0, level_pct=10.0, lobe_db=2.0)
FLOOR_DB, LOBE_CLEAR_MM, REG_MAX_MM = 20.0, 8.0, 1.5


def _beam_scan():
    if "beam_scan" in sys.modules:
        return sys.modules["beam_scan"]
    spec = importlib.util.spec_from_file_location("beam_scan", Path(__file__).with_name("beam_scan.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["beam_scan"] = mod
    spec.loader.exec_module(mod)
    return mod


def load(d: Path):
    bs = _beam_scan()
    plan = json.loads((d / "plan.json").read_text())
    if bs.predictions_hash(d / "predictions.npz") != plan["predictions_sha256"]:
        raise SystemExit("predictions.npz is not the file that was locked before the scan: the test is not blind")
    with np.load(d / "predictions.npz") as z:
        pts, plane = z["points"], z["plane"].astype(str)
        pred = {k: z[k].astype(float) for k in z.files if k not in ("points", "plane")}
    M = np.full((len(pts), len(plan["beams"])), np.nan); N = np.full_like(M, np.nan)
    with open(d / "readings.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            M[int(r["point"]), int(r["beam"])] = float(r["amp_mpa"]); N[int(r["point"]), int(r["beam"])] = float(r["noise_mpa_rms"])
    return plan, pts, plane, pred, M, N


def spot_shift(xy, m, p, focus):
    """Sideways distance between the measured and predicted spots: the peak of a paraboloid fitted to the dB values at the
    same points (within 7 mm of the intended focus, same weights) for both, so the grid's coarseness cancels."""
    r = xy - np.asarray(focus)
    k = np.linalg.norm(r, axis=1) < 7.0
    if k.sum() < 7:
        return float("nan")
    x, y = r[k].T
    w = m[k] / m[k].max()
    B = np.c_[np.ones(len(x)), x, y, x * x, y * y, x * y] * w[:, None]

    def top(a):
        c = np.linalg.lstsq(B, 20 * np.log10(a[k]) * w, rcond=None)[0]
        return np.linalg.solve([[2 * c[3], c[5]], [c[5], 2 * c[4]]], -c[1:3])
    return float(np.linalg.norm(top(m) - top(p)))


def register(plan, pts, M, model, pos):
    """One rigid stage shift (dx, dy, dz; at most REG_MAX_MM each) shared by all beams, and the prediction there. The depth step
    can leave the z label ~1 mm off, which is the stage's error and not the model's."""
    from scipy.optimize import least_squares
    bm = _beam_scan().bm
    d, a = np.array(plan["delays_s"]), np.array(plan["apodization"])
    k = np.isfinite(M) & (M >= np.nanmax(M, axis=0) * 10 ** (-FLOOR_DB / 20))
    sub = np.arange(0, len(pts), max(1, len(pts) // 400))
    f = lambda o, i: bm.predict(model, pts[i] + o, pos, d, a, plan["voltage"], plan["sos_m_s"])

    def res(o):
        r = 20 * np.log10(f(o, sub) / np.where(k[sub], M[sub], 1.0))[k[sub]]
        return r - np.median(r)
    o = least_squares(res, [0.0, 0.0, 0.0], bounds=(-REG_MAX_MM, REG_MAX_MM), diff_step=0.02, x_scale=0.5, max_nfev=12).x
    return o, f(o, np.arange(len(pts)))


def score(plan, pts, plane, pred, M):
    ok = np.isfinite(M)
    db = 20 * np.log10(np.where(ok, M, 1.0))
    peak = np.where(ok, db, -np.inf).max(0)
    use = ok & (db >= peak - FLOOR_DB)
    top = ok & (db >= peak - 3.0)
    rows, scale = [], {}
    for name, P in pred.items():
        g = float(np.median((db - 20 * np.log10(P))[use & (db >= peak - 10)]))
        scale[name] = g
        E = 20 * np.log10(P) + g - db
        for b, bd in enumerate(plan["beams"]):
            zs = {q: abs(float(q[2:]) - bd["focus_mm"][2]) for q in set(plane) if q.startswith("xy")}
            q = min(zs, key=lambda k: (zs[k], k)); s = (plane == q) & ok[:, b]
            xy, m, p = pts[s, :2], M[s, b], P[s, b]
            far = np.linalg.norm(xy - np.array(bd["focus_mm"][:2]), axis=1) > LOBE_CLEAR_MM      # grating lobes can exceed the focus
            lobe = lambda a: 20 * np.log10(a[far].max() / a[~far].max()) if far.any() and (~far).any() else np.nan
            u = use[:, b]
            rows.append(dict(model=name, beam=b, aperture=bd["aperture"], focus=str(tuple(bd["focus_mm"])), shape_db=float(np.sqrt(np.mean(E[u, b] ** 2))),
                             level_pct=float(100 * (10 ** (np.median(E[top[:, b], b]) / 20) - 1)), focus_mm=spot_shift(xy, m, p, bd["focus_mm"][:2]),
                             lobe_db=float(lobe(p) - lobe(m)), n=int(u.sum())))
    return rows, scale


def summarise(rows, scale, primary):
    ap = list(dict.fromkeys(r["aperture"] for r in rows)); models = list(dict.fromkeys(r["model"] for r in rows))
    shape = {m: {a: float(np.sqrt(np.average([r["shape_db"] ** 2 for r in rows if r["model"] == m and r["aperture"] == a],
                                             weights=[r["n"] for r in rows if r["model"] == m and r["aperture"] == a]))) for a in ap} for m in models}
    mine = [r for r in rows if r["model"] == primary]
    checks = {"shape within 1.5 dB, every aperture": all(v <= MARKS["shape_db"] for v in shape[primary].values()),
              "focus within 1 mm, every beam": all(r["focus_mm"] <= MARKS["focus_mm"] for r in mine),
              "level within 10 %, every beam": all(abs(r["level_pct"]) <= MARKS["level_pct"] for r in mine),
              "lobes within 2 dB, every beam": all(abs(r["lobe_db"]) <= MARKS["lobe_db"] for r in mine)}
    # variants of the primary (same model plus measured timing) are reported, not counted as rivals
    rivals = [m for m in models if not m.startswith(primary)]
    checks["beats the other models on block and ring"] = all(shape[primary][a] < shape[m][a] for m in rivals for a in ap if a != "checker")
    return dict(primary=primary, shape_db=shape, overall_level_db=scale, checks=checks,
                worst={k: max(mine, key=lambda r: abs(r[k]))[k] for k in ("focus_mm", "level_pct", "lobe_db")})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.session) / "beam_scan"
    out = Path(a.out) if a.out else d / "analysis"; out.mkdir(parents=True, exist_ok=True)
    plan, pts, plane, pred, M, N = load(d)
    missing = int((~np.isfinite(M)).any(1).sum())
    blind = summarise(*score(plan, pts, plane, pred, M), plan["primary"])
    bs = _beam_scan(); models = bs.bm.load_models(); pos = bs.element_positions_mm()
    if bs.models_hash(models) != plan["models_sha256"]:
        raise SystemExit("beam_models.json changed since the predictions were locked; check out the version used for the scan")
    shift = {}
    for n in pred:
        shift[n], pred[n] = register(plan, pts, M, models[n], pos)
    rows, scale = score(plan, pts, plane, pred, M)
    s = summarise(rows, scale, plan["primary"])
    s.update(stage_shift_mm={n: [round(float(v), 3) for v in o] for n, o in shift.items()}, blind=blind,
             points_missing=missing, locked_at=plan["locked_at"])
    with open(out / "beams.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    _plots(plan, pts, plane, pred, M, s, out)
    print(json.dumps(s, indent=2))
    return s


def _plots(plan, pts, plane, pred, M, s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    aps = list(next(iter(s["shape_db"].values()))); w = 0.8 / len(s["shape_db"])
    for i, (m, v) in enumerate(s["shape_db"].items()):
        ax.bar(np.arange(len(aps)) + i * w, [v[k] for k in aps], w, label=m)
    ax.axhline(MARKS["shape_db"], color="k", ls="--", lw=1); ax.set_xticks(np.arange(len(aps)) + 0.4 - w / 2, aps)
    ax.set(ylabel="beam-shape error (rms dB)", title="Predictions against the scan, one shared stage shift per model (dashed: pass mark)"); ax.legend(fontsize=8)
    f.savefig(out / "shape_error.png", dpi=110); plt.close(f)
    P = pred[plan["primary"]] * 10 ** (s["overall_level_db"][plan["primary"]] / 20)
    for a in aps:
        bs = [i for i, b in enumerate(plan["beams"]) if b["aperture"] == a]
        xy = sorted({q for q in plane if q.startswith("xy")})
        f, axs = plt.subplots(2 * len(bs), 2 + len(xy), figsize=(3.6 * (2 + len(xy)), 3.2 * len(bs)), constrained_layout=True, squeeze=False)
        for r, b in enumerate(bs):
            ref = np.nanmax(M[:, b])
            for c, q in enumerate(["xz", "yz", *xy]):
                k = plane == q; u = pts[k, 1 if q == "yz" else 0]; v = pts[k, 2 if q in ("xz", "yz") else 1]
                for row, D, t in ((2 * r, M, "measured"), (2 * r + 1, P, "predicted")):
                    x = axs[row, c]
                    x.scatter(u, v, c=20 * np.log10(D[k, b] / ref), marker="s", s=14, vmin=-20, vmax=0)
                    x.set_title(f"{q} {tuple(plan['beams'][b]['focus_mm'])} {t}", fontsize=7); x.tick_params(labelsize=6)
        f.savefig(out / f"beams_{a}.png", dpi=80); plt.close(f)


if __name__ == "__main__":
    main()
