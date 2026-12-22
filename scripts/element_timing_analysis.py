"""Analysis of element_timing.py: each element's timing and level relative to the reference element.

  python scripts/element_timing_analysis.py <session> [--out <dir>]

elements.csv: per element, level (re the mean) and lead (deg and ns; + = its sound leaves earlier than
the average element's), with the spread over points, orders and repeats. summary.json splits the lead
over the face into a tilt (a flat array that is not square to the stage, or a
sideways offset: the two look alike here), a bowl (centre late or
early) and what is left, and compares each group's reading with the sum of its elements.
Figures: timing_map.png, timing_radius.png, groups.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openlifu_verification.preset_foci import element_positions_mm  # noqa: E402


def wrap(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def solve(rows, pos, ref, k_mm):
    """rows: readings as dicts. Returns lead (rad, zero mean), level, per-reading residuals, offsets (dx, dy mm)."""
    by = {}
    for r in rows:
        key = (int(r["train"]), int(r["point"]), int(r["repeat"]))
        by.setdefault(key, {})[(r["kind"], int(r["element"]))] = float(r["amp_kpa"])
    obs = []
    H = {int(r["point"]): (float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])) for r in rows}
    orders = {int(r["train"]): int(r["order"]) for r in rows}
    for (tr, q, rep), d in by.items():
        if ("ref", ref) not in d:
            continue
        b = d[("ref", ref)]
        for (kind, e), a in d.items():
            if kind != "single" or ("pair", e) not in d or ("pair90", e) not in d:
                continue
            c = (d[("pair", e)] ** 2 - a * a - b * b) / (2 * a * b)
            s = -(d[("pair90", e)] ** 2 - a * a - b * b) / (2 * a * b)   # reference a quarter period late
            obs.append((e, q, orders[tr], np.arctan2(s, c), a / b, np.hypot(s, c)))
    e = np.array([o[0] for o in obs]); q = np.array([o[1] for o in obs]); order = np.array([o[2] for o in obs])
    ph = np.array([o[3] for o in obs]); ratio = np.array([o[4] for o in obs]); quality = np.array([o[5] for o in obs])
    h = np.array([H[i] for i in q])
    els = np.unique(e)

    def path(x):
        p = pos + np.array([x[0], x[1], 0.0])
        return k_mm * (np.linalg.norm(h - p[e - 1], axis=1) - np.linalg.norm(h - p[ref - 1], axis=1))

    def lead(x):
        d = ph + path(x)
        L = np.zeros(len(pos))
        for i in els:
            L[i - 1] = np.angle(np.exp(1j * d[e == i]).mean())
        return L, wrap(d - L[e - 1])
    s = least_squares(lambda x: np.r_[lead(x)[1], np.asarray(x) * 1.0], [0.0, 0.0])
    L, res = lead(s.x)
    L = wrap(L - np.angle(np.exp(1j * L).mean()))
    # level: on-axis point only (least affected by directivity), spherical spreading removed
    lev = np.ones(len(pos))
    R = np.linalg.norm(h - pos[e - 1], axis=1) / np.linalg.norm(h - pos[ref - 1], axis=1)
    for i in els:
        lev[i - 1] = np.median((ratio * R)[(e == i) & (q == 0)])
    lev /= lev.mean()
    by_order = {}
    for o in np.unique(order):
        v = np.zeros(len(pos)); d = ph + path(s.x)
        for i in els:
            m = (e == i) & (order == o)
            v[i - 1] = np.angle(np.exp(1j * d[m]).mean()) if m.any() else np.nan
        by_order[int(o)] = wrap(v - np.angle(np.nanmean(np.exp(1j * v))))
    sd = np.array([res[e == i].std() if (e == i).any() else 0.0 for i in range(1, len(pos) + 1)])
    point_phase = {(int(i), int(j)): float(np.angle(np.exp(1j * ph[(q == i) & (e == j)]).mean())) for i in np.unique(q) for j in els}
    return dict(point_phase=point_phase, lead=L, level=lev, sd=sd, by_order=by_order, offset=s.x, quality=quality)


def shape(lead, pos):
    """lead = c + tilt + bowl * (r / 17.5)^2 + rest. Bowl > 0: outer elements early, centre late."""
    x, y = pos[:, 0] / 17.5, pos[:, 1] / 17.5
    A = np.c_[np.ones(len(x)), x, y, x ** 2 + y ** 2]
    c, *_ = np.linalg.lstsq(A, lead, rcond=None)
    rest = lead - A @ c
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * rest.var(ddof=4))
    return c, se, rest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.session) / "element_timing"
    plan = json.loads((d / "plan.json").read_text())
    with open(d / "readings.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = Path(a.out) if a.out else d / "analysis"; out.mkdir(parents=True, exist_ok=True)
    pos = element_positions_mm(); ref = plan["settings"]["ref"]; f_khz = plan["frequency_khz"]
    k = 2 * np.pi * f_khz * 1e3 / plan["sos_m_s"] * 1e-3
    r = solve([x for x in rows if x["kind"] in ("ref", "single", "pair", "pair90")], pos, ref, k)
    lead = np.degrees(r["lead"]); ns = lead / 360.0 / f_khz * 1e6
    c, se, rest = shape(lead, pos)
    # groups: predicted from the elements (same points, each element's own level at that point)
    P = {}; B = {}
    for x in rows:
        q = int(x["point"])
        if x["kind"] == "single":
            P.setdefault((q, int(x["element"])), []).append(float(x["amp_kpa"]))
        elif x["kind"] == "ref":
            P.setdefault((q, ref), []).append(float(x["amp_kpa"]))
    G = []
    # each element's field at each point, relative to the reference, exactly as measured there (no geometry model)
    fields = {(q, e): np.mean(v) * np.exp(1j * (0.0 if e == ref else r["point_phase"][(q, e)])) for (q, e), v in P.items()
              if e == ref or (q, e) in r["point_phase"]}
    names = {p["name"]: p["elements"] for t in plan["trains"] for p in t["pulses"] if p["kind"] == "group"}
    for name, els in names.items():
        for q in sorted({int(x["point"]) for x in rows}):
            m = [float(x["amp_kpa"]) for x in rows if x["kind"] == "group" and x["name"] == name and int(x["point"]) == q]
            if not m or any((q, e) not in fields for e in els):
                continue
            s = sum(fields[(q, e)] for e in els)
            total = sum(np.mean(P[(q, e)]) for e in els)
            G.append(dict(group=name, point=q, measured_kpa=float(np.mean(m)), sum_of_elements_kpa=float(abs(s)),
                          difference_db=float(20 * np.log10(np.mean(m) / abs(s))), coherence=float(abs(s) / total)))
    with open(out / "elements.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["element", "x_mm", "y_mm", "level", "lead_deg", "lead_ns", "spread_deg"])
        for i in range(len(pos)):
            w.writerow([i + 1, pos[i, 0], pos[i, 1], round(r["level"][i], 4), round(lead[i], 2), round(ns[i], 1),
                        round(float(np.degrees(r["sd"][i])), 2)])
    od = list(r["by_order"].values())
    b, rms0, rms1 = neighbour_loading(G, fields, names, pos) if G else (complex(np.nan), np.nan, np.nan)
    use = [g for g in G if g["coherence"] > 0.3]      # where elements cancel, small errors swamp the comparison
    summ = dict(reference=ref, tilt_deg_per_17p5mm=[float(c[1]), float(c[2])], bowl_deg_at_17p5mm=float(c[3]), bowl_se=float(se[3]),
                rest_sd_deg=float(rest.std()), median_spread_deg=float(np.degrees(np.median(r["sd"]))),
                order_to_order_sd_deg=float(np.degrees(np.std(wrap(od[0] - od[1])) / np.sqrt(2))) if len(od) > 1 else None,
                level_sd_pct=float(100 * r["level"].std()), pair_quality_median=float(np.median(r["quality"])),
                offset_mm=[float(v) for v in r["offset"]],
                neighbour_loading=dict(real=b.real, imag=b.imag, group_misfit_without=rms0, group_misfit_with=rms1),
                groups_median_difference_db={n: float(np.median([g["difference_db"] for g in use if g["group"] == n]))
                                             for n in names if any(g["group"] == n for g in use)}, groups=G)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    _plots(pos, lead, r, c, G, ref, out)
    print(json.dumps({k_: v for k_, v in summ.items() if k_ != "groups"}, indent=2))
    return summ


def neighbour_loading(G, fields, names, pos):
    """Complex change b per driven edge neighbour: element i gives E_i * (1 + b * driven neighbours). Fitted to the
    group readings, using each element's own measured level and phase at each point. Returns b, rms misfit without and with it."""
    D = np.linalg.norm(pos[:, None, :2] - pos[None, :, :2], axis=2); N = (D > 4) & (D < 6)
    A, C, m = [], [], []
    for g in G:
        ix = np.array(names[g["group"]]) - 1
        E = np.array([fields[(g["point"], i + 1)] for i in ix])
        A.append(E.sum()); C.append((E * N[np.ix_(ix, ix)].sum(1)).sum()); m.append(g["measured_kpa"])
    A, C, m = np.array(A), np.array(C), np.array(m); s = np.maximum(2.5, 0.04 * m)
    f = lambda x: (np.abs(A + (x[0] + 1j * x[1]) * C) - m) / s
    x = min((least_squares(f, x0) for x0 in ([0, 0], [-0.1, -0.1], [-0.1, 0.1])), key=lambda r: r.cost).x
    return complex(*x), float(np.sqrt(np.mean(f([0, 0]) ** 2))), float(np.sqrt(np.mean(f(x) ** 2)))


def _plots(pos, lead, r, c, G, ref, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    m = max(10.0, np.abs(lead).max())
    for ax, v, t, kw in ((axs[0], lead, "Timing lead (deg; red = early)", dict(cmap="RdBu_r", vmin=-m, vmax=m)),
                         (axs[1], r["level"], "Level re mean", dict(cmap="viridis"))):
        s = ax.scatter(pos[:, 0], pos[:, 1], c=v, s=430, marker="s", **kw); fig.colorbar(s, ax=ax)
        for i, p in enumerate(pos):
            ax.text(p[0], p[1], f"{v[i]:.0f}" if ax is axs[0] else f"{v[i]:.2f}", ha="center", va="center", fontsize=7)
        ax.set(title=t, xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    fig.savefig(out / "timing_map.png", dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    rr = np.hypot(pos[:, 0], pos[:, 1]); flat = lead - c[1] * pos[:, 0] / 17.5 - c[2] * pos[:, 1] / 17.5
    axs[0].errorbar(rr, flat, yerr=np.degrees(r["sd"]), fmt="o"); u = np.linspace(0, 25, 50)
    axs[0].plot(u, c[0] + c[3] * (u / 17.5) ** 2, "r"); axs[0].grid(alpha=0.3)
    axs[0].set(title="Lead against radius, tilt removed", xlabel="distance from array centre (mm)", ylabel="lead (deg)")
    od = list(r["by_order"].values())
    if len(od) > 1:
        axs[1].plot(np.degrees(od[0]), np.degrees(od[1]), "o"); axs[1].axline((0, 0), slope=1, color="k", lw=0.8)
        axs[1].set(title="Same elements, two firing orders", xlabel="order 1 lead (deg)", ylabel="order 2 lead (deg)"); axs[1].grid(alpha=0.3)
    fig.savefig(out / "timing_radius.png", dpi=110); plt.close(fig)
    if G:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for n in dict.fromkeys(g["group"] for g in G):
            g = [x for x in G if x["group"] == n]
            ax.plot([x["sum_of_elements_kpa"] for x in g], [x["measured_kpa"] for x in g], "o", label=n)
        ax.axline((0, 0), slope=1, color="k", lw=0.8); ax.legend(); ax.grid(alpha=0.3)
        ax.set(xlabel="sum of the elements fired singly (kPa)", ylabel="group fired together (kPa)",
               title="Does the array act differently when many elements fire?")
        fig.savefig(out / "groups.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
