"""Analysis of element_scan.py: back-project each element's plane to the array face and measure
how far its motion extends, what its neighbours and the border radiate when only it is driven.

  python scripts/element_scan_analysis.py <session> [--z 12] [--out <dir>]

Each element's complex plane (MPa at the working frequency, SONIQ frame) is back-propagated to
z = 0 with the angular spectrum (only waves that reach the plane survive, so the picture of the
face is band-limited to about half a wavelength, 1.8 mm). The same is done to an ideal 4.7 mm
piston at the element's position, sampled on the same grid: its numbers are the floor that the
band limit alone produces, and the measured numbers are reported against it.

Per element (metrics.csv):
  width_x_mm, width_y_mm    -6 dB width of |p| at the face along lines through the element centre
  nbr_<dir>_db, _deg        each edge neighbour's mean field over its 4.7 mm square, re the element's
                            own (dB, phase): crosstalk shows as levels well above the piston's
  border_db                 outer-row elements: the 1.5 mm strip beyond the outer edge, re own
  ref_*                     the same for the ideal piston
Figures: face_mosaic.png (measured | piston, per element), coupling.png. summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openlifu_verification.preset_foci import element_positions_mm  # noqa: E402

ELEMENT_MM = 4.7
PITCH_MM = 5.0
FACE_HALF_MM = 21.35
ELEM_EDGE_MM = 17.5 + ELEMENT_MM / 2


def _nanmed(v):
    v = np.asarray(v, float)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None


def load_plane(session: Path, z: float) -> dict:
    rows = []
    for f in sorted((session / "element_scan").glob(f"plane_z{z:g}_p*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"no element_scan planes at z {z:g} mm in {session}")
    xs = np.unique([round(float(r["x_mm"]), 4) for r in rows])
    ys = np.unique([round(float(r["y_mm"]), 4) for r in rows])
    out = {}
    for r in rows:
        e = int(float(r["element"]))
        if e not in out:
            out[e] = dict(P=np.full((xs.size, ys.size), np.nan, complex),
                          pos=(float(r["element_x_mm"]), float(r["element_y_mm"])))
        i = np.searchsorted(xs, round(float(r["x_mm"]), 4)); j = np.searchsorted(ys, round(float(r["y_mm"]), 4))
        out[e]["P"][i, j] = complex(float(r["re_mpa"]), float(r["im_mpa"]))
    noise = float(np.nanmedian([float(r["noise_mpa_rms"]) for r in rows]))
    return dict(xs=xs, ys=ys, elements=out, noise_mpa=noise)


def backproject(P: np.ndarray, dx_mm: float, z_mm: float, k_per_m: float, pad: int = 4) -> np.ndarray:
    """Angular-spectrum propagation of a sampled plane by z_mm toward the source (e^{+jwt}, e^{-jkR})."""
    P = np.nan_to_num(P)
    nx, ny = P.shape
    wx = np.ones(nx); wy = np.ones(ny)
    t = min(4, nx // 4)
    if t:
        h = np.hanning(2 * t + 1)
        wx[:t], wx[-t:] = h[:t], h[-t:]; wy[:t], wy[-t:] = h[:t], h[-t:]
    Nx, Ny = pad * nx, pad * ny
    F = np.fft.fft2(P * np.outer(wx, wy), (Nx, Ny))
    kx = 2 * np.pi * np.fft.fftfreq(Nx, dx_mm * 1e-3); ky = 2 * np.pi * np.fft.fftfreq(Ny, dx_mm * 1e-3)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kz2 = k_per_m ** 2 - KX ** 2 - KY ** 2
    H = np.where(kz2 > 0, np.exp(1j * np.sqrt(np.abs(kz2)) * z_mm * 1e-3), 0)
    return np.fft.ifft2(F * H)[:nx, :ny]


def piston_plane(xs, ys, z, centre, k_per_m, width=ELEMENT_MM, ns=8) -> np.ndarray:
    """Rayleigh field of a baffled square piston (unit face pressure) on the scan grid."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    u = (np.arange(ns) - (ns - 1) / 2) * width / ns
    a = width / ns * 1e-3
    out = np.zeros(X.shape, complex)
    for du in u:
        for dv in u:
            dx = (X - centre[0] - du) * 1e-3; dy = (Y - centre[1] - dv) * 1e-3; dz = z * 1e-3
            R = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            d = np.sinc(k_per_m * a / 2 * dx / R / np.pi) * np.sinc(k_per_m * a / 2 * dy / R / np.pi)
            out += 1j * k_per_m / (2 * np.pi) * a * a * np.exp(-1j * k_per_m * R) / R * d
    return out


def square_mean(P0, xs, ys, cx, cy, half=ELEMENT_MM / 2):
    mx = (xs >= cx - half) & (xs <= cx + half); my = (ys >= cy - half) & (ys <= cy + half)
    v = P0[np.ix_(mx, my)]
    return complex(v.mean()) if v.size else complex("nan")


def rect_mean_abs(P0, xs, ys, x0, x1, y0, y1):
    mx = (xs >= min(x0, x1)) & (xs <= max(x0, x1)); my = (ys >= min(y0, y1)) & (ys <= max(y0, y1))
    v = np.abs(P0[np.ix_(mx, my)])
    return float(v.mean()) if v.size else float("nan")


def width_6db(line_x, line_v, centre):
    """-6 dB full width of |line_v| around the sample nearest ``centre``."""
    f = np.linspace(line_x[0], line_x[-1], 4000)
    v = np.interp(f, line_x, np.abs(line_v))
    i = int(np.argmin(np.abs(f - centre)))
    i = int(np.argmax(np.where(np.abs(f - centre) <= PITCH_MM / 2, v, -1)))
    t = 0.5 * v[i]
    lo = i
    while lo > 0 and v[lo] >= t:
        lo -= 1
    hi = i
    while hi < len(v) - 1 and v[hi] >= t:
        hi += 1
    return float(f[hi] - f[lo])


def element_metrics(P0, xs, ys, pos, all_pos) -> dict:
    cx, cy = pos
    own = square_mean(P0, xs, ys, cx, cy)
    jx = int(np.argmin(np.abs(ys - cy))); ix = int(np.argmin(np.abs(xs - cx)))
    m = {"own_mpa": abs(own), "width_x_mm": width_6db(xs, P0[:, jx], cx), "width_y_mm": width_6db(ys, P0[ix, :], cy)}
    for name, (dx, dy) in {"xp": (PITCH_MM, 0), "xm": (-PITCH_MM, 0), "yp": (0, PITCH_MM), "ym": (0, -PITCH_MM)}.items():
        nx, ny = cx + dx, cy + dy
        if np.min(np.hypot(all_pos[:, 0] - nx, all_pos[:, 1] - ny)) > 0.1:
            m[f"nbr_{name}_db"] = m[f"nbr_{name}_deg"] = float("nan")   # no neighbour there: the array edge
            continue
        c = square_mean(P0, xs, ys, nx, ny) / own
        m[f"nbr_{name}_db"] = float(20 * np.log10(abs(c)))
        m[f"nbr_{name}_deg"] = float(np.degrees(np.angle(c)))
    strips = []
    if abs(cx) > 17.0:
        s = np.sign(cx)
        strips.append(rect_mean_abs(P0, xs, ys, s * ELEM_EDGE_MM, s * FACE_HALF_MM, cy - 2.35, cy + 2.35))
    if abs(cy) > 17.0:
        s = np.sign(cy)
        strips.append(rect_mean_abs(P0, xs, ys, cx - 2.35, cx + 2.35, s * ELEM_EDGE_MM, s * FACE_HALF_MM))
    m["border_db"] = float(20 * np.log10(np.mean(strips) / abs(own))) if strips else float("nan")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--z", type=float, default=12.0)
    ap.add_argument("--sos", type=float, default=None, help="m/s (default: the session's depth fit)")
    ap.add_argument("--frequency-khz", type=float, default=None, help="default: the session's working frequency")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    session = Path(a.session)
    st = json.loads((session / "session.json").read_text()) if (session / "session.json").exists() else {}
    sos = a.sos or float(st.get("sos_m_s") or 1484.0)
    f_khz = a.frequency_khz or float((st.get("frequency") or {}).get("frequency_khz") or 400.0)
    k = 2 * np.pi * f_khz * 1e3 / sos
    out = Path(a.out) if a.out else session / "element_scan" / f"analysis_z{a.z:g}"
    out.mkdir(parents=True, exist_ok=True)
    D = load_plane(session, a.z)
    xs, ys = D["xs"], D["ys"]
    dx = float(np.median(np.diff(xs)))
    all_pos = element_positions_mm()[:, :2]
    rows, faces = [], {}
    for e in sorted(D["elements"]):
        d = D["elements"][e]
        P0 = backproject(d["P"], dx, a.z, k)
        R0 = backproject(piston_plane(xs, ys, a.z, d["pos"], k), dx, a.z, k)
        m = element_metrics(P0, xs, ys, d["pos"], all_pos)
        r = element_metrics(R0, xs, ys, d["pos"], all_pos)
        row = {"element": e, "x_mm": d["pos"][0], "y_mm": d["pos"][1],
               "kind": "corner" if min(abs(d["pos"][0]), abs(d["pos"][1])) > 17 else
               "edge" if max(abs(d["pos"][0]), abs(d["pos"][1])) > 17 else "interior",
               "plane_peak_mpa": float(np.nanmax(np.abs(d["P"]))), "missing_points": int(np.isnan(d["P"]).sum()),
               **m, **{f"ref_{kk}": v for kk, v in r.items() if kk != "own_mpa"}}
        for kk in ("nbr_xp_db", "nbr_xm_db", "nbr_yp_db", "nbr_ym_db", "border_db"):
            row[f"excess_{kk}"] = row[kk] - row[f"ref_{kk}"]
        rows.append(row)
        faces[e] = (P0, R0, d["pos"])
    keys = list(rows[0])
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    inner = [e for e in D["elements"] if max(np.abs(D["elements"][e]["pos"])) < 17] or list(D["elements"])
    planes = [D["elements"][e]["P"] for e in inner]; cen = [D["elements"][e]["pos"] for e in inner]
    q, Z, avg = averaged_face(planes, cen, xs, ys, a.z, k)
    _, Zr, avg_ref = averaged_face([piston_plane(xs, ys, a.z, p, k) for p in cen], cen, xs, ys, a.z, k)
    scatter = float(np.median([timing_scatter_deg(D["elements"][e]["P"], xs, ys, D["elements"][e]["pos"], a.z, k) for e in inner]))
    nb = np.array([[r[f"excess_nbr_{s}_db"] for s in ("xp", "xm", "yp", "ym")] for r in rows], float)
    nb_lvl = np.array([[r[f"nbr_{s}_db"] for s in ("xp", "xm", "yp", "ym")] for r in rows], float)
    summ = {
        "z_mm": a.z, "sos_m_s": sos, "frequency_khz": f_khz, "grid_step_mm": dx, "n_elements": len(rows),
        "noise_mpa_rms": D["noise_mpa"],
        "averaged_face": avg, "averaged_face_piston": avg_ref, "phase_scatter_deg": scatter,
        "per_element_neighbours_usable": scatter < 10.0,
        "width_mm_median": float(np.median([[r["width_x_mm"], r["width_y_mm"]] for r in rows])),
        "ref_piston_width_mm_median": float(np.median([[r["ref_width_x_mm"], r["ref_width_y_mm"]] for r in rows])),
        "neighbour_level_db_median": float(np.nanmedian(nb_lvl)),
        "neighbour_excess_db_median": float(np.nanmedian(nb)),
        "border_excess_db_median_edge_corner": _nanmed([r["excess_border_db"] for r in rows
                                                          if r["kind"] != "interior"]),
        "how_to_read": "Use averaged_face: per-element neighbour levels are inflated when phase_scatter_deg is above ~10 "
                       "(pulse-to-pulse timing; 30 deg on 21 Dec). For the per-element numbers: excess = measured minus the ideal 4.7 mm piston on the same grid and back-projection. A neighbour "
                       "excess well above 0 dB (several dB, consistently) means coupling onto that neighbour; the "
                       "neighbour level itself then approximates the coupling (12 % = -18 dB). A width above the "
                       "piston's with no neighbour excess means a bigger vibrating area. A border excess on edge and "
                       "corner elements means the border radiates.",
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    _plots(faces, rows, xs, ys, out)
    _plot_average(q, Z, Zr, out)
    print(json.dumps(summ, indent=2))


def face_centred(P, xs, ys, pos, z, k, q):
    """Back-projected face on offsets ``q`` (mm) from the element centre, normalised to its middle."""
    d = float(np.median(np.diff(xs))) * 1e-3
    N = 4 * max(P.shape)
    kv = np.fft.fftfreq(N, d) * 2 * np.pi
    KX, KY = np.meshgrid(kv, kv, indexing="ij")
    w2 = KX ** 2 + KY ** 2
    S = np.fft.fft2(np.nan_to_num(P), (N, N)) * np.where(w2 < (0.95 * k) ** 2, np.exp(1j * np.sqrt(np.maximum(k * k - w2, 0)) * z * 1e-3), 0)
    F = np.exp(1j * np.outer((q + pos[0] - xs[0]) * 1e-3, kv)) @ S @ np.exp(1j * np.outer(kv, (q + pos[1] - ys[0]) * 1e-3)) / N ** 2
    c = np.abs(q) <= 1.0
    return F / F[np.ix_(c, c)].mean()


def averaged_face(planes, positions, xs, ys, z, k):
    """Mean face of the given elements about their own centres: pulse-to-pulse timing scatter averages out,
    real spill does not. Returns q, the complex mean, and the numbers read from it."""
    q = np.arange(-12.5, 12.51, 0.5)
    Z = np.mean([face_centred(P, xs, ys, p, z, k, q) for P, p in zip(planes, positions)], axis=0)
    sq = lambda a, b: Z[np.ix_(np.abs(q - a) <= 2.35, np.abs(q - b) <= 2.35)].mean()
    c = len(q) // 2
    return q, Z, dict(width_x_mm=width_6db(q, Z[:, c], 0.0), width_y_mm=width_6db(q, Z[c, :], 0.0),
                      neighbour_x=float(abs((sq(5, 0) + sq(-5, 0)) / 2 / sq(0, 0))),
                      neighbour_y=float(abs((sq(0, 5) + sq(0, -5)) / 2 / sq(0, 0))), n_elements=len(planes))


def timing_scatter_deg(P, xs, ys, pos, z, k):
    """Point-to-point phase scatter close to the element, after a smooth piston wavefront is removed."""
    R = piston_plane(xs, ys, z, pos, k)
    c = np.nan_to_num(P * np.conj(R)); near = np.abs(R) > 0.4 * np.abs(R).max()
    u = c[near] / np.maximum(np.abs(c[near]), 1e-12)
    return float(np.degrees(np.sqrt(max(0.0, -2 * np.log(max(1e-6, abs(u.mean())))))))


def _plots(faces, rows, xs, ys, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n = len(faces)
    nc = min(n, 8)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(2 * nr, nc, figsize=(2.3 * nc, 4.6 * nr), squeeze=False)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    all_pos = element_positions_mm()[:, :2]
    for i, (e, (P0, R0, pos)) in enumerate(faces.items()):
        for rr, (F, tag) in enumerate(((P0, "measured"), (R0, "4.7 mm piston"))):
            ax = axs[2 * (i // nc) + rr, i % nc]
            ax.pcolormesh(X, Y, 20 * np.log10(np.abs(F) / np.abs(F).max() + 1e-9), vmin=-30, vmax=0, cmap="viridis",
                          shading="auto")
            for c in all_pos:
                ax.add_patch(Rectangle(c - ELEMENT_MM / 2, ELEMENT_MM, ELEMENT_MM, fill=False, ec="w", lw=0.4))
            ax.add_patch(Rectangle((-FACE_HALF_MM, -FACE_HALF_MM), 2 * FACE_HALF_MM, 2 * FACE_HALF_MM, fill=False,
                                   ec="tab:orange", lw=0.6, ls="--"))
            ax.set_xlim(pos[0] - 10, pos[0] + 10); ax.set_ylim(pos[1] - 10, pos[1] + 10); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"el {e} {tag}", fontsize=7)
    for ax in axs.ravel()[2 * n:]:
        ax.axis("off")
    fig.suptitle("|p| back-projected to the face, dB re its max (white: 4.7 mm elements; orange: outline incl. border)",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(out / "face_mosaic.png", dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    el = [str(r["element"]) for r in rows]; x = np.arange(len(rows))
    for s, mk in zip(("xp", "xm", "yp", "ym"), "o^sv"):
        axs[0].plot(x, [r[f"nbr_{s}_db"] for r in rows], mk, label=f"neighbour {s}")
        axs[0].plot(x, [r[f"ref_nbr_{s}_db"] for r in rows], mk, mfc="none", color="0.5")
    axs[0].axhline(20 * np.log10(0.12), color="r", ls=":", lw=1); axs[0].text(0, 20 * np.log10(0.12) + 0.5, "12 %", color="r", fontsize=8)
    axs[0].set_ylabel("neighbour square re own (dB); hollow grey = piston"); axs[0].legend(fontsize=7)
    axs[1].plot(x, [r["width_x_mm"] for r in rows], "o", label="x"); axs[1].plot(x, [r["width_y_mm"] for r in rows], "s", label="y")
    axs[1].plot(x, [r["ref_width_x_mm"] for r in rows], "o", mfc="none", color="0.5", label="piston")
    axs[1].set_ylabel("-6 dB width at the face (mm)"); axs[1].legend(fontsize=7)
    axs[2].plot(x, [r["border_db"] for r in rows], "o", label="measured")
    axs[2].plot(x, [r["ref_border_db"] for r in rows], "o", mfc="none", color="0.5", label="piston")
    axs[2].set_ylabel("border strip re own (dB), outer-row elements"); axs[2].legend(fontsize=7)
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels([f"{e}\n{r['kind'][0]}" for e, r in zip(el, rows)], fontsize=6)
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "coupling.png", dpi=110); plt.close(fig)


def _plot_average(q, Z, Zr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, F, t in ((axs[0], Z, "Measured, average of the inner elements"), (axs[1], Zr, "Ideal 4.7 mm piston")):
        im = ax.imshow(20 * np.log10(np.abs(F.T) / np.abs(F).max() + 1e-9), origin="lower", vmin=-30, vmax=0,
                       extent=[q[0], q[-1]] * 2)
        ax.set(title=t, xlabel="x from element centre (mm)", ylabel="y (mm)")
    fig.colorbar(im, ax=axs[1], label="dB re peak")
    c = len(q) // 2
    axs[2].plot(q, np.abs(Z[:, c]), label="measured, along x"); axs[2].plot(q, np.abs(Z[c, :]), label="measured, along y")
    axs[2].plot(q, np.abs(Zr[:, c]), "k--", label="piston"); axs[2].legend(); axs[2].grid(alpha=0.3)
    axs[2].set(xlabel="mm from element centre", title="Cuts through the centre")
    fig.savefig(out / "average_face.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
