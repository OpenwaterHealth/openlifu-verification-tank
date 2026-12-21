"""Preset intensity image from the VER-14 bench maps (18 Dec 2026).

Averages the measured axial x-z and y-z maps of the summed 16-focus field and
their mirror images (lateral -> -lateral), derates each depth through the
tissue below the 8 mm pad (0.3 dB/cm/MHz), and draws it in the PatternPlanner
notebook's preset-image style (inferno, black, pad patch, cm rulers, element
outline).

usage: python scripts/ver14_preset_image.py <session> <solution.json> <out.png>
(<solution.json>: the PatternPlanner solution, for the element outline;
<session> must have been analysed.)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as plotPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openlifu_verification import ver14_analysis as va  # noqa: E402
from openlifu_verification.preset_foci import load_preset  # noqa: E402

session, solution_json, out_png = map(Path, sys.argv[1:4])
res = json.loads((session / "analysis" / "results.json").read_text())
preset = load_preset(Path(json.loads((session / "session.json").read_text())["preset_path"]))
f_mhz = res["frequency_khz"] / 1e3
PAD_CM, PAD_HALF_CM = 0.8, 2.1

# summed I_TA on each axial grid, as (lateral, z) -> value
maps = {}
for g in ("axial_xz", "axial_yz"):
    d = va.GridData(session / "maps", g, preset.n_foci)
    ita = d.ita(preset.duty, res["energy_fraction"])
    lat = d.pts[:, 0] if g == "axial_xz" else d.pts[:, 1]
    maps[g] = {(round(a, 3), round(z, 3)): v for a, z, v in zip(lat, d.pts[:, 2], ita)}
lats = sorted({k[0] for m in maps.values() for k in m})
zs = sorted({k[1] for m in maps.values() for k in m})
img = np.full((len(zs), len(lats)), np.nan)
for i, z in enumerate(zs):
    for j, a in enumerate(lats):
        v = [m.get((s * a, z)) for m in maps.values() for s in (1, -1)]
        v = [x for x in v if x is not None and np.isfinite(x)]
        if v:
            img[i, j] = np.mean(v) * va.derate_i(max(z - 10 * PAD_CM, 0.0), f_mhz)
lats_cm, zs_cm = np.array(lats) / 10, np.array(zs) / 10
print(f"grid {len(lats)} x {len(zs)}, peak {np.nanmax(img):.3f} W/cm2 (derated)")


def rounded_rect_path(x, y, width, height, radius):  # as in the PatternPlanner notebook
    c = 1 - np.sin(np.pi / 4)
    verts = [(x - width / 2, y), (x + width / 2, y), (x + width / 2, y + height - radius),
             (x + width / 2 - c * radius, y + height - c * radius), (x + width / 2 - radius, y + height),
             (x - width / 2 + radius, y + height), (x - width / 2 + c * radius, y + height - c * radius),
             (x - width / 2, y + height - radius), (x - width / 2, y)]
    codes = [plotPath.MOVETO, plotPath.LINETO, plotPath.LINETO, plotPath.CURVE3, plotPath.LINETO,
             plotPath.LINETO, plotPath.CURVE3, plotPath.LINETO, plotPath.CLOSEPOLY]
    return plotPath(verts, codes)


fig, ax = plt.subplots(figsize=(8, 6))
ax.set_ylim([9, -0.2])
ax.set_xlim([-6, 6])
dl, dz = (lats_cm[1] - lats_cm[0]) / 2, (zs_cm[1] - zs_cm[0]) / 2
imh = ax.imshow(np.ma.masked_invalid(img), cmap="inferno", origin="upper", interpolation="bicubic",
                extent=[lats_cm[0] - dl, lats_cm[-1] + dl, zs_cm[-1] + dz, zs_cm[0] - dz], vmin=0)
cbar = plt.colorbar(imh, ax=ax, pad=-0.11, shrink=0.9, aspect=40)
cbar.ax.tick_params(labelsize=10, colors="w", labelcolor="w")
cbar.outline.set_edgecolor("w")
cbar.set_label("W/cm²", color="w", fontsize=10)
ax.add_patch(PathPatch(rounded_rect_path(0, 0.1, 2 * PAD_HALF_CM, PAD_CM - 0.1, 0.3),
                       facecolor=[0.6, 0.7, 0.9], edgecolor="white", linewidth=2, alpha=0.4))
vx = -(PAD_HALF_CM + 1.5)
ax.plot([vx] * 2, [PAD_CM, PAD_CM + 7], "w-")
for tick in np.arange(0, 7.1, 1):
    ax.text(vx - 0.2, PAD_CM + tick, f"{tick:0.0f}{'cm' if tick in (0, 7) else ''}", color="white",
            va="center", ha="right")
    ax.plot([vx, vx + 0.2], [PAD_CM + tick] * 2, "w-")
hy = PAD_CM + 7.5
ax.plot([-1.5, 1.5], [hy] * 2, "w-")
for tick in np.arange(-1.5, 1.6, 1.0):
    ax.text(tick, hy + 0.2, f"{tick:0.1f}{'cm' if abs(tick) == 1.5 else ''}", color="white", va="top", ha="center")
    ax.plot([tick] * 2, [hy, hy - 0.2], "w-")
sol = json.loads(solution_json.read_text())
apod = np.array(sol["apodizations"])[0]
for el, a in zip(sol["transducer"]["elements"], apod):  # active elements' x extent at the face
    if a > 0:
        x0, half = el["position"][0] / 10, el["size"][0] / 20
        ax.plot([x0 - half, x0 + half], [el["position"][2] / 10] * 2, "w-", linewidth=0.3)
ax.set_xticks([])
ax.set_yticks([])
ax.set_aspect("equal")
ax.set_facecolor("k")
fig.set_facecolor("#1E1E20")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
