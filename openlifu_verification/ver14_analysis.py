"""VER-14 analysis: every acoustic-output quantity from a scripted session folder.

Reads what ``scripts/ver14_acoustic.py`` saved (session.json, peaks/,
maps/) and writes ``analysis/``: results.json, acceptance.csv, report.md
and figures. Nothing here touches hardware, so it can be re-run at will.

Time-average intensity (Q14-5, Q14-7): the clinical sequence fires the
foci one after another, each for pulse_length every pulse_interval x
n_foci, so at any point

    I_TA = duty x (1 / n_foci) x sum over foci of I_PA,k x (1 - shortfall / pulse_length)

with I_PA,k the cleaned body intensity of focus k there, duty =
pulse_length / pulse_interval, and the ring-up/down shortfall measured in
the `pulse` step (under 0.1 % of a 50 ms pulse). Intensities add because
the foci fire at different times; pressures are never summed.
"""
from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path

import numpy as np

from openlifu_verification.iec2_5_metrics import plane_metrics
from openlifu_verification.preset_foci import element_positions_mm, fit_foci, load_preset

logger = logging.getLogger("ver14.analysis")

PAD_MM = 8.0
ALPHA_DB_CM_MHZ = 0.3
C_TIS1_MW_MHZ = 210.0      # IEC 62359 TIS constant (mW MHz)
ELEMENT_PITCH_MM = 5.0
DISC_R_MM = 5.0            # the beam's depth is read from I_TA averaged over this disc on the beam axis
CYLINDER_R_MM = 10.0       # off-axis I_TA is judged outside this cylinder on the beam axis, at every mapped depth


# ---------------------------------------------------------------- loading
def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def _key(x, y, z):
    return (round(float(x), 2), round(float(y), 2), round(float(z), 2))


def mirror_partners(preset, tol_mm: float = 0.05, tol_ns: float = 1.0) -> dict:
    """Focus j that is focus k mirrored across the array's x axis, with the same apodization and
    delays on the mirrored elements. {} if the preset is not mirror-symmetric that way. As
    mounted (preset_foci.ARRAY_XY_TO_SONIQ) the array's y runs along SONIQ x, so in SONIQ's
    frame the mirror is (x, y, z) -> (-x, y, z)."""
    foci = fit_foci(preset)
    P = element_positions_mm()
    emap = []
    for p in P:
        d = np.linalg.norm(P[:, :2] - np.array([-p[0], p[1]]), axis=1)
        emap.append(int(np.argmin(d)))
    emap = np.array(emap)
    out = {}
    for f in foci:
        d = [math.dist((-f.x_mm, f.y_mm, f.z_mm), (g.x_mm, g.y_mm, g.z_mm)) for g in foci]
        j = int(np.argmin(d))
        if d[j] > tol_mm:
            return {}
        a_k, a_j = preset.apodization[f.index - 1], preset.apodization[j][emap]
        dl_k, dl_j = preset.delays_s[f.index - 1], preset.delays_s[j][emap]
        on = a_k > 0
        if not np.allclose(a_k, a_j) or np.max(np.abs(dl_k[on] - dl_j[on])) * 1e9 > tol_ns:
            return {}
        out[f.index] = j + 1
    return out


class GridData:
    """Per-focus values at the points of one grid, from train and/or focus files."""

    def __init__(self, maps_dir: Path, grid: str, n_foci: int, partners: dict | None = None):
        self.grid = grid
        rows = []
        f = maps_dir / f"{grid}_train.csv"
        if f.exists():
            rows += _read_csv(f)
        for f in sorted(maps_dir.glob(f"{grid}_f[0-9][0-9].csv")):
            rows += _read_csv(f)  # single-focus files after train: they win where both exist
        f = maps_dir / f"{grid}_soniq.csv"  # SONIQ's own scan: the sum over the foci per point
        summed = _read_csv(f) if f.exists() else []
        keys = sorted({_key(r["x_mm"], r["y_mm"], r["z_mm"]) for r in rows + summed})
        self.index = {k: i for i, k in enumerate(keys)}
        self.pts = np.array(keys, float).reshape(-1, 3)
        n = len(keys)
        self.ipa = np.full((n_foci, n), np.nan)
        self.pnp = np.full((n_foci, n), np.nan)
        self.short = np.zeros((n_foci, n), bool)  # 1-3 cycle clean window
        self.emission = np.zeros((n_foci, n), bool)  # under one clean cycle: emission-window reading
        self.ipa_sum = np.full(n, np.nan)  # summed over the foci (maps --mode soniq)
        for r in summed:
            self.ipa_sum[self.index[_key(r["x_mm"], r["y_mm"], r["z_mm"])]] = r["ipa_sum_w_cm2"]
        for r in rows:
            k, i = int(r["focus"]) - 1, self.index[_key(r["x_mm"], r["y_mm"], r["z_mm"])]
            self.ipa[k, i] = r["ipa_w_cm2"]
            self.pnp[k, i] = r["pnp_mpa"]
            self.short[k, i] = r.get("ipa_method") == "clean_short"
            self.emission[k, i] = r.get("ipa_method") == "emission"
        self.source = {k + 1: ("measured" if np.isfinite(self.ipa[k]).any() else
                               "summed (SONIQ scan)" if summed else "missing") for k in range(n_foci)}
        if partners:
            for k, j in partners.items():
                if self.source[k] == "missing" and self.source.get(j) == "measured":
                    for key, i in self.index.items():
                        m = self.index.get(_key(-key[0], key[1], key[2]))
                        if m is not None:
                            self.ipa[k - 1, i] = self.ipa[j - 1, m]
                            self.pnp[k - 1, i] = self.pnp[j - 1, m]
                    self.source[k] = f"mirrored from focus {j}"

    @property
    def empty(self) -> bool:
        return self.pts.size == 0

    @property
    def complete(self) -> bool:
        return all(s != "missing" for s in self.source.values())

    def ita(self, duty: float, energy_fraction: float = 1.0) -> np.ndarray:
        """I_TA (W/cm2) at each point; nan where any focus is missing there and no summed value."""
        per = np.mean(self.ipa, axis=0)
        return duty * energy_fraction * np.where(np.isfinite(per), per, self.ipa_sum / self.ipa.shape[0])


# ---------------------------------------------------------------- geometry helpers
def _parabolic_peak(x, v):
    i = int(np.nanargmax(v))
    if 0 < i < len(v) - 1 and np.all(np.isfinite(v[i - 1:i + 2])):
        y0, y1, y2 = v[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(x[i] + np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) * (x[i + 1] - x[i])), float(v[i])
    return float(x[i]), float(v[i])


def width_at(x, v, frac: float) -> tuple[float, bool]:
    """Full width where v >= frac x max, interpolated; (width, True if both edges found)."""
    x, v = np.asarray(x, float), np.asarray(v, float)
    o = np.argsort(x)
    x, v = x[o], v[o]
    i = int(np.nanargmax(v))
    thr = frac * v[i]

    def edge(step):
        j = i
        while 0 <= j + step < len(v) and v[j + step] >= thr:
            j += step
        b = j + step
        if not 0 <= b < len(v):
            return x[j], False  # still above the threshold at the end of the data
        return x[j] + (thr - v[j]) * (x[b] - x[j]) / (v[b] - v[j]), True

    (lo, f_lo), (hi, f_hi) = edge(-1), edge(1)
    return float(hi - lo), bool(f_lo and f_hi)


def axial_profile(grids: list[GridData], duty: float, ef: float) -> tuple[np.ndarray, np.ndarray]:
    """Per z, the largest I_TA across the lateral points of the axial grids."""
    zs, best = {}, {}
    for g in grids:
        if g.empty:
            continue
        ita = g.ita(duty, ef)
        for (x, y, z), v in zip(g.pts, ita):
            if np.isfinite(v) and v > best.get(z, -1):
                best[z] = v
    z = np.array(sorted(best))
    return z, np.array([best[k] for k in z])


def disc_profile(cuts: dict[str, GridData], duty: float, ef: float, radius: float = DISC_R_MM
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Per z, I_TA averaged over a disc of ``radius`` on the beam axis (x = y = 0, where `align` put it).
    The axial grids cross the disc along x and along y, which gives four radial cuts; each stands for the
    quarter of the disc around it: mean = 2/R^2 x the integral of I(r) r dr. Empty if a grid stops short of
    the radius."""
    per_z: dict[float, list[float]] = {}
    r = np.linspace(0.0, radius, 201)
    for g, d in cuts.items():
        ita, lat = d.ita(duty, ef), d.pts[:, 0 if g == "axial_xz" else 1]
        for z in np.unique(d.pts[:, 2]):
            m = (d.pts[:, 2] == z) & np.isfinite(ita)
            o = np.argsort(lat[m])
            u, v = lat[m][o], ita[m][o]
            if not u.size or u[0] > -radius + 1e-6 or u[-1] < radius - 1e-6:
                continue
            for side in (1.0, -1.0):
                f = np.interp(side * r, u, v) * r
                per_z.setdefault(float(z), []).append(float(((f[1:] + f[:-1]) / 2 * np.diff(r)).sum() * 2 / radius ** 2))
    z = np.array(sorted(k for k, v in per_z.items() if len(v) == 2 * len(cuts)))
    return z, np.array([np.mean(per_z[k]) for k in z])


def disc_mean_plane(d: GridData, ita: np.ndarray, radius: float = DISC_R_MM) -> float:
    """I_TA averaged over the same disc from a whole lateral plane."""
    ax, ay, v = regrid(d.pts, ita, radius, 0.25)
    X, Y = np.meshgrid(ax, ay, indexing="ij")
    return float(v[np.hypot(X, Y) <= radius].mean())


LEVEL_STEP_DB = 3.0  # axial grids: the largest I_TA may not change by more than this between neighbouring z rows


def level_steps(g: GridData, duty: float, ef: float, limit_db: float = LEVEL_STEP_DB) -> list[dict]:
    """Steps in an axial grid's level between neighbouring z rows (each row's largest I_TA) larger than
    limit_db. The beam changes by under about 1.5 dB per 2.5 mm row; a larger step means the measuring
    chain changed during the map (14 Dec: the level fell 13.8 dB from one row to the next and stayed low)."""
    ita = g.ita(duty, ef)
    rows: dict[float, float] = {}
    for (_, _, z), v in zip(g.pts, ita):
        if np.isfinite(v) and v > 0:
            rows[float(z)] = max(rows.get(float(z), 0.0), float(v))
    zs = sorted(rows)
    out = []
    for a, b in zip(zs, zs[1:]):
        db = 10 * np.log10(rows[b] / rows[a])
        if abs(db) > limit_db:
            out.append({"from_z_mm": a, "to_z_mm": b, "step_db": round(float(db), 2)})
    return out


def z_peak_from_axial(maps_dir: Path, preset, st: dict | None = None) -> float:
    """z of the time-averaged maximum from the axial grids (used by `maps` before the z_peak plane)."""
    n = preset.n_foci
    grids = [GridData(Path(maps_dir), g, n) for g in ("axial_xz", "axial_yz")]
    ef = _energy_fraction(st or {}, preset)
    z, v = axial_profile(grids, preset.duty, ef)
    if not z.size:
        raise SystemExit("no axial data with every focus present: take the axial grids first")
    return _parabolic_peak(z, v)[0]


def _water_temp_text(st: dict) -> str:
    if st.get("water_temp_c") is not None:
        return f"{st['water_temp_c']:g} C"
    est = st.get("water_temp_est_c")
    return "temperature NOT MEASURED" + (f" (about {est:.1f} C from the speed of sound)" if est is not None else "")


def _energy_fraction(st: dict, preset) -> float:
    sf = st.get("shortfall_us")
    return 1.0 - float(sf) / preset.pulse_length_us if sf is not None and np.isfinite(sf) else 1.0


def regrid(pts: np.ndarray, vals: np.ndarray, half_mm: float, step_mm: float = 1.0):
    """Plane values onto a uniform grid (linear between measured points; 0 outside them)."""
    from scipy.interpolate import griddata
    ax = np.round(np.arange(-half_mm, half_mm + 1e-9, step_mm), 4)
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    ok = np.isfinite(vals)
    V = griddata(pts[ok, :2], vals[ok], (X, Y), method="linear", fill_value=0.0)
    return ax, ax, np.clip(V, 0, None)


def derate_i(z_mm: float, f_mhz: float) -> float:
    """Intensity derating factor over z_mm."""
    return 10 ** (-ALPHA_DB_CM_MHZ * f_mhz * (z_mm / 10.0) / 10.0)


def tis_nonscanning(z_mm, ita_spatial_peak, power_w, f_mhz, a_aprt_cm2, path_offset_mm=PAD_MM) -> dict:
    """TIS for a non-scanning beam, IEC 62359 Ed. 2 form:
    max over z >= z_bp of min(P_alpha(z), I_TA,alpha(z) x 1 cm2) x f / C_TIS1,
    derated over (z - path_offset). Also the value with no z_bp restriction."""
    z = np.asarray(z_mm, float)
    tissue = np.clip(z - path_offset_mm, 0, None)
    der = np.array([derate_i(t, f_mhz) for t in tissue])
    p_mw = power_w * 1e3 * der
    i_mw = np.asarray(ita_spatial_peak, float) * 1e3 * der  # W/cm2 x 1 cm2 -> mW
    term = np.minimum(p_mw, i_mw) * f_mhz / C_TIS1_MW_MHZ
    z_bp = 1.69 * math.sqrt(a_aprt_cm2) * 10.0  # mm
    beyond = z >= z_bp
    return {"tis": float(np.max(term[beyond])) if beyond.any() else float("nan"),
            "tis_all_z": float(np.max(term)), "z_bp_mm": z_bp, "a_aprt_cm2": a_aprt_cm2,
            "z_at_max_mm": float(z[beyond][np.argmax(term[beyond])]) if beyond.any() else float("nan"),
            "derating_path": f"z - {path_offset_mm:g} mm"}


# ---------------------------------------------------------------- analysis
def analyze(session: Path, *, balance_power_w=None, spec2_path=None, budget_path=None, mirror=False) -> dict:
    session = Path(session)
    st = json.loads((session / "session.json").read_text(encoding="utf-8"))
    preset = load_preset(st["preset_path"])
    out_dir = session / "analysis"
    out_dir.mkdir(exist_ok=True)
    fh = logging.FileHandler(out_dir / "log.txt", mode="w", encoding="utf-8")
    logging.getLogger().addHandler(fh)
    try:
        res = _analyze(session, st, preset, balance_power_w, mirror)
        spec2 = json.loads(Path(spec2_path).read_text(encoding="utf-8")) if spec2_path else None
        budget = json.loads(Path(budget_path).read_text(encoding="utf-8")) if budget_path else None
        acc = acceptance(res, spec2, budget) if spec2 else []
        res["acceptance"] = acc
        (out_dir / "results.json").write_text(json.dumps(res, indent=2, default=_jsonable), encoding="utf-8")
        if acc:
            with open(out_dir / "acceptance.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(acc[0]))
                w.writeheader()
                w.writerows(acc)
        figs = figures(session, res, preset, out_dir)
        (out_dir / "report.md").write_text(report(res, st, spec2, budget, figs), encoding="utf-8")
        logger.info("analysis written to %s", out_dir)
        return res
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _analyze(session: Path, st: dict, preset, balance_power_w, mirror) -> dict:
    f_mhz = preset.frequency_khz / 1000.0
    v_drive = float(st.get("drive_voltage") or preset.voltage)
    v_fault = preset.voltage_range[1]
    duty = preset.duty
    ef = _energy_fraction(st, preset)
    res: dict = {"preset": {"path": preset.path, "sha256": preset.sha256, "n_foci": preset.n_foci, "duty": duty,
                            "pulse_length_us": preset.pulse_length_us, "pulse_interval_ms": preset.pulse_interval_ms,
                            "voltage_nominal": preset.voltage, "voltage_range": preset.voltage_range},
                 "drive_voltage_v": v_drive, "energy_fraction": ef, "notes": []}
    for k in ("frequency", "pulse_check", "pulse_check_ok", "tilt", "tilt_ok", "depth_fit", "depth_ok",
              "train_check_ok", "acq_ok", "jitter_ns_rms", "rfcheck_ok", "clean_start_margin_us", "noise_random",
              "emission_ok", "pickup_ok", "pickup_records_needed", "emission_window_spread_pct", "pulse_fit", "pulse_drift", "scope_bits",
              "water_temp_c", "water_temp_est_c", "water_do_mg_l", "array_serial"):
        if k in st:
            res[k] = st[k]
    tm = st.get("timing") or {}
    for k in ("pulse_length_ms", "pulse_interval_ms", "train_length_ms", "pulses_per_train"):
        if tm.get(k) is not None:
            res[f"timing_{k}"] = tm[k]
    if "frequency" in st:
        res["frequency_khz"] = st["frequency"]["frequency_khz"]

    # ---- per-focus peaks (PNP, MI, ISPPA; positions)
    pk_file = session / "peaks" / "peaks.json"
    if pk_file.exists():
        peaks = json.loads(pk_file.read_text(encoding="utf-8"))
        res["peaks"] = peaks
        best = max(peaks, key=lambda r: r["pnp_mpa"])
        res.update(pnp_max_mpa=best["pnp_mpa"], pnp_max_focus=best["focus"],
                   pnp_derated_max_mpa=max(r["pnp_derated_mpa"] for r in peaks),
                   mi_derated_max=max(r["mi_derated"] for r in peaks),
                   mi_derated_full_z_max=max(r["mi_derated_full_z"] for r in peaks),
                   mi_water_max=max(r["mi_water"] for r in peaks),
                   isppa_max_w_cm2=max(r["isppa_w_cm2"] for r in peaks),
                   isppa_derated_max_w_cm2=max(r["isppa_derated_w_cm2"] for r in peaks),
                   pnp_spread_pct=100 * (max(r["pnp_mpa"] for r in peaks) / min(r["pnp_mpa"] for r in peaks) - 1))
        res["focus_positions"] = focus_positions(peaks)
        if len(peaks) < preset.n_foci:
            res["notes"].append(f"peaks: {len(peaks)} of {preset.n_foci} foci measured")
    else:
        res["notes"].append("no peaks step")

    # ---- maps
    maps = session / "maps"
    partners = mirror_partners(preset) if mirror else {}
    if mirror and not partners:
        res["notes"].append("--mirror asked but the preset is not mirror-symmetric in y; not used")
    grids = {g: GridData(maps, g, preset.n_foci, partners) for g in
             ("axial_xz", "axial_yz", "zpeak", "plane11", "post")} if maps.exists() else {}
    res["map_sources"] = {g: d.source for g, d in grids.items() if not d.empty}
    spot = maps / "spot_check.csv"
    if spot.exists():  # maps --mode soniq: the scans against single records, per grid
        sp = _read_csv(spot)
        res["soniq_spot_check"] = {g: {"median_ratio": float(np.nanmedian([r["ratio"] for r in sp if r["grid"] == g])),
                                       "points": sum(r["grid"] == g for r in sp)}
                                   for g in dict.fromkeys(r["grid"] for r in sp)}
    for g, d in grids.items():
        if not d.empty and not d.complete:
            res["notes"].append(f"{g}: foci missing ({[k for k, s in d.source.items() if s == 'missing']}); "
                                "I_TA there is not computed")
        if not d.empty and d.short.any():
            res.setdefault("short_window_points", {})[g] = int(d.short.any(axis=0).sum())
        if not d.empty and d.emission.any():
            res.setdefault("emission_window_points", {})[g] = int(d.emission.any(axis=0).sum())
    for g in ("zpeak", "post"):  # how far out grating lobes were looked for (the stage limits +x, 18 Dec)
        d = grids.get(g)
        if d is not None and not d.empty:
            cov = [float(d.pts[:, 0].min()), float(d.pts[:, 0].max()), float(d.pts[:, 1].min()), float(d.pts[:, 1].max())]
            res.setdefault("plane_coverage_mm", {})[g] = cov
            if len({abs(v) for v in cov}) > 1:
                res["notes"].append(f"{g}: plane covers x {cov[0]:g}..{cov[1]:g}, y {cov[2]:g}..{cov[3]:g} mm (not "
                                    "symmetric: the stage's reach)")
    ispta_candidates = []
    ax = [grids[g] for g in ("axial_xz", "axial_yz") if g in grids and not grids[g].empty and grids[g].complete]
    for g in ("axial_xz", "axial_yz"):
        if g in grids and not grids[g].empty and grids[g].complete:
            steps = level_steps(grids[g], duty, ef)
            res.setdefault("level_steps", {})[g] = steps
            for st_ in steps:
                res["notes"].append(f"INVALID: {g}: the level steps {st_['step_db']:+.1f} dB from z {st_['from_z_mm']:g} "
                                    f"to {st_['to_z_mm']:g} mm (limit +/-{LEVEL_STEP_DB:g} dB): the measuring chain "
                                    "changed during the map; retake it")
    if ax:
        z, prof = axial_profile(ax, duty, ef)
        zp, ip = _parabolic_peak(z, prof)
        l3, f3 = width_at(z, prof, 0.5)
        l6, f6 = width_at(z, prof, 0.25)
        res.update(z_peak_mm=zp, z_peak_below_pad_mm=zp - PAD_MM, axial_length_3db_mm=l3, axial_length_3db_closed=f3,
                   axial_length_6db_mm=l6, axial_profile={"z_mm": z, "ita_w_cm2": prof})
        ispta_candidates.append(float(np.nanmax(prof)))
        zd, disc = disc_profile({g: grids[g] for g in ("axial_xz", "axial_yz") if grids.get(g) in ax}, duty, ef)
        if zd.size:
            zm, dm = _parabolic_peak(zd, disc)
            derated = disc * np.array([derate_i(max(v - PAD_MM, 0), f_mhz) for v in zd])
            near = zd[disc >= 0.97 * dm] - PAD_MM
            res.update(disc_depth_below_pad_mm=zm - PAD_MM, disc_ita_max_w_cm2=dm,
                       disc_depth_derated_below_pad_mm=_parabolic_peak(zd, derated)[0] - PAD_MM,
                       disc_depth_within_3pct_mm=[float(near.min()), float(near.max())],
                       disc_profile={"z_mm": zd, "ita_w_cm2": disc})
            res["disc_check"] = {
                g: {"z_mm": float(d.pts[0, 2]),
                    "cuts_over_plane": float(np.interp(d.pts[0, 2], zd, disc)) / disc_mean_plane(d, d.ita(duty, ef))}
                for g, d in grids.items() if not g.startswith("axial") and not d.empty and d.complete}
            if len(ax) < 2:
                res["notes"].append("disc average: only one axial grid, so two radial cuts instead of four")
        # Emission-window vs clean-window agreement is checked per point in the `pulse` step;
        # here, report where the axial maps used each method.
    zg = grids.get("zpeak")
    if zg is not None and not zg.empty and zg.complete:
        ita = zg.ita(duty, ef)
        i = int(np.nanargmax(ita))
        xc, yc, zc = zg.pts[i]
        ispta_candidates.append(float(ita[i]))
        line_x = np.isclose(zg.pts[:, 1], yc) & (np.abs(zg.pts[:, 0] - xc) <= 15)
        line_y = np.isclose(zg.pts[:, 0], xc) & (np.abs(zg.pts[:, 1] - yc) <= 15)
        wx, fx = width_at(zg.pts[line_x, 0], ita[line_x], 0.25)
        wy, fy = width_at(zg.pts[line_y, 1], ita[line_y], 0.25)
        xs, ys, I = regrid(zg.pts, ita, float(np.max(np.abs(zg.pts[:, :2]))))
        res.update(zpeak_plane={"z_mm": float(zc), "peak_x_mm": float(xc), "peak_y_mm": float(yc),
                                "ita_peak_w_cm2": float(ita[i]), "width_6db_x_mm": wx, "width_6db_y_mm": wy,
                                "widths_closed": bool(fx and fy),
                                "area_6db_mm2": float((I >= 0.25 * ita[i]).sum() * (xs[1] - xs[0]) ** 2),
                                "plane_power_w": float(I.sum() * ((xs[1] - xs[0]) / 10) ** 2)},
                   width_6db_x_mm=wx, width_6db_y_mm=wy)
    pg = grids.get("post")
    if pg is not None and not pg.empty and pg.complete:
        ita = pg.ita(duty, ef)
        i = int(np.nanargmax(ita))
        res.update(post_plane={"z_mm": float(pg.pts[i, 2]), "ita_max_w_cm2": float(ita[i]),
                               "at_mm": [float(pg.pts[i, 0]), float(pg.pts[i, 1])]})
    for g in ("plane11",):
        d = grids.get(g)
        if d is not None and not d.empty and d.complete:
            ispta_candidates.append(float(np.nanmax(d.ita(duty, ef))))
    if ispta_candidates:
        ispta = max(ispta_candidates)
        res["ispta_w_cm2"] = ispta
        if "z_peak_mm" in res:
            res["ispta_derated_w_cm2"] = ispta * derate_i(max(res["z_peak_mm"] - PAD_MM, 0), f_mhz)
        if "post_plane" in res:
            res["post_target_ratio"] = res["post_plane"]["ita_max_w_cm2"] / ispta
        off = {}
        for g, d in grids.items():  # every mapped point outside the cylinder, whatever its depth
            if d.empty or not d.complete:
                continue
            v = np.where(np.hypot(d.pts[:, 0], d.pts[:, 1]) > CYLINDER_R_MM + 1e-6, d.ita(duty, ef), np.nan)
            if np.isfinite(v).any():
                j = int(np.nanargmax(v))
                off[g] = {"ratio": float(v[j] / ispta), "at_mm": [float(c) for c in d.pts[j]]}
        if off:
            worst = max(off, key=lambda g: off[g]["ratio"])
            res["offaxis"] = off
            if {"zpeak", "plane11", "post"} <= set(off):
                res.update(offaxis_ratio=off[worst]["ratio"], offaxis_at_mm=off[worst]["at_mm"])
            else:
                res["notes"].append("off-axis check not judged: it needs the 11 mm, z_peak and post-target planes")

    # ---- 11 mm plane: IEC 60601-2-5 equivalents
    d = grids.get("plane11")
    if d is not None and not d.empty and d.complete:
        ita = d.ita(duty, ef)
        xs, ys, I = regrid(d.pts, ita, float(np.max(np.abs(d.pts[:, :2]))))
        pm_sum = plane_metrics(I, xs, ys, float(d.pts[0, 2]), P_W=None, ita_abs_max_Wcm2=res.get("ispta_w_cm2"))
        res["plane11"] = {"plane_sum": pm_sum.as_dict()}
        res["power_plane_sum_w"] = pm_sum.P_W
        res["era_cm2"] = pm_sum.A_ER_cm2
        res["bnr"] = pm_sum.R_BN
        res["bnr_abs"] = pm_sum.R_BN_abs
        res["i_e_plane_sum_w_cm2"] = pm_sum.I_E_Wcm2
        if balance_power_w is not None:
            pm_b = plane_metrics(I, xs, ys, float(d.pts[0, 2]), P_W=balance_power_w,
                                 ita_abs_max_Wcm2=res.get("ispta_w_cm2"))
            res["plane11"]["balance"] = pm_b.as_dict()
            res["i_e_balance_w_cm2"] = pm_b.I_E_Wcm2
        res["i_e_w_cm2"] = max(v for v in (res.get("i_e_balance_w_cm2"), pm_sum.I_E_Wcm2) if v is not None)
    if balance_power_w is not None:
        res["power_w"] = float(balance_power_w)
        res["power_source"] = "radiation-force balance (P_120)"
        if "power_plane_sum_w" in res:
            # The plane sum comes from 100 us pulses extrapolated to the clinical pulse (`pulse`); the balance
            # sees the clinical pulse itself, so the two differ by any drift over the clinical pulse.
            res["plane_sum_vs_balance_pct"] = 100.0 * (res["power_plane_sum_w"] / float(balance_power_w) - 1)
    elif "power_plane_sum_w" in res:
        res["power_w"] = res["power_plane_sum_w"]
        res["power_source"] = "11 mm plane sum (no balance value given)"
        res["notes"].append("power from the 11 mm plane sum: the acceptance value must come from the balance")

    # ---- TIS
    if "axial_profile" in res and "power_w" in res:
        n_on = float(np.mean(preset.apodization.sum(axis=1)))
        a_aprt = n_on * ELEMENT_PITCH_MM ** 2 / 100.0
        res["tis_detail"] = tis_nonscanning(res["axial_profile"]["z_mm"], res["axial_profile"]["ita_w_cm2"],
                                            res["power_w"], f_mhz, a_aprt)
        res["tis"] = res["tis_detail"]["tis"]

    # ---- single fault: drive at the top of the preset's range (Q14-2)
    s = (v_fault / v_drive) ** 2
    res["single_fault"] = {"voltage_v": v_fault, "intensity_scale": s,
                           **{f"{k}_sf": res[k] * s for k in ("ispta_w_cm2", "i_e_w_cm2", "power_w") if k in res},
                           **({"mi_derated_max_sf": res["mi_derated_max"] * v_fault / v_drive}
                              if "mi_derated_max" in res else {})}
    if "ispta_w_cm2" in res:
        res["ispta_sf_w_cm2"] = res["single_fault"]["ispta_w_cm2_sf"]
    if "i_e_w_cm2" in res:
        res["i_e_sf_w_cm2"] = res["single_fault"]["i_e_w_cm2_sf"]
    return res


def focus_positions(peaks: list[dict]) -> dict:
    """Measured peak positions against the preset's: errors, ring radius and rotation."""
    err = [math.dist((r["x_mm"], r["y_mm"]), (r["preset_x_mm"], r["preset_y_mm"])) for r in peaks]
    dz = [r["z_mm"] - r["preset_z_mm"] for r in peaks]
    ring = [r for r in peaks if math.hypot(r["preset_x_mm"], r["preset_y_mm"]) > 0.5]
    out = {"lateral_error_max_mm": max(err), "lateral_error_rms_mm": float(np.sqrt(np.mean(np.square(err)))),
           "axial_offset_mean_mm": float(np.mean(dz)), "axial_offset_range_mm": [min(dz), max(dz)]}
    if ring:
        rot = [math.degrees(math.atan2(r["y_mm"], r["x_mm"]) - math.atan2(r["preset_y_mm"], r["preset_x_mm"]))
               for r in ring]
        rot = [(a + 180) % 360 - 180 for a in rot]
        out.update(ring_radius_mm=float(np.mean([math.hypot(r["x_mm"], r["y_mm"]) for r in ring])),
                   ring_radius_preset_mm=float(np.mean([math.hypot(r["preset_x_mm"], r["preset_y_mm"]) for r in ring])),
                   ring_rotation_deg=float(np.mean(rot)), ring_rotation_sd_deg=float(np.std(rot)))
    return out


# ---------------------------------------------------------------- acceptance
def acceptance(res: dict, spec2: dict, budget: dict | None) -> list[dict]:
    """One row per SPEC-2 / PRODREQ item. Simple acceptance: the value within
    the limits. Guarded: the value plus its expanded uncertainty (k = 2) within."""
    rows = []
    u_table = (budget or {}).get("expanded_uncertainty_k2", {})
    bad_maps = any(res.get("level_steps", {}).values())
    for it in spec2["items"]:
        if it.get("ver") == "balance" and res.get("i_e_balance_w_cm2") is None:
            continue  # judged in the radiation-force balance VER, from this report's ERA-equivalent
        v = res.get(it["key"])
        u_spec = u_table.get(it.get("uncertainty", ""), {})
        u = float("nan")
        if v is not None and u_spec:
            u = abs(v) * u_spec["value"] / 100.0 if u_spec.get("unit") == "%" else float(u_spec["value"])
        lo, hi = it.get("min"), it.get("max")
        if "nominal" in it:
            nom = it["nominal"]
            tol = nom * it["tol_pct"] / 100.0 if "tol_pct" in it else it["tol_abs"]
            lo, hi = nom - tol, nom + tol
        row = {"row": f"A{len(rows) + 1}", "item": it["id"], "requirement": it["label"], "key": it["key"], "value": v, "unit": it.get("unit", ""),
               "min": lo, "max": hi, "U_k2": u, "rule": it.get("rule", "simple"), "source": it.get("source", "")}
        if v is None or not np.isfinite(v):
            row["result"] = "not measured"
        elif bad_maps and any(w in row["source"] for w in ("map", "axial", "plane")):
            row["result"] = "invalid (map level step)"
        elif it.get("rule") == "guarded":
            if not np.isfinite(u):
                row["result"] = "no uncertainty"
            else:
                ok = (lo is None or v - u >= lo) and (hi is None or v + u <= hi)
                row["result"] = "pass" if ok else "fail"
        else:
            ok = (lo is None or v >= lo) and (hi is None or v <= hi)
            row["result"] = "pass" if ok else "fail"
        rows.append(row)
    return rows


# ---------------------------------------------------------------- outputs
DB_FLOOR = -30.0  # dB plots: relative to each plot's own peak, down to this


def _db(v: np.ndarray) -> np.ndarray:
    return np.clip(10 * np.log10(np.maximum(v, 1e-30) / np.nanmax(v)), DB_FLOOR, 0.0)


def _square(ax, half: float, **kw) -> None:
    ax.plot([-half, half, half, -half, -half], [-half, -half, half, half, -half], **kw)


def _circle(ax, radius: float, **kw) -> None:
    a = np.linspace(0, 2 * np.pi, 181)
    ax.plot(radius * np.cos(a), radius * np.sin(a), **kw)


def figures(session: Path, res: dict, preset, out_dir: Path) -> list[tuple[str, str]]:
    """Beam plots of the summed time-averaged intensity; returns (file, caption) for the report.
    Axial grids: linear and dB. Planes: the whole plane in dB (where grating or side lobes would
    show) and the fine region on a linear scale with the -6 dB contour and the 10 mm radius cylinder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    maps = session / "maps"
    ef, duty = res["energy_fraction"], preset.duty
    plan = json.loads((maps / "plan.json").read_text()) if (maps / "plan.json").exists() else {}
    out: list[tuple[str, str]] = []
    db_levels = np.linspace(DB_FLOOR, 0, 31)
    for g in ("axial_xz", "axial_yz", "zpeak", "plane11", "post"):
        if not maps.exists():
            break
        d = GridData(maps, g, preset.n_foci, mirror_partners(preset) if "mirrored" in str(res.get("map_sources"))
                     else None)
        if d.empty or not d.complete:
            continue
        ita = d.ita(duty, ef)
        ok = np.isfinite(ita)  # points with no I_PA for some focus are left out of the plot
        if ok.sum() < 3:
            continue
        ita, pts = ita[ok], d.pts[ok]
        peak = float(np.nanmax(ita))
        if g.startswith("axial"):
            lat = pts[:, 0] if g == "axial_xz" else pts[:, 1]
            ax_name = "x" if g == "axial_xz" else "y"
            fig, axs = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
            for axx, vals, levels, label in ((axs[0], ita, 30, "I_TA (W/cm2)"),
                                             (axs[1], _db(ita), db_levels, "I_TA (dB re its peak)")):
                sc = axx.tricontourf(lat, pts[:, 2], vals, levels=levels)
                fig.colorbar(sc, ax=axx, label=label)
                axx.set_xlabel(f"{ax_name} (mm)")
                axx.set_ylabel("z from array face (mm)")
                axx.invert_yaxis()
            axs[0].tricontour(lat, pts[:, 2], ita, levels=[0.5 * peak], colors="w", linewidths=0.8)
            if "z_peak_mm" in res:
                axs[0].axhline(res["z_peak_mm"], color="w", ls=":", lw=0.8)
            for axx in axs:
                for edge in (-CYLINDER_R_MM, CYLINDER_R_MM):
                    axx.axvline(edge, color="r", lw=0.8)
            axs[0].set_title(f"{g}: linear; white: -3 dB, dotted: z_peak")
            axs[1].set_title(f"{g}: dB")
            cap = (f"{g}: summed time-averaged intensity in the {ax_name}-z plane through the axis, peak "
                   f"{peak:.3g} W/cm2. Left linear (-3 dB contour; z_peak dotted), right dB. "
                   f"Red: the {CYLINDER_R_MM:g} mm radius cylinder.")
        else:
            z = float(pts[0, 2])
            inner = float((plan.get(g) or {}).get("inner_half_mm") or 15.0)
            fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
            sc = axs[0].tricontourf(pts[:, 0], pts[:, 1], _db(ita), levels=db_levels)
            fig.colorbar(sc, ax=axs[0], label="I_TA (dB re its peak)")
            _square(axs[0], inner, color="w", lw=0.6, ls="--")
            axs[0].plot(pts[:, 0], pts[:, 1], ",", color="k", alpha=0.3)
            cov = (res.get("plane_coverage_mm") or {}).get(g)
            axs[0].set_title(f"{g} (z {z:g} mm): whole plane, dB" +
                             (f"; scanned x {cov[0]:g}..{cov[1]:g}, y {cov[2]:g}..{cov[3]:g}" if cov else ""))
            fine = (np.abs(pts[:, 0]) <= inner + 1e-6) & (np.abs(pts[:, 1]) <= inner + 1e-6)
            sc = axs[1].tricontourf(pts[fine, 0], pts[fine, 1], ita[fine], levels=30)
            fig.colorbar(sc, ax=axs[1], label="I_TA (W/cm2)")
            axs[1].tricontour(pts[fine, 0], pts[fine, 1], ita[fine], levels=[0.25 * peak], colors="w", linewidths=0.9)
            off = (res.get("offaxis") or {}).get(g)
            for axx in axs:
                _circle(axx, CYLINDER_R_MM, color="r", lw=0.8)
                if off:
                    axx.plot(*off["at_mm"][:2], "r+", ms=10)
            axs[1].set_title(f"{g}: fine region, linear; white: -6 dB, red: {CYLINDER_R_MM:g} mm radius")
            for axx in axs:
                axx.set_xlabel("x (mm)")
                axx.set_ylabel("y (mm)")
                axx.set_aspect("equal")
            cap = (f"{g}: summed time-averaged intensity at z = {z:g} mm, peak {peak:.3g} W/cm2. Left: the whole "
                   f"scanned plane in dB re its peak (floor {DB_FLOOR:g} dB; dots are measured points, dashed the "
                   f"fine region). Right: the fine region, linear, with the -6 dB contour. Red: the "
                   f"{CYLINDER_R_MM:g} mm radius cylinder"
                   + (f"; + marks the largest value outside it, {100 * off['ratio']:.0f} % of the I_TA peak." if off
                      else "."))
        fig.savefig(out_dir / f"{g}.png", dpi=120)
        plt.close(fig)
        out.append((f"{g}.png", cap))
    if "axial_profile" in res:
        fig, axx = plt.subplots(figsize=(6, 4), constrained_layout=True)
        axx.plot(np.array(res["axial_profile"]["z_mm"]) - PAD_MM, res["axial_profile"]["ita_w_cm2"], "o-", color="0.6",
                 ms=3, label="largest value")
        if "disc_profile" in res:
            axx.plot(np.array(res["disc_profile"]["z_mm"]) - PAD_MM, res["disc_profile"]["ita_w_cm2"], "o-", color="C0",
                     label=f"average over {DISC_R_MM:g} mm radius")
            axx.axvline(res["disc_depth_below_pad_mm"], color="C0", lw=0.8, ls="--")
        axx.set_ylim(0, None)
        axx.legend()
        axx.set_xlabel("depth below the pad (mm)")
        axx.set_ylabel("I_TA (W/cm2)")
        fig.savefig(out_dir / "axial_profile.png", dpi=120)
        plt.close(fig)
        out.insert(0, ("axial_profile.png", "Summed I_TA at each depth: averaged over a disc of "
                                            f"{DISC_R_MM:g} mm radius on the beam axis (its maximum, dashed, is the "
                                            "beam's depth), and the largest value."))
    if "peaks" in res:
        pk = res["peaks"]
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axs[0].bar([r["focus"] for r in pk], [r["pnp_mpa"] for r in pk])
        axs[0].set_xlabel("focus")
        axs[0].set_ylabel("PNP at the focus peak (MPa, water)")
        axs[1].plot([r["preset_x_mm"] for r in pk], [r["preset_y_mm"] for r in pk], "o", mfc="none", label="preset")
        axs[1].plot([r["x_mm"] for r in pk], [r["y_mm"] for r in pk], "x", label="measured")
        for r in pk:
            axs[1].annotate(str(r["focus"]), (r["x_mm"], r["y_mm"]), fontsize=7)
        axs[1].set_aspect("equal")
        axs[1].legend()
        axs[1].set_xlabel("x (mm)")
        axs[1].set_ylabel("y (mm)")
        fig.savefig(out_dir / "peaks.png", dpi=120)
        plt.close(fig)
        out.append(("peaks.png", "Per-focus PNP at each focus's peak, and the measured peak positions against "
                                 "the preset's."))
    return out


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "-" if not np.isfinite(v) else f"{v:.{nd}g}"
    return str(v)


def report(res: dict, st: dict, spec2: dict | None, budget: dict | None,
           figs: list[tuple[str, str]] | None = None) -> str:
    acc = res.get("acceptance", [])
    n_pass = sum(a["result"] == "pass" for a in acc)
    verdict = "PASS" if acc and n_pass == len(acc) else "NOT PASSED"
    L = ["# VER-14 acoustic output characterization: test report", "",
         f"**Result: {verdict}** ({n_pass} of {len(acc)} acceptance rows pass). "
         "The operator checks each row of the acceptance table below.", ""]
    ms = st.get("method_session") or {}
    L += [f"- Set-up checks: depth calibration {'OK' if st.get('depth_ok') else 'FAILED'}, "
          f"array tilt {'OK' if st.get('tilt_ok') else 'FAILED'}, map level continuity "
          f"{('FAILED' if any(res['level_steps'].values()) else 'OK') if res.get('level_steps') else 'not checked'}",
          f"- Method validation used: `{ms.get('path', 'none')}` (last step {ms.get('last_step_at', '-')}): "
          f"one-cycle check {ms.get('rfcheck_ok')}, emission window {ms.get('pickup_ok')}, pulse length "
          f"{ms.get('pulse_check_ok')}, train vs focus {ms.get('train_check_ok')}"]
    L += [f"- Array: {st.get('array_serial') or '-'}; console: {st.get('console_serial') or '-'}; "
          f"operator: {st.get('operator') or '-'}",
          f"- Preset: `{Path(res['preset']['path']).name}`, SHA-256 `{res['preset']['sha256']}`",
          f"- Drive {res['drive_voltage_v']:.3f} V (preset {res['preset']['voltage_nominal']} V, range "
          f"{res['preset']['voltage_range']}); duty {res['preset']['duty']:.3f}",
          f"- Water {_water_temp_text(st)}, dissolved oxygen {st.get('water_do_mg_l') or 'NOT MEASURED'} mg/L; "
          f"scope {_fmt(st.get('scope_bits'), 3)} bits"]
    if res.get("emission_window_points"):
        pts = ", ".join(f"{g} {n}" for g, n in res["emission_window_points"].items())
        L.append(f"- Points read from the emission window (under one clean cycle): {pts}; their intensity "
                 f"uncertainty is the emission vs clean spread `pickup` measured, "
                 f"{_fmt(st.get('emission_window_spread_pct'), 3)} %")
    L.append("")
    if spec2:
        L += [f"SPEC-2 values: {spec2.get('spec2_version', '?')} ({spec2.get('status', '')}). "
              f"Uncertainty budget: {(budget or {}).get('status', 'none')}.", "",
              "| Row | Item | Requirement | Value | Limits | U (k=2) | Rule | Result |", "|---|---|---|---|---|---|---|---|"]
        for a in res.get("acceptance", []):
            lim = f"{_fmt(a['min'])} to {_fmt(a['max'])}"
            L.append(f"| {a['row']} | {a['item']} | {a['requirement']} | {_fmt(a['value'])} {a['unit']} | {lim} | {_fmt(a['U_k2'], 2)} "
                     f"| {a['rule']} | **{a['result']}** |")
        L.append("")
    if res.get("i_e_balance_w_cm2") is None and "era_cm2" in res:
        L += ["## For the radiation-force balance VER", "",
              "Output power and effective intensity are judged there, with these values from this report:", "",
              f"- ERA-equivalent (11 mm plane): {_fmt(res.get('era_cm2'))} cm2",
              f"- Power summed over the 11 mm plane: {_fmt(res.get('power_plane_sum_w'))} W",
              f"- Effective intensity from the plane sum: {_fmt(res.get('i_e_plane_sum_w_cm2'))} W/cm2", ""]
    L += ["## Values", "", "| Quantity | Value |", "|---|---|"]
    for k in ("frequency_khz", "pnp_max_mpa", "pnp_derated_max_mpa", "mi_water_max", "mi_derated_max",
              "mi_derated_full_z_max", "isppa_max_w_cm2", "isppa_derated_max_w_cm2", "pnp_spread_pct", "ispta_w_cm2",
              "ispta_derated_w_cm2", "ispta_sf_w_cm2", "disc_depth_below_pad_mm",
              "disc_depth_derated_below_pad_mm", "disc_ita_max_w_cm2", "z_peak_mm", "z_peak_below_pad_mm",
              "width_6db_x_mm", "width_6db_y_mm", "axial_length_3db_mm", "axial_length_6db_mm", "offaxis_ratio",
              "post_target_ratio",
              "power_w", "power_source", "power_plane_sum_w", "plane_sum_vs_balance_pct", "era_cm2", "bnr", "bnr_abs",
              "i_e_w_cm2",
              "i_e_plane_sum_w_cm2", "i_e_balance_w_cm2", "i_e_sf_w_cm2", "tis"):
        if k in res:
            L.append(f"| {k} | {_fmt(res[k])} |")
    if "disc_check" in res:
        lo, hi = res["disc_depth_within_3pct_mm"]
        L += ["", "## Depth and off-axis detail", "",
              f"- The {DISC_R_MM:g} mm radius average is within 3 % of its maximum from {lo:.1f} to {hi:.1f} mm below the pad.",
              "- That average from the axial cuts against the whole plane: " +
              ", ".join(f"{c['cuts_over_plane']:.2f} at z {c['z_mm']:g} mm" for c in res["disc_check"].values()) + "."]
        L += [f"- Largest I_TA outside {CYLINDER_R_MM:g} mm radius, {g}: {100 * o['ratio']:.1f} % of the peak at "
              f"({o['at_mm'][0]:g}, {o['at_mm'][1]:g}, z {o['at_mm'][2]:g}) mm" for g, o in res.get("offaxis", {}).items()]
    if "focus_positions" in res:
        L += ["", "## Focus positions (against the preset)", ""]
        L += [f"- {k}: {_fmt(v) if not isinstance(v, list) else v}" for k, v in res["focus_positions"].items()]
    if "peaks" in res:
        L += ["", "## Per-focus peaks", "", "| Focus | x | y | z | preset x,y,z | PNP (MPa) | sd % | ISPPA | MI derated |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in res["peaks"]:
            L.append(f"| {r['focus']} | {r['x_mm']:.2f} | {r['y_mm']:.2f} | {r['z_mm']:.2f} | "
                     f"{r['preset_x_mm']:.2f}, {r['preset_y_mm']:.2f}, {r['preset_z_mm']:.2f} | {r['pnp_mpa']:.4g} | "
                     f"{_fmt(r['pnp_sd_pct'], 2)} | {r['isppa_w_cm2']:.4g} | {r['mi_derated']:.3f} |")
    if figs:
        L += ["", "## Beam plots", ""]
        for f, cap in figs:
            L += [f"![{f}]({f})", "", f"*{cap}*", ""]
    if res.get("map_sources"):
        L += ["", "## Map sources", ""]
        for g, s in res["map_sources"].items():
            other = {k: v for k, v in s.items() if v != "measured"}
            kinds = set(other.values())
            L.append(f"- {g}: " + ("all foci measured" if not other else
                                   f"all foci {kinds.pop()}" if len(other) == len(s) and len(kinds) == 1 else str(other)))
    if res.get("notes"):
        L += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]]
    return "\n".join(L) + "\n"
