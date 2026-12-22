"""Element scan: pass presets, the clean-tail lock-in, and the face back-projection telling
crosstalk, a wider element and a radiating border apart (synthetic planes, no hardware)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.preset_foci import element_positions_mm, load_preset

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


es = _load("element_scan")
esa = _load("element_scan_analysis")


def test_passes_fire_one_element_each_and_fit_the_16_profiles():
    base = load_preset()
    pos = element_positions_mm()
    q = es.parse_elements("quadrant", pos)
    assert len(q) == 16 and len(set(q)) == 16
    passes = es.element_passes(base, list(range(1, 65)))
    assert len(passes) == 4
    for p in passes:
        assert p.n_foci == 16
        assert (p.apodization.sum(1) == 1).all() and (p.delays_s == 0).all()
        assert p.voltage == base.voltage and p.frequency_khz == base.frequency_khz
    assert sorted(np.argmax(np.vstack([p.apodization for p in passes]), 1) + 1) == list(range(1, 65))


def test_lockin_reads_amplitude_and_phase_from_a_short_tail():
    f = 400.0
    t = np.arange(0, 120, 0.01)
    A = 0.3 * np.exp(1j * 0.7)
    v = np.real(A * np.exp(1j * 2 * np.pi * f / 1000 * t)) + 0.01
    lo, hi = es.tail_window_us((0, 0, 12.0), 100.0, 1482.0, 0.5)
    assert (hi - lo) * f / 1000 > 2.5
    a = es.lockin(t, v, f, lo, hi)
    assert abs(a) == pytest.approx(0.3, rel=1e-3) and np.angle(a) == pytest.approx(0.7, abs=1e-3)
    assert np.isnan(es.lockin(t, v, f, 50.0, 51.0))  # under a cycle: no reading


def _planes(model, els, pos, ax, z, k):
    out = {}
    for e in els:
        p = pos[e - 1]
        F = esa.piston_plane(ax, ax, z, p, k, width=5.6 if model == "wide" else 4.7)
        if model == "xt":
            for q in pos:
                if 4.9 < np.hypot(*(q - p)) < 5.1:
                    F = F + 0.12 * esa.piston_plane(ax, ax, z, q, k)
        if model == "border" and abs(p[0]) > 17:
            s = np.sign(p[0])
            for yc in p[1] + np.array([-1.76, -0.59, 0.59, 1.76]):
                F = F + esa.piston_plane(ax, ax, z, (s * 20.6, yc), k, width=1.5, ns=2) * (1.175 / 1.5)
        out[e] = F
    return out


@pytest.mark.parametrize("model", ["piston", "xt", "wide", "border"])
def test_backprojection_tells_the_coupling_models_apart(model):
    pos = element_positions_mm()[:, :2]
    z, k = 12.0, 2 * np.pi * 400e3 / 1482.0
    ax = np.arange(-27.0, 27.01, 1.5)
    edge = [i + 1 for i in range(64) if abs(pos[i, 0]) > 17 and abs(pos[i, 1]) < 10][:2]
    out = []
    for e, P in _planes(model, edge, pos, ax, z, k).items():
        P0 = esa.backproject(P, 1.5, z, k)
        R0 = esa.backproject(esa.piston_plane(ax, ax, z, pos[e - 1], k), 1.5, z, k)
        a, r = esa.element_metrics(P0, ax, ax, pos[e - 1], pos), esa.element_metrics(R0, ax, ax, pos[e - 1], pos)
        nb = np.array([a[f"nbr_{s}_db"] - r[f"nbr_{s}_db"] for s in ("xp", "xm", "yp", "ym")])
        nb = nb[np.isfinite(nb)]
        # edge elements at x = +-17.5: y runs along the array edge, x across it
        out.append((nb.min(), np.abs(nb).max(), a["width_y_mm"] - r["width_y_mm"], a["border_db"] - r["border_db"]))
    nb_min, nb_absmax, width_along, border = np.median(out, axis=0)
    if model == "piston":
        assert nb_absmax < 1 and abs(width_along) < 0.3 and abs(border) < 1
    elif model == "xt":       # every neighbour lights up, with the driven element's phase
        assert nb_min > 6 and abs(width_along) < 0.5
    elif model == "wide":     # one wider patch: wider along the edge, the inward neighbour does not light up
        assert width_along > 0.7 and nb_min < 0
    else:                     # radiating border: the strip outside lights up, nothing else changes
        assert border > 6 and nb_absmax < 1.5 and abs(width_along) < 0.3


@pytest.mark.slow
def test_element_scan_on_the_fake_tank(tmp_path):
    """session -> depth -> align -> a small element scan -> analysis, on the simulated tank."""
    v14 = sys.modules.get("ver14_acoustic") or _load("ver14_acoustic")
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    v14.main(["session", *common, "--water-temp-c", "22"])
    v14.main(["depth", *common, "--repeats", "4"])
    v14.main(["align", *common])
    es.main([*common, "--half", "6", "--step-mm", "1.5", "--ref-every", "40", "--keep-every", "20"])
    import csv
    rows = list(csv.DictReader((sess / "element_scan" / "plane_z12_p1.csv").open()))
    assert len(rows) == 81 * 16
    assert all(float(r["tail_cycles"]) > 2 for r in rows)
    ref = list(csv.DictReader((sess / "element_scan" / "ref_check.csv").open()))
    assert all(abs(float(r["change_db"])) < 1 for r in ref)
    es.main([*common, "--half", "6", "--step-mm", "1.5"])  # resumes: nothing left to take
    assert len(list(csv.DictReader((sess / "element_scan" / "plane_z12_p1.csv").open()))) == 81 * 16
    esa.main([str(sess)])
    assert (sess / "element_scan" / "analysis_z12" / "metrics.csv").exists()


def test_averaged_face_survives_timing_scatter():
    """Random phase per reading (30 deg) fakes neighbour coupling per element; the averaged face does not show it."""
    pos = element_positions_mm()[:, :2]
    z, k = 12.0, 2 * np.pi * 400e3 / 1482.0
    ax = np.arange(-25.0, 25.01, 1.5)
    els = [i + 1 for i in range(64) if np.abs(pos[i]).max() < 17]
    rng = np.random.default_rng(0)
    jit = lambda s: np.exp(1j * np.radians(30) * rng.standard_normal(s))
    cen = [pos[e - 1] for e in els]
    clean = [esa.piston_plane(ax, ax, z, p, k) for p in cen]
    _, _, m = esa.averaged_face([P * jit(P.shape) for P in clean], cen, ax, ax, z, k)
    assert m["neighbour_x"] < 0.05 and m["neighbour_y"] < 0.05
    xt = [P + sum(0.12 * esa.piston_plane(ax, ax, z, q, k) for q in pos if 4.9 < np.hypot(*(q - p)) < 5.1) for P, p in zip(clean, cen)]
    _, _, m = esa.averaged_face([P * jit(P.shape) for P in xt], cen, ax, ax, z, k)
    assert 0.08 < m["neighbour_x"] < 0.17 and 0.08 < m["neighbour_y"] < 0.17
    assert 20 < esa.timing_scatter_deg(clean[0] * jit(clean[0].shape), ax, ax, cen[0], z, k) < 40
