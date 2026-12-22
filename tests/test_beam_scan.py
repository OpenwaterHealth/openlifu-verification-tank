"""Blind beam test: limits, locked predictions, and that the scoring picks the right model."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.preset_foci import element_positions_mm, load_preset

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bs = _load("beam_scan")
bsa = _load("beam_scan_analysis")
bm = bs.bm
POS = element_positions_mm()
C = 1475.0


def test_beams_stay_inside_the_clinical_limits():
    base = load_preset(); pp = bs.beam_preset(base, POS, C)
    assert pp.n_foci == 16 and pp.apodization.sum(1).max() <= bs.MAX_ACTIVE
    assert pp.delays_s.min() >= 0 and pp.delays_s.max() < 12e-6
    on = pp.apodization[[i for i, b in enumerate(bs.BEAMS) if b[0] == "checker"]] > 0
    N = bm.neighbours(POS)
    assert all((N[np.ix_(o, o)] == 0).all() for o in on)              # nobody's neighbour fires
    new, ref = bs.check_pressure(base, pp, POS, 28.6, C, bm.load_models()["loading"])
    assert 0.2 < new < 1.1 * ref
    pts = bs.scan_points(24, 2, 3, (35, 50))
    assert len(pts) == 1178 and min(p["z"] for p in pts) >= bs.v14.MIN_Z_MM
    # a useful steady window at every point
    for p in pts:
        h = (p["x"], p["y"], p["z"])
        for d, o in zip(pp.delays_s, pp.apodization > 0):
            lo, hi = bs.steady_window_us(h, d[o] * 1e6, POS[o], 100.0, C, 0.5)
            assert hi - lo > 40


def test_loading_changes_the_block_but_not_the_checkerboard():
    m = bm.load_models(); pp = bs.beam_preset(load_preset(), POS, C); k = {**m["loading"], "load": 0.0}
    r = np.abs(bm.drive(m["loading"], POS, pp.delays_s, pp.apodization, 1.0)).sum(0) / np.abs(bm.drive(k, POS, pp.delays_s, pp.apodization, 1.0)).sum(0)
    ap = np.array([a for a, _ in bs.BEAMS])
    assert np.allclose(r[ap == "checker"], 1.0) and not np.allclose(r[ap == "block"], 1.0, atol=0.02)
    # in step (unfocused), an element with four driven neighbours loses about a third; focusing puts neighbours out of step
    A = np.abs(bm.drive(m["loading"], POS, 0 * pp.delays_s[:1], pp.apodization[:1], 1.0))[:, 0] / m["loading"]["sens"]
    assert 0.6 < A[np.abs(POS[:, :2]).max(1) < 10].mean() < 0.75


@pytest.fixture(scope="module")
def planned():
    base = load_preset(); pp = bs.beam_preset(base, POS, C); pts = bs.scan_points(24, 2, 3, (35, 50))
    return pp, pts


@pytest.mark.parametrize("truth", ["loading", "soft_edge", "openlifu_crosstalk"])
def test_scoring_finds_the_true_model(planned, tmp_path, truth):
    """The 'tank' is one of the models, 5 % low, with 3 % scatter and the stage 0.3/-0.2/0.8 mm off."""
    pp, pts = planned; d = tmp_path / "beam_scan"; d.mkdir(); models = bm.load_models()
    sha = bs.write_predictions(d / "predictions.npz", pts, POS, pp, 28.6, C)
    (d / "plan.json").write_text(json.dumps(dict(beams=pp.data["beams"], primary="loading", predictions_sha256=sha, locked_at="",
                                                 models_sha256=bs.models_hash(models), voltage=28.6, sos_m_s=C,
                                                 delays_s=pp.delays_s.tolist(), apodization=pp.apodization.tolist())))
    h = np.array([(p["x"], p["y"], p["z"]) for p in pts]) + (0.3, -0.2, 0.8)
    P = bm.predict(models[truth], h, POS, pp.delays_s, pp.apodization, 28.6, C)
    rng = np.random.default_rng(0)
    M = 0.95 * np.abs(P * np.exp(0.03 * rng.standard_normal(P.shape)) + 5e-4 * rng.standard_normal(P.shape))
    bs.v14.write_csv(d / "readings.csv", [dict(point=i, beam=b, amp_mpa=M[i, b], noise_mpa_rms=5e-4)
                                          for i in range(len(pts)) for b in range(16)])
    s = bsa.main([str(tmp_path)])
    best = {a: min(s["shape_db"], key=lambda m: s["shape_db"][m][a]) for a in ("block", "ring")}
    assert set(best.values()) == {truth}
    assert np.allclose(s["stage_shift_mm"][truth], (0.3, -0.2, 0.8), atol=0.05)
    assert all(s["checks"].values()) == (truth == "loading"), s["checks"]
    assert s["blind"]["shape_db"][truth]["block"] > s["shape_db"][truth]["block"]


def test_changed_predictions_are_refused(planned, tmp_path):
    pp, pts = planned; d = tmp_path / "beam_scan"; d.mkdir()
    sha = bs.write_predictions(d / "predictions.npz", pts[:50], POS, pp, 28.6, C)
    (d / "plan.json").write_text(json.dumps(dict(beams=pp.data["beams"], primary="loading", predictions_sha256=sha, locked_at="")))
    bs.write_predictions(d / "predictions.npz", pts[:50], POS, pp, 28.6, C + 5)
    with pytest.raises(SystemExit, match="not the file that was locked"):
        bsa.load(d)


@pytest.mark.slow
def test_beam_scan_on_the_fake_tank(tmp_path):
    v14 = bs.v14; sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    v14.main(["session", *common, "--water-temp-c", "22"])
    v14.main(["depth", *common, "--repeats", "4"])
    v14.main(["align", *common])
    grid = ["--half", "24", "--step-mm", "24", "--xy-step-mm", "24", "--z-xy", "35", "--ref-every", "40"]
    bs.main([*common, *grid, "--dry-run"])
    locked = json.loads((sess / "beam_scan" / "plan.json").read_text())
    assert not (sess / "beam_scan" / "readings.csv").exists()
    bs.main([*common, *grid])
    assert json.loads((sess / "beam_scan" / "plan.json").read_text()) == locked      # locked before the scan, untouched by it
    plan, pts, plane, pred, M, N = bsa.load(sess / "beam_scan")
    assert np.isfinite(M).all() and len(pts) == 2 * 3 * 12 + 9
    # the fake tank is 64 point sources; its stage labels are off by what the depth and align steps left
    off = v14.session_state(sess)["fake_stage"]["label_off"]
    h = pts - np.array([off[k] for k in "012"])
    d = np.array(plan["delays_s"]); on = np.array(plan["apodization"]); f = 0.4
    R = np.linalg.norm(h[:, None] - POS[None], axis=2); st = v14.SOS_WATER_DEFAULT * 1e-3
    T = np.abs(np.exp(-2j * np.pi * f * R / st) / R @ (on * np.exp(-2j * np.pi * f * d * 1e6)).T)
    k = T > 0.3 * T.max(0)
    assert np.std(np.log(M / T)[k]) < 0.015
    bsa.main([str(sess)])
    assert (sess / "beam_scan" / "analysis" / "beams_block.png").exists()
