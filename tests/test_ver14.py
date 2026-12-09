"""VER-14 scripted acquisition: preset geometry, train segmentation, analysis
helpers, and a fake end-to-end session (no hardware)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.preset_foci import fit_foci, load_preset
from openlifu_verification.soniq_client import Waveform
from openlifu_verification import ver14_analysis as va

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("ver14_acoustic", ROOT / "scripts" / "ver14_acoustic.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ver14_acoustic"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_released_preset_is_centre_plus_ring_of_15_at_3_35_mm_35_mm():
    """The bundled release preset encodes 3.35 mm at z = 35 mm, not SPEC-2 item 5's 2.96 mm at 33 mm."""
    foci = fit_foci(load_preset())
    assert len(foci) == 16
    assert all(f.fit_rms_ns < 0.05 for f in foci)
    assert math.hypot(foci[0].x_mm, foci[0].y_mm) < 1e-3 and foci[0].z_mm == pytest.approx(35.0, abs=0.01)
    ring = foci[1:]
    assert [math.hypot(f.x_mm, f.y_mm) for f in ring] == pytest.approx([3.35] * 15, abs=0.005)
    assert [f.z_mm for f in ring] == pytest.approx([35.0] * 15, abs=0.01)
    ang = np.degrees(np.unwrap([math.atan2(f.y_mm, f.x_mm) for f in ring]))
    assert np.diff(ang) == pytest.approx([24.0] * 14, abs=0.01)
    assert (ring[0].x_mm, ring[0].y_mm) == pytest.approx((3.35, 0.0), abs=0.005)


def test_mirror_partners_pair_foci_across_y():
    p = va.mirror_partners(load_preset())
    assert p[1] == 1 and p[2] == 2
    assert p[3] == 16 and p[9] == 10


def test_segment_retimes_each_pulse_to_its_own_emission():
    dt, td, T = 0.05, 114.3, 1250.0
    n = int(3 * T / dt)
    t = np.arange(n) * dt - 20.0  # emission frame of pulse 1
    v = np.zeros(n)
    for k in range(3):  # a marker 10 us after each pulse's emission
        v[np.searchsorted(t, k * T + 10.0)] = k + 1
    tb = dt * n / 10.0
    wf = Waveform(volts=v, timebase_us=tb, delay_us=t[0] + td + tb, volts_per_div=0.01)
    assert wf.time_from_trigger_us()[0] - td == pytest.approx(-20.0)
    s = _script()
    for k in (1, 2, 3):
        seg = s.segment(wf, k, T, td)
        ts = seg.time_from_trigger_us() - td
        assert ts[0] == pytest.approx(-20.0, abs=dt)
        assert ts[np.argmax(seg.volts)] == pytest.approx(10.0, abs=dt)
        assert seg.volts.max() == k


def test_width_at_gaussian():
    x = np.arange(-20, 20.01, 0.5)
    v = np.exp(-x ** 2 / (2 * 3.0 ** 2))
    w, closed = va.width_at(x, v, 0.5)
    assert closed and w == pytest.approx(2 * 3.0 * math.sqrt(2 * math.log(2)), rel=0.01)
    w, closed = va.width_at(x[x > -2], v[x > -2], 0.25)
    assert not closed


def test_acceptance_simple_and_guarded():
    spec = {"items": [
        {"id": "a", "label": "nominal", "key": "p", "nominal": 1.0, "tol_pct": 10, "uncertainty": "u"},
        {"id": "b", "label": "hard", "key": "i", "max": 3.0, "rule": "guarded", "uncertainty": "u"},
        {"id": "c", "label": "missing", "key": "nope", "max": 1.0}]}
    budget = {"expanded_uncertainty_k2": {"u": {"value": 10.0, "unit": "%"}}}
    rows = va.acceptance({"p": 1.09, "i": 2.8}, spec, budget)
    assert [r["result"] for r in rows] == ["pass", "fail", "not measured"]  # 2.8 + 0.28 > 3
    rows = va.acceptance({"p": 1.11, "i": 2.7}, spec, budget)
    assert [r["result"] for r in rows][:2] == ["fail", "pass"]


def test_tis_respects_break_point_depth():
    z = np.arange(10, 66, 2.5)
    ita = np.interp(z, [10, 35, 65], [0.2, 1.0, 0.4])
    r = va.tis_nonscanning(z, ita, 1.5, 0.4, a_aprt_cm2=8.5)
    assert r["z_bp_mm"] == pytest.approx(1.69 * math.sqrt(8.5) * 10)
    assert r["tis"] <= r["tis_all_z"]
    assert r["z_at_max_mm"] >= r["z_bp_mm"]


def test_fake_session_end_to_end(tmp_path):
    """Every step on the simulated tank, tiny grids: the plumbing from session to report."""
    s = _script()
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
    s.main(["depth", *common, "--repeats", "4"])
    s.main(["align", *common])
    s.main(["acq", *common, "--acq-singles", "4", "--acq-averages", "4", "--acq-records", "2", "--averages", "4"])
    s.main(["pulse", *common, "--pulse-lengths-us", "100", "200", "--pulse-repeats", "2", "--averages", "2"])
    s.main(["rfcheck", *common, "--rf-depths", "11", "25", "30", "35", "--rf-foci", "1", "--rf-records", "4",
            "--averages", "2"])
    s.main(["train", *common, "--train-repeats", "3", "--averages", "2"])
    s.main(["peaks", *common, "--foci", "1-2", "--peak-repeats", "3", "--averages", "2"])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "axial": {"lateral_half_mm": 4, "lateral_step_mm": 2, "z_from_mm": 20, "z_to_mm": 50, "z_step_mm": 10},
        "zpeak": {"inner_half_mm": 4, "inner_step_mm": 2, "outer_half_mm": 12, "outer_step_mm": 6},
        "plane11": {"inner_half_mm": 6, "inner_step_mm": 3, "outer_half_mm": 12, "outer_step_mm": 6},
        "post": {"inner_half_mm": 4, "inner_step_mm": 4, "outer_half_mm": 12, "outer_step_mm": 12}}))
    s.main(["maps", *common, "--plan", str(plan)])
    st = json.loads((sess / "session.json").read_text())
    assert st["depth_ok"] and st["tilt_ok"] and st["pulse_check_ok"] and st["train_check_ok"]
    assert st["acq_ok"] and st["rfcheck_ok"] and st["noise_random"] and st["emission_ok"]
    assert 0.5 <= st["clean_start_margin_us"] <= 3.0
    assert st["frequency"]["frequency_khz"] == pytest.approx(400.0, abs=1.0)
    res = s.main(["analyze", "--session", str(sess)])
    assert res["map_sources"]["plane11"] == {k: "measured" for k in range(1, 17)}
    for k in ("ispta_w_cm2", "z_peak_mm", "width_6db_x_mm", "sidelobe_ratio", "post_target_ratio", "era_cm2",
              "bnr", "i_e_w_cm2", "tis", "ispta_sf_w_cm2"):
        assert np.isfinite(res[k]), k
    assert res["ispta_sf_w_cm2"] == pytest.approx(res["ispta_w_cm2"] * (35 / 30) ** 2)
    assert res["focus_positions"]["lateral_error_max_mm"] < 0.3
    assert (sess / "analysis" / "report.md").exists() and (sess / "analysis" / "acceptance.csv").exists()


def test_switching_noise_settle_and_averaging():
    """Switching spikes random from pulse to pulse: averaging lowers them as 1/sqrt(n),
    and the settle time after the last edge is finite and a few microseconds."""
    from openlifu_verification.soniq_shot import averaging_gain, bandpass, switching_settle_us
    f, dt, tau = 400.0, 0.0625, 0.3
    t = np.arange(-20, 60, dt)
    T = 1000 / f
    edges = (np.arange(0, 10, T)[:, None] + np.array([0, T / 3, T / 2, 5 * T / 6])).ravel()
    edges = np.concatenate([edges, [10.0]])
    th = np.arange(0, 8 * tau, dt)
    kern = np.exp(-th / tau) * np.sin(2 * np.pi * 1.5 * th)
    rng = np.random.default_rng(3)

    def record():
        imp = np.zeros_like(t)
        np.add.at(imp, np.round((edges - t[0]) / dt).astype(int), rng.normal(0, 1, edges.size))
        return bandpass(np.convolve(imp, kern)[:t.size] + rng.normal(0, 0.005, t.size), dt)

    recs = [record() for _ in range(16)]
    quiet = (t > 1) & (t < 9)
    gain = averaging_gain(recs, quiet)
    assert [n for n, _ in gain] == [1, 2, 4, 8, 16]
    assert gain[-1][1] / gain[0][1] == pytest.approx(0.25, abs=0.1)
    s = switching_settle_us(t, recs[0], last_switch_us=10.0, until_us=40.0, frequency_kHz=f)
    assert 1.0 < s < 8.0  # the spike rings ~1 us; the band-pass spreads it a few us more
    # A record whose pickup never dies away before `until` gives nan.
    assert np.isnan(switching_settle_us(t, recs[0], last_switch_us=0.0, until_us=9.0, frequency_kHz=f))
