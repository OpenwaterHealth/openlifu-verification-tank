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


@pytest.mark.slow
def test_fake_session_end_to_end(tmp_path):
    """Every step on the simulated tank, tiny grids: the plumbing from session to report."""
    s = _script()
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
    s.main(["depth", *common, "--repeats", "4"])
    s.main(["align", *common])
    s.main(["acq", *common, "--acq-singles", "4", "--acq-averages", "4", "--acq-records", "2", "--averages", "4"])
    s.main(["rfcheck", *common, "--rf-depths", "11", "25", "30", "35", "--rf-foci", "1", "--rf-records", "4",
            "--averages", "2"])
    s.main(["pickup", *common, "--pk-depths", "50", "--pk-records", "4"])
    s.main(["pulse", *common, "--pulse-lengths-us", "20", "50", "100", "--pulse-repeats", "2", "--averages", "2"])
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
    assert st["array_serial"] == "FAKE-TXM0/FAKE-TXM1" and st["console_serial"] == "FAKE-CONSOLE"
    assert st["pickup_ok"] and st["pickup_records_needed_wide"] <= 4
    assert 0.0 < st["pulse_fit"]["shortfall_us"] < 3.0 and st["shortfall_us"] == st["pulse_fit"]["shortfall_us"]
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


def _burst_with_pickup(rng, *, droop_pct_per_ms=0.0, spike=0.05):
    """A steady 400 kHz burst at the hydrophone with switching spikes while elements switch."""
    from openlifu_verification.soniq_shot import ShotTiming
    f, dt, D, arr, dmax = 400.0, 0.0625, 100.0, 30.0, 5.0
    tm = ShotTiming(D, arr, arr, dmax, emission_start_us=3.0)
    t = np.arange(-20, 180, dt)
    tau = t - arr
    env = np.clip(tau / 1.5, 0, 1) * np.clip((D + 1.5 - tau) / 1.5, 0, 1)
    env *= 1 - droop_pct_per_ms / 200 * np.clip(tau, 0, D) / 1000
    p = 0.5 * env * np.sin(2 * np.pi * f / 1000 * tau)
    T = 1000 / f
    edges = (np.linspace(3.0, dmax, 8)[:, None, None] + np.arange(int(D * f / 1000))[None, :, None] * T
             + np.array([0, T / 3, T / 2, 5 * T / 6])[None, None, :]).ravel()
    imp = np.zeros_like(t)
    np.add.at(imp, np.round((edges - t[0]) / dt).astype(int), rng.normal(0, 1, edges.size))
    th = np.arange(0, 2.4, dt)
    p += spike * np.convolve(imp, np.exp(-th / 0.3) * np.sin(2 * np.pi * 1.5 * th))[:t.size]
    return t, p + rng.normal(0, 1e-3, t.size), tm


def test_emission_window_reads_the_clean_window_once_averaged():
    """Pickup in the emission window. One record reads I_PA high (the pickup adds power) and the
    peaks high (subtraction cannot fix a peak); the mean of 16 with the pickup's mean square
    subtracted reads the clean window within 1.5 % in I_PA and 2.5 % in PNP and PPP."""
    from openlifu_verification.soniq_shot import emission_vs_clean
    rng = np.random.default_rng(5)
    recs = [_burst_with_pickup(rng, spike=0.2) for _ in range(16)]
    t, tm = recs[0][0], recs[0][2]
    one = emission_vs_clean(t, recs[0][1], tm, frequency_kHz=400.0, start_margin_us=2.0)
    assert one["ipa_em_raw_pct"] > 5.0 and one["pnp_em_pct"] > 5.0
    mean = emission_vs_clean(t, np.mean([r[1] for r in recs], axis=0), tm, frequency_kHz=400.0, start_margin_us=2.0)
    assert mean["noise_kpa_rms"] < 0.4 * one["noise_kpa_rms"]  # about 1/sqrt(16)
    # PNP/PPP: median of the emission window's cycles, fewer since the 10 us ring-up guard
    assert abs(mean["ipa_em_sub_pct"]) < 1.5 and abs(mean["pnp_em_pct"]) < 3.0 and abs(mean["ppp_em_pct"]) < 3.0
    assert mean["clean_cycles"] >= 3 and mean["em_cycles"] >= 10


def test_pulse_length_fit_and_drift():
    """PII on a line gives the body intensity and shortfall; the envelope's slope gives the drift."""
    from openlifu_verification.soniq_shot import bandpass, drift_fit, intensity_envelope, pulse_length_fit
    fit = pulse_length_fit([20, 50, 100, 200, 500], [4.0 * (d - 1.5) for d in (20, 50, 100, 200, 500)],
                           clinical_us=50000.0)
    assert fit["body_ipa_w_cm2"] == pytest.approx(4.0) and fit["shortfall_us"] == pytest.approx(1.5)
    assert fit["clinical_ipa_factor"] == pytest.approx(1 - 1.5 / 50000) and max(map(abs, fit["residual_pct"])) < 1e-9
    rng = np.random.default_rng(7)
    for droop in (0.0, 20.0):
        recs = [_burst_with_pickup(rng, droop_pct_per_ms=droop) for _ in range(8)]
        t, tm = recs[0][0], recs[0][2]
        pf = bandpass(np.mean([r[1] for r in recs], axis=0), t[1] - t[0])
        te, ie = intensity_envelope(t, pf, tm, frequency_kHz=400.0, slice_cycles=5, start_margin_us=2.0)
        assert te.size >= 6
        d = drift_fit(te, ie)
        assert d["drift_pct_per_ms"] == pytest.approx(-droop, abs=max(4.0, 3 * d["drift_se_pct_per_ms"]))


def test_pulse_step_flags_drift_on_the_fake_tank(tmp_path):
    """A simulated drop of 8 % per ms in I_PA through each pulse: `pulse` sees it and fails the check."""
    s = _script()
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
    s.main(["pulse", *common, "--pulse-lengths-us", "50", "100", "500", "--pulse-repeats", "4", "--averages", "1",
            "--fake-droop-pct-per-ms", "8"])
    st = json.loads((sess / "session.json").read_text())
    assert st["pulse_drift"]["drift_pct_per_ms"] == pytest.approx(-8.0, abs=3.0)
    assert not st["pulse_check_ok"]


def test_axis_preset_foci_sit_on_the_array_axis():
    """The tilt check's steered rows: focus 1's elements, focused on (0, 0, z), firing from focus 1's start."""
    from openlifu_verification.preset_foci import axis_preset
    p = load_preset()
    a = axis_preset(p, [30.0, 40.0, 50.0], 1484.0)
    assert a.n_foci == 3 and (a.apodization == p.apodization[0]).all()
    foci = fit_foci(a)
    assert [math.hypot(f.x_mm, f.y_mm) for f in foci] == pytest.approx([0, 0, 0], abs=0.01)
    assert [f.z_mm for f in foci] == pytest.approx([30.0, 40.0, 50.0], rel=0.02)
    assert [f.d_min_us for f in foci] == pytest.approx([fit_foci(p)[0].d_min_us] * 3, abs=1e-3)


def test_line_fit_slope_and_error():
    s = _script()
    z = np.array([33.5, 30.0, 40.0, 50.0])
    m, se, rms = s._line_fit(z, 0.03 * z + 0.2)
    assert m == pytest.approx(0.03) and se == pytest.approx(0.0, abs=1e-9) and rms == pytest.approx(0.0, abs=1e-9)
    m, se, rms = s._line_fit(z, 0.03 * z + np.array([0.02, -0.02, 0.02, -0.02]))
    assert se > 0 and rms > 0


@pytest.mark.slow
def test_tilted_array_is_measured_and_corrected(tmp_path):
    """The fake array leans 4 deg in x and -3 deg in y. align reads the tilt back and sets SONIQ's
    beam coordinates; at 65 mm on the new axis the I_PA matches an untilted array's."""
    s = _script()

    def ipa_at_65(name, tilt):
        sess = tmp_path / name
        common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01",
                  "--fake-tilt-deg", *tilt]
        s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
        s.main(["align", *common])
        s.main(["pickup", *common, "--pk-depths", "65", "--pk-records", "2"])
        rows = s.read_csv(sess / "pickup" / "pickup.csv")
        return json.loads((sess / "session.json").read_text()),             [r["ipa_clean"] for r in rows if r["records_averaged"] == 2][0]

    _, level = ipa_at_65("level", ["0", "0"])
    st, tilted = ipa_at_65("tilted", ["4", "-3"])
    assert st["tilt"]["tilt_x_deg"] == pytest.approx(4.0, abs=0.2)
    assert st["tilt"]["tilt_y_deg"] == pytest.approx(-3.0, abs=0.2)
    assert st["tilt_ok"] and st["beam_coordinates"]["applied"]
    assert tilted == pytest.approx(level, rel=0.03)


def test_fake_soniq_beam_coordinates_follow_the_tilted_axis():
    """Beam coordinates in the fake SONIQ: a move along the new z axis drifts in machine x and y."""
    from openlifu_verification.soniq_client import FakeSoniq, SoniqClient
    fs = FakeSoniq(lambda t, p: np.zeros_like(t))
    c = SoniqClient(fs)
    with c:
        c.move_abs(x=0.0, y=0.0, z=33.5)
        c.set_beam_coordinates(1.0, 2.0)  # 1 deg about X, 2 deg about Y
        c.set_position_label("x", 0.0)
        c.set_position_label("y", 0.0)
        c.set_position_label("z", 33.5)
        c.move_abs(z=53.5)
        assert c.position() == pytest.approx({"x": 0.0, "y": 0.0, "z": 53.5}, abs=1e-9)
        assert fs.pos[0] == pytest.approx(20 * math.sin(math.radians(2)) * math.cos(math.radians(1)), abs=1e-3)
        assert fs.pos[1] == pytest.approx(-20 * math.sin(math.radians(1)), abs=1e-3)
        c.set_beam_coordinates(None)
        assert fs.GetUseMachineCoordinates()


def test_beam_centre_fits_the_main_lobe():
    s = _script()
    x = np.arange(-4, 4.01, 0.5)
    rng = np.random.default_rng(2)
    v = np.exp(-(x - 0.37) ** 2 / (2 * 2.5 ** 2)) * (1 + rng.normal(0, 0.01, x.size))
    assert s.beam_centre(x, v) == pytest.approx(0.37, abs=0.05)
    assert s.beam_centre(x, np.where(x == 1.0, 1.0, 0.01)) == 1.0  # one point above half: the largest


def test_tilt_decision():
    """9 Dec bench: 0.39 +- 0.26 and 0.12 +- 0.41 deg is level within 1 deg; no correction needed."""
    s = _script()
    t = lambda x, sx, y, sy: {"tilt_x_deg": x, "tilt_x_se_deg": sx, "tilt_y_deg": y, "tilt_y_se_deg": sy}
    assert s.tilt_decision(t(0.39, 0.26, 0.12, 0.41))[:2] == (True, False)
    assert s.tilt_decision(t(0.37, 0.23, 0.13, 0.26))[:2] == (True, False)  # 10:03 run: not clearly there
    assert s.tilt_decision(t(1.7, 0.1, 1.2, 0.1))[:2] == (True, True)
    assert s.tilt_decision(t(0.9, 0.5, 0.1, 0.1))[:2] == (False, False)
    assert s.tilt_decision(t(6.0, 0.1, 0.0, 0.1))[:2] == (False, False)


def test_soniq_angle_convention_is_read_from_the_stage():
    from openlifu_verification.soniq_client import FakeSoniq, SoniqClient
    s = _script()
    fs = FakeSoniq(lambda t, p: np.zeros_like(t))
    with SoniqClient(fs) as c:
        c.move_abs(x=0.0, y=0.0, z=33.4)
        conv = s.soniq_angle_convention(c, 33.4)
        assert conv == {"x": ("Y", 1.0), "y": ("X", -1.0)}  # the fake's R = Ry(Y) Rx(X)
        assert fs.GetUseMachineCoordinates()
        assert c.position() == pytest.approx({"x": 0.0, "y": 0.0, "z": 33.4}, abs=1e-9)
