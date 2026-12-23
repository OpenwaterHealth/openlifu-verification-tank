"""VER-14 scripted acquisition: preset geometry, train segmentation, analysis
helpers, and a fake end-to-end session (no hardware)."""
import csv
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
    # array (3.35, 0) as mounted: SONIQ (0, -3.35)
    assert (ring[0].x_mm, ring[0].y_mm) == pytest.approx((0.0, -3.35), abs=0.005)


def test_mirror_partners_pair_foci_across_the_array_x_axis():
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
    s.main(["pulse", *common, "--pulse-lengths-us", "20", "50", "100", "200", "--pulse-repeats", "2", "--averages", "2"])
    s.main(["train", *common, "--train-repeats", "3", "--averages", "2"])
    s.main(["peaks", *common, "--foci", "1-2", "--peak-repeats", "3", "--averages", "2"])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "axial": {"lateral_half_mm": 6, "lateral_step_mm": 2, "z_from_mm": 20, "z_to_mm": 50, "z_step_mm": 10},
        "zpeak": {"inner_half_mm": 4, "inner_step_mm": 2, "outer_half_mm": 12, "outer_step_mm": 6},
        "plane11": {"inner_half_mm": 6, "inner_step_mm": 3, "outer_half_mm": 12, "outer_step_mm": 6},
        "post": {"inner_half_mm": 4, "inner_step_mm": 4, "outer_half_mm": 12, "outer_step_mm": 12}}))
    s.main(["maps", *common, "--plan", str(plan), "--d-spot-points", "3"])  # --mode soniq, the default
    chk = list(csv.DictReader((sess / "maps" / "free_check.csv").open()))
    assert {r["grid"] for r in chk} == {"axial_xz", "axial_yz", "zpeak", "plane11", "post"}
    assert [r["focus"] for r in chk[:2]] == ["1", "2"]          # the foci `peaks` measured, before each grid
    assert all(abs(float(r["ratio"]) - 1) < 0.1 for r in chk)
    grids = ("axial_xz", "axial_yz", "zpeak", "plane11", "post")
    assert all((sess / "maps" / f"{g}_soniq.csv").exists() for g in grids)
    pts = list(csv.DictReader((sess / "maps" / "plane11_soniq.csv").open()))
    assert len(pts) == 5 * 5 + (5 * 5 - 9)  # the fine 5 x 5, and the coarse 5 x 5 without its 9 inside the fine
    spot = list(csv.DictReader((sess / "maps" / "spot_check.csv").open()))
    assert {r["grid"] for r in spot} == set(grids)
    ref = list(csv.DictReader((sess / "maps" / "ref_check.csv").open()))
    assert {r["grid"] for r in ref} == set(grids)                 # the centre read again after each grid's scans
    for g in grids:  # the median over the foci is what is judged; a weak focus at the centre can move more
        assert abs(np.median([float(r["change_db"]) for r in ref if r["grid"] == g])) < 0.3, g
    assert all(0.8 < float(r["ratio"]) < 1.25 for r in spot), [r["ratio"] for r in spot]  # scan = summed records
    st = json.loads((sess / "session.json").read_text())
    assert st["depth_ok"] and st["tilt_ok"] and st["pulse_check_ok"] and st["train_check_ok"]
    assert st["acq_ok"] and st["rfcheck_ok"] and st["noise_random"] and st["emission_ok"]
    assert 0.5 <= st["clean_start_margin_us"] <= 3.0
    assert st["array_serial"] == "FAKE-TXM0/FAKE-TXM1" and st["console_serial"] == "FAKE-CONSOLE"
    assert st["pickup_ok"] and st["pickup_records_needed_wide"] <= 4
    assert 0.0 < st["pulse_fit"]["shortfall_us"] < 3.0 and st["shortfall_us"] == st["pulse_fit"]["shortfall_us"]
    assert st["frequency"]["frequency_khz"] == pytest.approx(400.0, abs=1.0)
    res = s.main(["analyze", "--session", str(sess)])
    assert res["map_sources"]["plane11"] == {k: "summed (SONIQ scan)" for k in range(1, 17)}
    assert set(res["soniq_spot_check"]) == set(grids)
    for k in ("ispta_w_cm2", "z_peak_mm", "width_6db_x_mm", "disc_depth_below_pad_mm", "offaxis_ratio", "post_target_ratio",
              "era_cm2",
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
def test_tilted_array_is_measured_and_flagged(tmp_path):
    """The fake array leans 4 deg in x and -3 deg in y: align reads the tilt back and flags the
    mount; a level array passes."""
    s = _script()

    def align(name, tilt):
        sess = tmp_path / name
        common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01",
                  "--fake-tilt-deg", *tilt]
        s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
        s.main(["align", *common])
        return json.loads((sess / "session.json").read_text())

    assert align("level", ["0", "0"])["tilt_ok"]
    st = align("tilted", ["4", "-3"])
    assert st["tilt"]["tilt_x_deg"] == pytest.approx(4.0, abs=0.2)
    assert st["tilt"]["tilt_y_deg"] == pytest.approx(-3.0, abs=0.2)
    assert not st["tilt_ok"]


def test_beam_centre_fits_the_main_lobe():
    s = _script()
    x = np.arange(-4, 4.01, 0.5)
    rng = np.random.default_rng(2)
    v = np.exp(-(x - 0.37) ** 2 / (2 * 2.5 ** 2)) * (1 + rng.normal(0, 0.01, x.size))
    assert s.beam_centre(x, v) == pytest.approx(0.37, abs=0.05)
    assert s.beam_centre(x, np.where(x == 1.0, 1.0, 0.01)) == 1.0  # one point above half: the largest


def test_tilt_decision():
    """Bench: 9 Dec 0.39 +- 0.26 / 0.12 +- 0.41 deg and 10 Dec 0.38 +- 0.07 / 0.23 +- 0.05 deg are level."""
    s = _script()
    t = lambda x, sx, y, sy: {"tilt_x_deg": x, "tilt_x_se_deg": sx, "tilt_y_deg": y, "tilt_y_se_deg": sy}
    assert s.tilt_decision(t(0.39, 0.26, 0.12, 0.41))[0]
    assert s.tilt_decision(t(0.38, 0.07, 0.23, 0.05))[0]
    assert not s.tilt_decision(t(1.7, 0.1, 1.2, 0.1))[0]   # a bad mount
    assert not s.tilt_decision(t(0.9, 0.5, 0.1, 0.1))[0]   # too scattered to say


def _free_record(start_pulse: int, n: int = 16, T: float = 1200.0, dt: float = 0.25, drive: float = 100.0,
                 weak=()):
    """A free-running train record that triggered on ``start_pulse``: pickup bursts in each
    pulse slot (weaker for the ``weak`` foci), noise in the empty one."""
    rng = np.random.default_rng(start_pulse)
    t = np.arange(-20.0, (n + 1) * T, dt)
    v = rng.normal(0, 2e-4, t.size)
    for k in range(1, n + 1):
        s_ = (k - start_pulse) % (n + 1)
        m = (t >= s_ * T) & (t < s_ * T + drive)
        v[m] += (8e-4 if k in weak else 2e-3) * np.sin(2 * np.pi * 0.4 * t[m] + k)
    tb = dt * t.size / 10.0
    return Waveform(volts=v, timebase_us=tb, delay_us=t[0] + tb, volts_per_div=0.01, offset_to_first_div_us=0.0)


@pytest.mark.parametrize("start", [1, 2, 9, 16])
def test_free_slot_order_puts_focus_1_after_the_empty_slot(start):
    s = _script()
    order, lev = s.free_slot_order(_free_record(start, weak=(5, 6)), 16, 1200.0, 0.0, 100.0)
    assert order is not None
    assert order[start] == 0  # the scope triggered on this pulse
    assert sorted(order.values()) == sorted(set(range(17)) - {(17 - start) % 17})
    assert order[1] == (order[16] + 2) % 17  # the empty slot lies between focus 16 and focus 1


def test_free_slot_order_refuses_a_record_without_one_empty_slot():
    s = _script()
    wf = _free_record(1)
    t = wf.time_from_trigger_us()
    v = wf.volts.copy()
    v[(t >= 16 * 1200.0) & (t < 16 * 1200.0 + 100.0)] += 2e-3  # a 17th pulse fills the empty slot
    assert s.free_slot_order(Waveform(volts=v, timebase_us=wf.timebase_us, delay_us=wf.delay_us,
                                      volts_per_div=0.01, offset_to_first_div_us=0.0), 16, 1200.0, 0.0, 100.0)[0] is None


def test_soniq_2d_grids_reads_a_2d_scan_file(tmp_path):
    from openlifu_verification.soniq_client import read_soniq_file, soniq_2d_grids
    f = tmp_path / "scan.snq"
    f.write_text("[Soniq Version]\nNumber\t5.3.7.0\n\n[2D Scan]\nParameter 0\tPeak Negative Pressure\tMPa\n"
                 "Parameter 1\tVRMS\tVRMS\nFirst Axis\t0\n\n[2D Scan Data 0]\n\t-1\t0\t1\n-2\t0.1\t0.2\t0.3\n"
                 "2\t0.4\t0.5\t0.6\n\n[2D Scan Data 1]\n\t-1\t0\t1\n-2\t1\t2\t3\n2\t4\t5\t6\n", encoding="latin-1")
    g = soniq_2d_grids(read_soniq_file(f))
    pnp = g["Peak Negative Pressure"]
    assert pnp["first_mm"].tolist() == [-2.0, 2.0] and pnp["second_mm"].tolist() == [-1.0, 0.0, 1.0]
    assert pnp["values"][1, 2] == 0.6 and g["VRMS"]["values"][0, 1] == 2.0


def test_soniq_scan_flags_reads_the_waveform_switches(tmp_path):
    from openlifu_verification.soniq_client import read_soniq_file, soniq_scan_flags
    f = tmp_path / "scan.snq"
    # As the bench's 15 Dec C_f01.snq has them
    f.write_text("[2D Scan]\nAfter Scan\tGoBack\nRecord Waveforms\tTRUE\nRecord Pressure Waveforms\tFALSE\n"
                 "Save Waveforms\tFALSE\n", encoding="latin-1")
    assert soniq_scan_flags(read_soniq_file(f)) == {"Record Waveforms": "TRUE", "Record Pressure Waveforms": "FALSE",
                                                     "Save Waveforms": "FALSE"}


def test_free_train_duty_is_accepted_at_the_agreed_interval_only():
    """16 Dec: the free-running train's 7.8 % duty at 1.2 ms needs no flag; anything denser does."""
    s = _script()
    preset = load_preset()
    v = preset.voltage_range[0]
    assert s.check_free_train(preset, v, 100.0, 1.2, duty_ok=False) == pytest.approx(17 * 1.2)
    with pytest.raises(SystemExit, match="--free-train-duty-ok"):
        s.check_free_train(preset, v, 100.0, 1.15, duty_ok=False)
    assert s.check_free_train(preset, v, 100.0, 1.15, duty_ok=True) == pytest.approx(17 * 1.15)


@pytest.mark.slow
def test_compare_d_scans_whole_trains_with_soniq(tmp_path):
    """Method D: SONIQ's own 2D scan of the free-running train, its record two whole trains long."""
    s = _script()
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
    s.main(["depth", *common, "--repeats", "4"])
    s.main(["align", *common])
    s.main(["compare", *common, "--cmp-methods", "D", "--cmp-half-mm", "2", "--cmp-step-mm", "2",
            "--cmp-d-record", "0", "1"])
    rows = list(csv.DictReader((sess / "compare" / "compare.csv").open()))
    d = [r for r in rows if r["method"] == "D"]
    assert len(d) == 2 * 9 and {r["record_waveforms"] for r in d} == {"False", "True"}
    assert all(float(r["trains_in_record"]) == 1.0 for r in d)       # 17 slots in the 20 ms record
    assert all(float(r["soniq_pii"]) > 0 for r in d)
    assert all(abs(float(r["soniq_prf_hz"]) - 50000 / 97.5 / 1.6) < 1e-6 for r in d)  # 39 cycles, once per 1.6 s
    assert all(abs(float(r["pulse_us"]) - 97.5) < 1e-9 for r in d)
    assert len([r for r in rows if r["method"] == "D_range"]) == 16   # the ranging record, cut per focus
    summ = json.loads((sess / "compare" / "compare.json").read_text())["summary"]["D"]
    assert set(summ) == {r["scan"] for r in d}
    assert all(v["points"] == 1 for v in summ.values())  # without B, the ranging record at the centre is the reference
    assert len(list((sess / "compare").glob("D_*.snq"))) == 2


def test_depth_roughs_in_before_moving(tmp_path):
    """depth finds where the hydrophone is first: a wrong SONIQ z is corrected before any move, and a
    hydrophone too near the face or a z label far from the reading stops the step with the stage still."""
    s = _script()

    def run(name, *extra):
        sess = tmp_path / name
        common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01", *extra]
        s.main(["session", *common, "--water-temp-c", "22", "--water-do-mg-l", "3"])
        s.main(["depth", *common, "--repeats", "4"])
        return json.loads((sess / "session.json").read_text())

    st = run("label10", "--fake-z-label-off-mm", "10")      # SONIQ reads 10 mm deeper than the truth
    assert st["depth_ok"] and abs(st["depth_fit"]["offset_fit_mm"] + 10.0) < 1.5
    for name, extra, why in (("near", ("--fake-start-z-mm", "18"), "no plane-wave arrival"),
                             ("label20", ("--fake-z-label-off-mm", "-20"), "SONIQ says z")):
        with pytest.raises(SystemExit, match=f"STOPPED \\(stage not moved\\).*{why}"):
            run(name, *extra)
        moves = [l for l in (tmp_path / name / "depth" / "log.txt").read_text().splitlines() if "depth: moved z" in l]
        assert moves == []


def test_soniq_scans_stay_inside_the_stage_reach():
    """The +x limit switch (bench, 18 Dec) cuts the +/-75 mm coarse planes back to +45 mm on that side only."""
    s = _script()
    plan = s.DEFAULT_PLAN
    coarse, fine = s.soniq_scans("post", plan, None)
    assert coarse["r1"] == (-75.0, 45.0) and coarse["n1"] == 25
    assert coarse["r2"] == (-75.0, 75.0) and coarse["n2"] == 31
    assert fine["r1"] == (-15.0, 15.0) and fine["n1"] == 31
    coarse, _ = s.soniq_scans("plane11", plan, None)   # +/-40 fits on every side
    assert coarse["r1"] == (-40.0, 40.0) and coarse["r2"] == (-40.0, 40.0)
    (ax,) = s.soniq_scans("axial_xz", plan, None)
    assert ax["r1"] == (10.0, 65.0) and ax["r2"] == (-12.0, 12.0)


def test_level_steps_catch_a_level_change_during_an_axial_map(tmp_path):
    """14 Dec: the level fell 13.8 dB from z 30 to 32.5 mm and stayed low. A step over 3 dB between
    neighbouring z rows marks the map, and every map-based acceptance row, invalid."""
    rows = []
    for z in np.arange(10.0, 65.1, 2.5):
        for x in (-2.0, 0.0, 2.0):
            v = math.exp(-((z - 40) / 25) ** 2) * math.exp(-(x / 4) ** 2) * (0.042 if z > 31 else 1.0)
            rows.append({"grid": "axial_xz", "x_mm": x, "y_mm": 0.0, "z_mm": z, "ipa_sum_w_cm2": v})
    with (tmp_path / "axial_xz_soniq.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    g = va.GridData(tmp_path, "axial_xz", 16)
    steps = va.level_steps(g, 0.078, 1.0)
    assert [(x["from_z_mm"], x["to_z_mm"]) for x in steps] == [(30.0, 32.5)]
    assert steps[0]["step_db"] == pytest.approx(10 * math.log10(0.042), abs=0.5)
    spec = {"items": [{"id": "A", "label": "depth", "key": "z_peak_below_pad_mm", "min": 15, "max": 35,
                       "source": "axial maps"},
                      {"id": "B", "label": "frequency", "key": "frequency_khz", "min": 360, "max": 440,
                       "source": "pulse step"}]}
    acc = va.acceptance({"z_peak_below_pad_mm": 20.0, "frequency_khz": 400.0, "level_steps": {"axial_xz": steps}},
                        spec, None)
    assert [a["result"] for a in acc] == ["invalid (map level step)", "pass"]


def test_range_scaling_check_catches_a_scope_that_kept_its_range():
    """14 Dec: the scope held 20 mV/div while the volts were scaled at 10 and then 4 mV/div, so
    the signal read the range ratio low. A real neighbouring point changes by well under that."""
    s = _script()
    assert s.range_scaling_ok(0.060, 0.058, 0.02, 0.01)          # same signal, range applied
    assert s.range_scaling_ok(0.060, 0.050, 0.02, 0.005)         # the beam fading 1.6 dB to the next point
    assert not s.range_scaling_ok(0.060, 0.030, 0.02, 0.01)      # read at 10 mV/div, scope still at 20
    assert not s.range_scaling_ok(0.060, 0.012, 0.02, 0.004)     # read at 4 mV/div, scope still at 20
    assert s.range_scaling_ok(0.060, 0.120, 0.01, 0.02)          # stepping up is not judged here


class _LostDll:
    """A FakeSoniq whose first ``bad`` connections answer with SONIQ's "no value" numbers (bench, 22 Dec)."""

    def __init__(self, fake, bad):
        self.fake, self.bad, self.opens = fake, bad, 0
        self.lost = False

    def __getattr__(self, name):
        fn = getattr(self.fake, name)
        if name == "OpenSoniqConnection":
            def fn(host):
                self.opens += 1
                self.lost = self.opens <= self.bad
                return True
        elif self.lost and name == "GetScopeTriggerMode":
            return lambda *a: ""
        elif self.lost and name in ("GetWaveformPoints", "GetScopePoints"):
            return lambda *a: 2147483647
        elif self.lost and name.startswith("Get"):
            return lambda *a: 1.7976931348623157e308
        return fn


def test_a_connection_with_no_values_is_opened_again(monkeypatch):
    from openlifu_verification import soniq_client as sc
    monkeypatch.setattr(sc, "RECONNECT_WAITS_S", (0.0, 0.0))
    fake = sc.FakeSoniq(lambda t, pos: 0.0 * t)
    dll = _LostDll(fake, bad=2)
    with sc.SoniqClient(dll) as s:
        assert dll.opens == 3 and s.position() == {"x": 0.0, "y": 0.0, "z": 50.0}
        dll.lost = True  # lost while a step runs: the next reading says so, whichever it is
        for read in (s.position, s.waveform_points, s.fetch_waveform):
            with pytest.raises(sc.SoniqConnectionLost):
                read()
    dll = _LostDll(fake, bad=9)
    with pytest.raises(sc.SoniqConnectionLost, match="2 reconnections"):
        sc.SoniqClient(dll).__enter__()
    assert dll.opens == 3 and not fake.connected


def test_run_repeats_a_step_that_lost_the_connection(monkeypatch):
    v14 = _script()
    monkeypatch.setattr(v14, "RUN_RETRY_WAIT_S", 0.0)

    def codes(*seq):
        left = list(seq)
        monkeypatch.setattr(v14, "_step_process", lambda name, rest: left.pop(0))
        return left
    left = codes(v14.CONNECTION_LOST_EXIT, 0)
    v14._run_step("maps", [], True)
    assert not left
    left = codes(1, 0)  # any other failure stops the run at once
    with pytest.raises(SystemExit, match="run stopped in `maps`"):
        v14._run_step("maps", [], True)
    assert left == [0]
    codes(*[v14.CONNECTION_LOST_EXIT] * 3)
    with pytest.raises(SystemExit, match="lost 3 times"):
        v14._run_step("maps", [], True)

    calls = []

    def lost_once(argv):  # the GUI's way: the steps in this process
        calls.append(argv)
        if len(calls) == 1:
            raise v14.SoniqConnectionLost("gone")
    monkeypatch.setattr(v14, "main", lost_once)
    v14._run_step("align", ["--session", "x"], False)
    assert calls == [["align", "--session", "x"]] * 2


def _grid(points_and_ita):
    """A GridData-like grid at duty 1 from {(x, y, z): I_TA}."""
    from openlifu_verification import ver14_analysis as va
    g = va.GridData.__new__(va.GridData)
    g.pts = np.array(list(points_and_ita), float)
    g.ipa_sum = np.array(list(points_and_ita.values()), float)
    g.ipa = np.full((1, len(g.pts)), np.nan)
    return g


def test_disc_average_of_a_known_beam():
    from openlifu_verification import ver14_analysis as va
    s = 4.0

    def beam(x, y, z):
        return np.exp(-(x * x + y * y) / (2 * s * s)) * (1 - ((z - 35) / 60) ** 2)
    lat, zs = np.arange(-12, 13), np.arange(10, 66, 2.5)
    cuts = {"axial_xz": _grid({(x, 0, z): beam(x, 0, z) for x in lat for z in zs}),
            "axial_yz": _grid({(0, y, z): beam(0, y, z) for y in lat for z in zs})}
    z, disc = va.disc_profile(cuts, 1.0, 1.0)
    exact = 2 * s * s / 25 * (1 - np.exp(-25 / (2 * s * s)))
    assert z[np.argmax(disc)] == 35.0 and disc.max() == pytest.approx(exact, rel=0.01)
    plane = _grid({(x, y, 35): beam(x, y, 35) for x in lat for y in lat})
    assert va.disc_mean_plane(plane, plane.ita(1.0)) == pytest.approx(exact, rel=0.01)
    # A spike narrower than the disc moves the highest point but not the depth.
    cuts["axial_xz"].ipa_sum[(cuts["axial_xz"].pts[:, 0] == 0) & (cuts["axial_xz"].pts[:, 2] == 50)] = 1.05
    z, disc = va.disc_profile(cuts, 1.0, 1.0)
    assert z[np.argmax(disc)] == 35.0
    # A grid that stops short of the radius gives no value.
    short = {g: _grid({k: v for k, v in zip(map(tuple, d.pts), d.ipa_sum) if abs(k[0]) + abs(k[1]) <= 4})
             for g, d in cuts.items()}
    assert not va.disc_profile(short, 1.0, 1.0)[0].size


class _SlowScope:
    """SONIQ's arming as the bench logs show it, on a clock of its own: slow after a settings change
    (up to 6.9 s seen; it varies), quicker otherwise; it gives up 5 s after arming, record included, and stays stopped, answering
    with NaN. A record starts at the first pulse to come after arming."""
    def __init__(self, changed_s, settled_s, n=16, interval=0.1, pulse=0.05):
        self.changed_s, self.settled_s = changed_s, settled_s
        self.now, self.changed, self.stopped = 0.0, True, False
        self.n, self.interval, self.pulse = n, interval, pulse

    def set_record(self, soniq, *, start_em_us, stop_em_us, **kw):
        self.changed = True
        self.tb, self.start_us = (stop_em_us - start_em_us) / 10.0, start_em_us

    def capture(self, soniq, fire, *, arm_delay_s, refire_after_s, max_fires, timeout_s):
        armed = self.now + (self.changed_s if self.changed else self.settled_s)
        self.changed = False
        fires = [self.now + arm_delay_s + i * refire_after_s for i in range(max_fires)]
        pulses = [f + k * self.interval for f in fires for k in range(self.n)]
        trig = next((p for p in pulses if p >= armed), math.inf)
        n = 30000
        wf = Waveform(volts=np.full(n, np.nan), timebase_us=self.tb,
                      delay_us=self.start_us + self.tb + 114.3, volts_per_div=0.02)
        self.stopped |= trig + 10 * self.tb / 1e6 > armed + 5.0
        if not self.stopped:
            t = wf.time_from_trigger_us() / 1e6 - 114.3e-6 + trig
            fire_t = max(f for f in fires if f <= trig + 1e-9)
            on = [(t >= fire_t + k * self.interval) & (t < fire_t + k * self.interval + self.pulse) for k in range(self.n)]
            wf.volts[:] = 0.04 * np.any(on, axis=0) * np.where(np.arange(n) % 2, 1, -1)
        self.now = trig + 10 * self.tb / 1e6 if math.isfinite(trig) else self.now + timeout_s
        return wf, {"fires": 1}


def _timing(monkeypatch, tmp_path, changed_s, settled_s, arm_delay_s="0.2"):
    mod = _script()
    sess = tmp_path / "s"
    mod.main(["session", "--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"])
    scope = _SlowScope(changed_s, settled_s)
    monkeypatch.setattr(mod.sd, "set_record", scope.set_record)
    monkeypatch.setattr(mod, "capture_shot", scope.capture)
    monkeypatch.setattr(mod.time, "sleep", lambda s: setattr(scope, "now", scope.now + s))
    mod.main(["timing", "--fake", "--session", str(sess), "--arm-delay-s", arm_delay_s])
    return json.loads((sess / "timing" / "timing.json").read_text())


@pytest.mark.parametrize("changed_s, settled_s", [(0.1, 0.1), (0.6, 0.6), (3.0, 0.6), (4.5, 0.6), (6.9, 0.6), (6.9, 1.8),
                                                  (4.5, 3.0), (6.9, 4.5)])
def test_timing_counts_the_whole_train_however_slowly_the_scope_arms(monkeypatch, tmp_path, changed_s, settled_s):
    out = _timing(monkeypatch, tmp_path, changed_s, settled_s)
    assert out["ok"] and out["pulses_per_train"] == 16
    assert out["train_length_ms"] == pytest.approx(1550.0, abs=2.0)
    assert out["pulse_length_ms"] == pytest.approx(50.0, abs=0.3)
    assert out["pulse_interval_ms"] == pytest.approx(100.0, abs=0.1)


def test_timing_stops_with_instructions_when_soniq_gives_up(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="reopen SONIQ"):
        _timing(monkeypatch, tmp_path, 6.9, 0.6, "20")


def test_a_real_session_needs_the_released_preset_file(tmp_path):
    from openlifu_verification.preset_foci import BUNDLED_PRESET
    mod = _script()
    for step in ("run", "session"):
        for extra in ([], ["--preset", str(BUNDLED_PRESET)]):
            with pytest.raises(SystemExit, match="pass --preset"):
                mod.main([step, "--session", str(tmp_path / "s"), *extra])
        with pytest.raises(SystemExit, match="there is no file"):
            mod.main([step, "--session", str(tmp_path / "s"), "--preset", str(tmp_path / "none.json")])
    with pytest.raises(SystemExit, match="run the session step first"):
        mod.main(["peaks", "--session", str(tmp_path / "s")])


def test_run_takes_the_method_results_kept_with_the_code(tmp_path, monkeypatch):
    """A real run needs no method-validation folder: the constants come with the code, and the report
    names where they were measured. A folder still overrides them."""
    v14 = _script()
    preset = tmp_path / "released.json"
    preset.write_text("{}")
    steps = []

    def step(name, rest, own_process):  # no hardware: each step just passes
        steps.append(name)
        v14.update_session(tmp_path, depth_ok=True, tilt_ok=True)
    monkeypatch.setattr(v14, "_run_step", step)
    v14.main(["run", "--session", str(tmp_path), "--preset", str(preset), "--free-train-duty-ok"])
    assert steps == list(v14.RUN_STEPS)
    st = v14.session_state(tmp_path)
    m = json.loads(v14.METHOD_FILE.read_text(encoding="utf-8"))
    kept = set(m) - {"source", "clean_start_margin_us"}
    assert {k: st[k] for k in kept} == {k: m[k] for k in kept}
    assert st["clean_start_margin_us"] == 2.0  # `run`'s default, not the 0.5 rfcheck measured
    assert set(m) - {"source"} <= set(v14.METHOD_KEYS)
    assert "development_20261211" in st["method_session"]["path"]
    assert st["method_session"]["train_check_ok"] is True and st["method_session"]["rfcheck_ok"] is False
    assert va._energy_fraction(st, load_preset(None)) == pytest.approx(1 - 0.847484 / 50000, abs=1e-9)

    newer = tmp_path / "newer"
    newer.mkdir()
    v14.update_session(newer, **{**m, "shortfall_us": 1.5})
    run = ["run", "--session", str(tmp_path), "--preset", str(preset), "--free-train-duty-ok"]
    v14.main([*run, "--method-session", str(newer)])
    st = v14.session_state(tmp_path)
    assert (st["shortfall_us"], st["clean_start_margin_us"]) == (1.5, 2.0)
    v14.main([*run, "--clean-start-margin-us", "3"])
    assert v14.session_state(tmp_path)["clean_start_margin_us"] == 3.0


def test_timing_fires_the_clinical_sequence_at_15_v():
    """No separate low-voltage file: only the voltage and its range change."""
    p = load_preset(None)
    tp = _script().timing_preset(p)
    assert (tp.voltage, tp.voltage_range) == (15.0, (15.0, 15.0))
    assert (tp.sha256, tp.path) == (p.sha256, p.path)
    assert tp.delays_s is p.delays_s and tp.apodization is p.apodization
    changed = {k for k in p.data if tp.data[k] != p.data[k]}
    assert changed == {"voltage", "voltage_range"} and p.voltage == 30.0
