"""Plane-wave matched-filter depth and the tank-state gate."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openlifu_verification.plane_wave_match import (
    PlaneWaveTemplate, load_template, match_plane_wave_depth,
)

_EX = (np.arange(8) - 3.5) * 5.0
POSITIONS = np.c_[np.repeat(_EX, 8), np.tile(_EX, 8), np.zeros(64)]
DATA = Path(__file__).parent / "data" / "plane_wave_155kHz_traces.json"


def _template() -> PlaneWaveTemplate:
    tpl = load_template(155.0)
    assert tpl is not None
    return tpl


def _synthetic(z_mm, *, t_us=None, phase_rad=0.0, taper=0.0,
               damp_after_us=None, amp=8.0):
    """Plane-wave trace from the stored pulse at depth ``z_mm``. The
    shallow-focus tank state is mimicked by lagging the outer elements
    (``phase_rad``, quadratic in radius), weakening them (``taper``) and
    damping the ring-down after ``damp_after_us`` (10 us decay), as
    fitted to the failing 155 kHz traces."""
    tpl = _template()
    t_us = np.arange(0.0, 120.0, 0.1) if t_us is None else t_us
    rho2 = (POSITIONS[:, 0] ** 2 + POSITIONS[:, 1] ** 2)
    rho2 = rho2 / rho2.max()
    r = np.sqrt(POSITIONS[:, 0] ** 2 + POSITIONS[:, 1] ** 2 + z_mm ** 2)
    lag = phase_rad * rho2 / (2 * np.pi * tpl.frequency_kHz * 1e-3)
    tp = tpl.t0_us + tpl.dt_us * np.arange(tpl.pulse.size)
    y = np.zeros_like(t_us)
    for i in range(r.size):
        y += (1 - taper * rho2[i]) * np.interp(
            t_us - r[i] / 1.49 - lag[i], tp, tpl.pulse, left=0, right=0) / r[i]
    if damp_after_us is not None:
        y *= np.exp(-np.clip(t_us - damp_after_us, 0, None) / 10.0)
    return t_us, amp * y / np.abs(y).max()


@pytest.mark.parametrize("freq", [155.0, 400.0])
def test_templates_exist_for_both_frequencies(freq):
    tpl = load_template(freq)
    assert tpl is not None and tpl.frequency_kHz == freq
    assert tpl.duration_usec == 8.0
    assert 0.8 <= tpl.min_correlation <= 0.9
    assert load_template(250.0) is None


@pytest.mark.parametrize("freq, f_lo, f_hi", [(155.0, 140, 170), (400.0, 320, 420)])
def test_template_spectrum_is_at_its_frequency(freq, f_lo, f_hi):
    tpl = load_template(freq)
    f = np.fft.rfftfreq(4096, tpl.dt_us * 1e-6) / 1e3
    assert f_lo <= f[np.abs(np.fft.rfft(tpl.pulse, 4096)).argmax()] <= f_hi


def test_400_khz_template_rejects_a_155_khz_plane_wave():
    t, y = _synthetic(50.0)
    m = match_plane_wave_depth(t, y, POSITIONS, load_template(400.0),
                               z_lo_mm=40, z_hi_mm=60)
    assert m.correlation < 0.5


@pytest.mark.parametrize("z_mm", [41.0, 46.5, 50.0, 53.2, 59.0])
def test_recovers_depth_of_a_clean_plane_wave(z_mm):
    t, y = _synthetic(z_mm)
    m = match_plane_wave_depth(t, y, POSITIONS, _template(), z_lo_mm=40, z_hi_mm=60)
    assert abs(m.distance_mm - z_mm) < 0.03
    assert m.correlation > 0.99


def test_depth_is_robust_to_noise():
    """Peak / noise RMS = 3 per sample on the averaged trace: the onset
    picker misses by a carrier period (~9.6 mm) most of the time here;
    the matched filter stays within half a millimetre."""
    t, y = _synthetic(48.7)
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(30):
        m = match_plane_wave_depth(t, y + rng.normal(0, 8.0 / 3, y.size),
                                   POSITIONS, _template(), z_lo_mm=40, z_hi_mm=60)
        errs.append(abs(m.distance_mm - 48.7))
    assert max(errs) < 0.5


def test_distorted_plane_wave_fails_the_gate():
    t, y = _synthetic(50.0, phase_rad=1.9, taper=0.2, damp_after_us=55.0)
    tpl = _template()
    m = match_plane_wave_depth(t, y, POSITIONS, tpl, z_lo_mm=40, z_hi_mm=60)
    assert m.correlation < tpl.min_correlation


def test_real_traces_healthy_passes_shallow_fails():
    """Digitized production traces: a healthy R&R run matches the
    template and gives the onset picker's depth; a run in the
    shallow-focus state fails the gate."""
    d = json.loads(DATA.read_text())
    t = d["t0_us"] + d["dt_us"] * np.arange(len(d["healthy"]))
    tpl = _template()
    good = match_plane_wave_depth(t, np.array(d["healthy"]), POSITIONS, tpl,
                                  z_lo_mm=40, z_hi_mm=60)
    assert good.correlation > 0.95
    assert abs(good.distance_mm - 50.1) < 0.5       # onset picker: 50.49 mm
    bad = match_plane_wave_depth(t, np.array(d["shallow"]), POSITIONS, tpl,
                                 z_lo_mm=40, z_hi_mm=60)
    assert bad.correlation < tpl.min_correlation


# ----------------------------------------------------------------------
# VerificationTank.calibrate_hydrophone_depth integration
# ----------------------------------------------------------------------
def _tank(trace_mv, t_us, freq_kHz=155.0, noise_mv=0.3):
    from openlifu_verification.verificationtank import VerificationTank
    rng = np.random.default_rng(0)
    traces = trace_mv + rng.normal(0.0, noise_mv, size=(32, t_us.size))
    return SimpleNamespace(
        arr=SimpleNamespace(get_positions=lambda units="mm": POSITIONS),
        frequency=freq_kHz, hydrophone_channel="B",
        hydrophone_position=[0.0, 0.0, 0.0], system_transmit_delay_us=113.5,
        MIN_PLANE_WAVE_PEAK_MV_PER_V_BY_FREQ_KHZ=(
            VerificationTank.MIN_PLANE_WAVE_PEAK_MV_PER_V_BY_FREQ_KHZ),
        apply_pulse=lambda **kw: {"interval_msec": 20.0},
        set_focus=lambda *a: None,
        enable_hv_output=lambda **kw: None,
        capture_pulse_train=lambda **kw: {"time": t_us, "B": traces},
    )


def _cal(tank, **kw):
    from openlifu_verification.verificationtank import VerificationTank
    kw.setdefault("expected_mm", 50.0)
    kw.setdefault("min_snr", 6.0)
    return VerificationTank.calibrate_hydrophone_depth(
        tank, voltage_V=40.0, align=False, **kw)


def test_calibration_uses_matched_filter_at_155_khz():
    t, y = _synthetic(48.3)
    tank = _tank(y, t)
    res = _cal(tank)
    assert res["method"] == "matched"
    assert abs(res["distance_mm"] - 48.3) < 0.05
    assert res["match_correlation"] > 0.95
    assert res["arrival_us"] == pytest.approx(res["distance_mm"] / 1.49)
    assert res["onset_distance_mm"] is not None      # still reported
    assert res["match_template"].shape == res["match_t_us"].shape
    assert tank.hydrophone_position[2] == pytest.approx(res["distance_mm"])


def test_onset_method_still_available():
    t, y = _synthetic(48.3)
    res = _cal(_tank(y, t), method="onset")
    assert res["method"] == "onset"
    assert res["match_correlation"] is None


def test_other_burst_length_falls_back_to_onset():
    t, y = _synthetic(48.3)
    assert _cal(_tank(y, t), duration_usec=6.0)["method"] == "onset"


def test_matched_method_without_template_is_an_error():
    t, y = _synthetic(48.3)
    with pytest.raises(ValueError, match="template"):
        _cal(_tank(y, t, freq_kHz=250.0), method="matched")


def test_distorted_plane_wave_raises_and_keeps_the_result():
    from openlifu_verification import DepthNotFound, PlaneWaveShapeMismatch
    t, y = _synthetic(50.0, phase_rad=1.9, taper=0.2, damp_after_us=55.0)
    tank = _tank(y, t)
    with pytest.raises(PlaneWaveShapeMismatch, match="hydrophone tip") as info:
        _cal(tank)
    assert not isinstance(info.value, DepthNotFound)   # no focused retry
    assert info.value.result["match_correlation"] < 0.85
    assert tank.hydrophone_position[2] == 0.0          # depth not stored


# ----------------------------------------------------------------------
# Characterization: a distorted plane wave stops the run (no focused
# fallback) and the trace lands in the report.
# ----------------------------------------------------------------------
def test_shape_mismatch_halts_without_focused_retry():
    from openlifu_verification import (
        AcceptanceCriteria, PlaneWaveShapeMismatch, RunHalted, ScanConfig,
    )
    from openlifu_verification.characterization import ROW, Characterization
    from openlifu_verification.dry_run import DryRunTank
    from openlifu_verification.operator_prefs import OperatorPrefs

    tank = DryRunTank(rng_seed=0)
    calls = []

    def cal(**kw):
        calls.append(kw)
        raise PlaneWaveShapeMismatch(
            "The plane-wave pulse shape is distorted (match 0.60)",
            result={"distance_mm": 50.4, "match_correlation": 0.6,
                    "match_min_correlation": 0.85},
            correlation=0.6, distance_mm=50.4)
    tank.calibrate_hydrophone_depth = cal
    prefs = OperatorPrefs(tester_name="t", test_app_version="t",
                          hydrophone_sn="t", txm_sn="t", console_sn="t")
    chz = Characterization(tank, prefs=prefs, criteria=AcceptanceCriteria(),
                           scan_config=ScanConfig(), frequency_kHz=155.0)
    with pytest.raises(RunHalted, match="distorted"):
        chz.run(skip_frequency=True, skip_voltage=True)
    assert len(calls) == 1 and calls[0]["z_focus_mm"] is None
    row = chz.report.rows[ROW["plane_wave_depth_mm"]]
    assert row.status == "FAIL" and "r = 0.60" in row.note
    assert chz.report.depth_cal_plane_wave["match_correlation"] == 0.6


def test_depth_cal_traces_saved_to_raw(tmp_path):
    from openlifu_verification.characterization import TestReport
    from openlifu_verification.report_io import write_csv_bundle

    t, y = _synthetic(48.3)
    res = _cal(_tank(y, t))
    report = TestReport(depth_cal_plane_wave=res)
    write_csv_bundle(report, tmp_path)
    with np.load(tmp_path / "raw" / "depth_cal_plane_wave.npz") as z:
        assert z["mean_trace"].shape == z["t_us"].shape
        assert float(z["distance_mm"]) == pytest.approx(res["distance_mm"])
        assert str(z["method"]) == "matched"
        assert z["match_template"].size > 0
