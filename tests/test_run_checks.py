"""D.5 per-frequency limit, D.12 axial-profile shape, and the run-wide
checks: plane-wave tank state (D.17) and HV readback (D.18).

The axial profiles in ``data/axial_profiles.json`` are real scans: R&R
and passing PVT units (normal), PVT failures and the bad R&R run
(shallow-focus state), and the two day-2 repeats of WLM25QC0016 that
switch state part-way through the scan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification import (
    AcceptanceCriteria, PlaneWaveShapeMismatch, ScanConfig,
)
from openlifu_verification.axial_profile import analyze_axial_profile
from openlifu_verification.characterization import ROW, Characterization
from openlifu_verification.dry_run import DryRunTank
from openlifu_verification.operator_prefs import OperatorPrefs
from openlifu_verification.scan_results import ScanResult

_DATA = json.loads((Path(__file__).parent / "data" / "axial_profiles.json")
                   .read_text(encoding="utf-8"))
_DZ = np.asarray(_DATA["dz_mm"], dtype=float)


def _profiles(group):
    return [pytest.param(np.asarray(v, dtype=float), id=k)
            for k, v in _DATA["profiles"][group].items()]


def _chz(freq_kHz: float, tank=None) -> Characterization:
    prefs = OperatorPrefs(tester_name="t", test_app_version="t",
                          hydrophone_sn="t", txm_sn="t", console_sn="t")
    return Characterization(tank or DryRunTank(rng_seed=0), prefs=prefs,
                            criteria=AcceptanceCriteria(),
                            scan_config=ScanConfig(),
                            frequency_kHz=freq_kHz)


def _grade_axial(profile_kPa, freq_kHz=155.0):
    traces = np.zeros((_DZ.size, 3))
    traces[:, 1] = -np.asarray(profile_kPa) * 1e3
    chz = _chz(freq_kHz)
    chz.report.scans["axial_1d"] = ScanResult(
        scan_type="1d", t=np.arange(3.0), traces=traces,
        coords={"zfoci": _DZ}, units="Pa")
    chz.report.set_row(ROW["axial_peak_offset_mm"], "x", 0.0, unit="mm")
    return chz._grade_axial_peak_offset(), chz.report.rows[ROW["axial_peak_offset_mm"]]


# --- D.5 / D.6 ----------------------------------------------------------
@pytest.mark.parametrize("freq, expected", [(155.0, True), (400.0, False)])
def test_xy_limit_is_2_mm_at_155_and_1_mm_at_400(freq, expected):
    crit = AcceptanceCriteria()
    assert crit.peak_offset.max_axis_mm_for(155) == 2.0
    assert crit.peak_offset.max_axis_mm_for(400) == 1.0
    chz = _chz(freq)
    chz.report.peak_xy_mm = (1.5, -0.2)
    chz.report.set_row(ROW["peak_x_mm"], "x", 1.5, unit="mm")
    chz.report.set_row(ROW["peak_y_mm"], "y", -0.2, unit="mm")
    assert chz._grade_peak_xy() is expected


def test_retired_single_xy_limit_is_ignored_on_load():
    crit = AcceptanceCriteria.from_dict({"peak_offset": {"max_axis_mm": 1.0}})
    assert crit.peak_offset.max_axis_mm_for(155) == 2.0


# --- D.12 axial profile -------------------------------------------------
@pytest.mark.parametrize("profile", _profiles("normal") + _profiles("normal_400"))
def test_normal_profiles_pass(profile):
    passed, row = _grade_axial(profile)
    assert passed is True, row.note
    assert row.status == "PASS"


@pytest.mark.parametrize("profile", _profiles("shallow"))
def test_shallow_state_profiles_fail_on_shape(profile):
    passed, row = _grade_axial(profile)
    assert passed is False
    assert "shallow-focus" in row.note


@pytest.mark.parametrize("profile", _profiles("switching"))
def test_profiles_that_switch_state_mid_scan_fail(profile):
    passed, row = _grade_axial(profile)
    assert passed is False
    assert "FAIL" in row.note


def test_deep_focus_400_khz_unit_passes_with_margin():
    """WLM44QA0053: plateau centre +9 mm, 1 mm inside the old
    -5..+10 mm window. P(0) is 95% of the maximum; the profile can
    move about 4 mm deeper before it fails."""
    for name, p in _DATA["profiles"]["normal_400"].items():
        if "0053" not in name:
            continue
        p = np.asarray(p)
        m = analyze_axial_profile(_DZ, p)
        assert m["center_mm"] == pytest.approx(9.0)
        assert 0.93 <= m["rel_at_zero"] <= 0.97
        assert _grade_axial(p, 400.0)[0] is True
        deeper = np.interp(_DZ - 3.0, _DZ, p)       # 3 mm deeper: still passes
        assert _grade_axial(deeper, 400.0)[0] is True
        far = np.interp(_DZ - 8.0, _DZ, p)          # 8 mm deeper: fails
        passed, row = _grade_axial(far, 400.0)
        assert passed is False and "too far" in row.note


def test_retired_axial_window_is_ignored_on_load():
    crit = AcceptanceCriteria.from_dict(
        {"peak_offset": {"axial_1d_window_mm": [-1.0, 1.0]}})
    assert not hasattr(crit.peak_offset, "axial_1d_window_mm")
    assert crit.axial_profile.min_rel_at_zero == 0.85


def test_mid_scan_switch_is_reported_as_a_step():
    p = np.asarray(_DATA["profiles"]["switching"][
        "WLM25QC0016 20261208_141818 (day 2 run 1)"])
    m = analyze_axial_profile(_DZ, p)
    assert m["step_frac"] > 0.15
    assert 3.0 <= m["step_at_mm"] <= 4.0


def test_flat_top_uses_plateau_centre_not_highest_point():
    """A noisy flat top can put the highest point anywhere on it; the
    plateau centre stays put."""
    rng = np.random.default_rng(1)
    top = np.clip(1.0 - ((_DZ - 3.0) / 18.0) ** 2, 0, None)
    for _ in range(20):
        p = top * (1 + 0.01 * rng.standard_normal(_DZ.size))
        p[np.argmin(np.abs(_DZ - 12))] *= 1.012   # nudge a far point up
        m = analyze_axial_profile(_DZ, p)
        assert abs(m["center_mm"] - 3.0) <= 1.5


def test_single_point_dropout_does_not_move_the_plateau():
    p = np.asarray(_DATA["profiles"]["normal"]["WLM25QC0006"], dtype=float)
    q = p.copy()
    q[np.argmin(np.abs(_DZ - 1))] *= 0.85
    assert analyze_axial_profile(_DZ, q)["center_mm"] == pytest.approx(
        analyze_axial_profile(_DZ, p)["center_mm"])


def test_short_scan_skips_the_shape_probe():
    keep = np.abs(_DZ) <= 10
    p = np.asarray(_DATA["profiles"]["normal"]["WLM25QC0006"])[keep]
    m = analyze_axial_profile(_DZ[keep], p)
    assert m["shallow_ratio"] is None


# --- D.17 plane-wave tank state ----------------------------------------
def _matched_cal(tank, correlations):
    """Replace the tank's plane-wave depth calibration with one
    returning matched results at the given correlations, in call order
    (below 0.85 it raises like the real one). Focused shots pass
    through."""
    orig = tank.calibrate_hydrophone_depth
    seq = iter(correlations)
    calls = []

    def cal(**kw):
        if kw.get("z_focus_mm") is not None:   # D.16 focused shot
            return orig(**kw)
        calls.append(kw)
        res = dict(orig(**{k: v for k, v in kw.items() if k != "method"}))
        r = next(seq)
        res.update(method="matched", match_correlation=r,
                   match_min_correlation=0.85)
        if r < 0.85:
            raise PlaneWaveShapeMismatch("distorted", result=res,
                                         correlation=r,
                                         distance_mm=res["distance_mm"])
        return res
    tank.calibrate_hydrophone_depth = cal
    return calls


def test_tank_state_rechecked_during_run_and_mid_run_change_fails_d17():
    tank = DryRunTank(rng_seed=0)
    calls = _matched_cal(tank, [0.97, 0.95, 0.62])
    chz = _chz(155.0, tank)
    report = chz.run(skip_frequency=True, skip_voltage=True)
    labels = [c["label"] for c in report.tank_state_checks]
    assert labels == ["start of run", "before D14 pressure", "end of run"]
    # Re-checks fire the plane wave at the current depth, change nothing.
    assert all(c["store"] is False and c["method"] == "matched"
               for c in calls[1:])
    row = report.rows[ROW["tank_state"]]
    assert row.status == "FAIL"
    assert row.value == pytest.approx(0.62)
    assert "end of run r = 0.62 (FAIL)" in row.note
    assert report.overall_pass is False


def test_tank_state_passes_when_every_check_matches():
    tank = DryRunTank(rng_seed=0)
    _matched_cal(tank, [0.97, 0.95, 0.96])
    chz = _chz(155.0, tank)
    chz.run(skip_frequency=True, skip_voltage=True)
    assert chz.report.rows[ROW["tank_state"]].status == "PASS"


def test_no_tank_state_checks_without_a_template(monkeypatch):
    import openlifu_verification.plane_wave_match as pwm
    monkeypatch.setattr(pwm, "load_template", lambda f: None)
    tank = DryRunTank(rng_seed=0)
    calls = []
    orig = tank.calibrate_hydrophone_depth
    tank.calibrate_hydrophone_depth = lambda **kw: calls.append(kw) or orig(**kw)
    chz = _chz(400.0, tank)
    assert chz.check_tank_state("before D14 pressure") is None
    assert calls == []
    assert ROW["tank_state"] not in chz.report.rows


# --- D.18 HV readback --------------------------------------------------
class _HV:
    def __init__(self, readings):
        self.readings = list(readings)

    def __call__(self):
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


def test_hv_readback_graded_against_setpoint():
    tank = DryRunTank(rng_seed=0)
    tank.hv_voltage = 40.0
    tank.read_hv_voltage = _HV([40.3])
    chz = _chz(155.0, tank)
    chz._read_hv("before axial scan")
    tank.read_hv_voltage = _HV([36.5])
    chz._read_hv("after axial scan")
    assert chz._grade_hv_readback() is False
    row = chz.report.rows[ROW["hv_readback"]]
    assert row.value == pytest.approx(3.5)
    assert "after axial scan" in row.note


def test_hv_readback_waits_for_a_slewing_rail(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    tank = DryRunTank(rng_seed=0)
    tank.hv_voltage = 40.0
    tank.read_hv_voltage = _HV([31.0, 35.0, 39.9])
    chz = _chz(155.0, tank)
    chz._read_hv("after peak search")
    assert chz.report.hv_readback[-1]["measured_V"] == pytest.approx(39.9)
    assert chz._grade_hv_readback() is True


def test_run_reads_hv_around_captures_and_voltage_sweep_points():
    tank = DryRunTank(rng_seed=0)
    tank.hv_voltage = 40.0
    tank.read_hv_voltage = lambda: tank.hv_voltage
    orig_set = tank.set_voltage

    def set_voltage(v, **kw):
        tank.hv_voltage = float(v)
        return orig_set(v, **kw)
    tank.set_voltage = set_voltage
    orig_scan = tank.scan_voltage

    def scan_voltage(**kw):
        res = orig_scan(**kw)
        res.metadata["hv_readback_V"] = np.asarray(kw["voltages_V"], float) + 0.1
        return res
    tank.scan_voltage = scan_voltage
    chz = _chz(155.0, tank)
    report = chz.run(skip_frequency=True)
    labels = [r["label"] for r in report.hv_readback]
    for want in ("before axial scan", "after axial scan",
                 "before D14 pressure", "after D14 pressure",
                 "voltage sweep 50 V"):
        assert want in labels
    assert report.rows[ROW["hv_readback"]].status == "PASS"


@pytest.mark.parametrize("freq", [155, 400])
def test_voltage_sweep_reaches_50_v(freq):
    assert ScanConfig().plan_for(freq).voltage_sweep.voltages_V == [
        10.0, 20.0, 30.0, 40.0, 50.0]
