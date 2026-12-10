"""Time origin from focused shots (scripts/learn_plane_wave_pulse.py --focused)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.plane_wave_match import PlaneWaveTemplate, load_template

_SPEC = importlib.util.spec_from_file_location(
    "learn_plane_wave_pulse",
    Path(__file__).resolve().parents[1] / "scripts" / "learn_plane_wave_pulse.py")
learn = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(learn)

C = 1.490          # mm/us
POS = learn._grid_positions()


def _focused_npz(tmp_path, true_tpl, z_mm, z_focus_mm, noise=0.002, seed=0):
    """Focused shot synthesized from ``true_tpl`` (its t0 is the real
    first motion) with the firmware's focus delays."""
    rf = np.sqrt(POS[:, 0] ** 2 + POS[:, 1] ** 2 + z_focus_mm ** 2)
    delays = (rf.max() - rf) / C
    r = np.sqrt(POS[:, 0] ** 2 + POS[:, 1] ** 2 + z_mm ** 2)
    t = np.arange(-10.0, 120.0, 0.1)
    tp = true_tpl.t0_us + true_tpl.dt_us * np.arange(true_tpl.pulse.size)
    y = sum(np.interp(t - d - ri / C, tp, true_tpl.pulse, left=0, right=0) / ri
            for d, ri in zip(delays, r))
    y = y / np.abs(y).max() + np.random.default_rng(seed).normal(0, noise, t.size)
    f = tmp_path / "depth_cal_focused.npz"
    np.savez(f, t_us=t, mean_trace=y, z_focus_mm=z_focus_mm,
             distance_mm=z_mm - 0.5, max_delay_us=delays.max())
    return f


@pytest.mark.parametrize("missing_us", [0.3, 0.6])
def test_focused_shot_recovers_the_missing_pulse_start(tmp_path, missing_us):
    """The plane-wave template lacks the pulse's weak start: its first
    ``missing_us`` are cut and ``t0`` sits where the rest begins. The
    focused shot shows that start, and the gap comes back."""
    full = load_template(400.0)
    k = int(round(missing_us / full.dt_us))
    true_tpl = PlaneWaveTemplate(400.0, 8.0, full.dt_us, 0.0, full.pulse, 1490.0)
    cut = PlaneWaveTemplate(400.0, 8.0, full.dt_us, k * full.dt_us,
                            full.pulse[k:], 1490.0)
    f = _focused_npz(tmp_path, true_tpl, z_mm=49.0, z_focus_mm=49.2)
    gap, r, z = learn._focused_gap_us(cut, f, POS, C)
    assert r > 0.99
    assert abs(z - 49.0) < 0.1
    assert gap == pytest.approx(missing_us, abs=0.15)


def test_focused_and_pin_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        learn.main(["--frequency", "400", "--focused", "--pin-mm", "50",
                    "--out", str(tmp_path / "x.json"), "a.npz", "b.npz", "c.npz"])


def test_400_khz_template_origin_comes_from_focused_shots():
    tpl = load_template(400.0)
    assert "focused shots" in tpl.source
    assert 0.4 <= tpl.t0_us <= 0.7
