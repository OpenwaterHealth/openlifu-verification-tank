"""SONIQ client prototype: time axis, shot cleaning, arm-then-fire, and the
dry-run steps end to end against the simulated SONIQ (--fake)."""
from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.soniq_client import (
    PARAM_PNP, FakeSoniq, SoniqClient, SoniqError, Waveform, capture_shot)
from openlifu_verification.soniq_shot import ShotTiming, analyze_shot

ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    spec = importlib.util.spec_from_file_location("soniq_dryrun", ROOT / "scripts" / "soniq_dryrun.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _burst_wf(*, pnp=0.5, offset_v=0.003, v_per_mpa=0.05, td=114.3, arrival=22.0, dur=50.0,
              pickup_v=0.004, vdiv=0.02):
    tb, n = 15.0, 15000
    wf = Waveform(volts=np.zeros(n), timebase_us=tb, delay_us=td - 20.0 + tb, volts_per_div=vdiv)
    t = wf.time_from_trigger_us() - td
    env = np.clip((t - arrival) / 4, 0, 1) * np.clip((arrival + dur - t) / 4, 0, 1)
    v = pnp * v_per_mpa * env * np.sin(2 * np.pi * 0.4 * (t - arrival))
    v += ((t >= 0) & (t <= dur)) * pickup_v * np.sin(2 * np.pi * 2.0 * t) + offset_v
    wf.volts = v
    wf.soniq_params = {PARAM_PNP: float(-v.min() / v_per_mpa)}
    return wf, ShotTiming(dur, arrival, arrival, 0.0)


def test_time_axis_follows_manual_formula():
    wf = Waveform(volts=np.zeros(1000), timebase_us=10.0, delay_us=120.0, volts_per_div=0.01)
    t = wf.time_from_trigger_us()
    # Tactual = Twf + total delay - TB + OS, record spans 10 divisions.
    assert t[0] == pytest.approx(110.0)
    assert t[1] - t[0] == pytest.approx(0.1)
    assert t[-1] == pytest.approx(110.0 + 99.9)


def test_clean_window_removes_offset_and_pickup():
    wf, timing = _burst_wf(pnp=0.5, offset_v=0.003)
    # This burst ramps down inside the drive time (4 us ramps), so keep 3 us margins clear of them.
    res, _ = analyze_shot(wf, timing, transmit_delay_us=114.3, frequency_kHz=400, v_per_mpa=0.05,
                          start_margin_us=3.0, end_margin_us=3.0)
    assert res.pnp_mpa == pytest.approx(0.5, rel=0.01)
    assert res.ppp_mpa == pytest.approx(0.5, rel=0.01)
    assert res.baseline_kpa == pytest.approx(60.0, rel=0.02)
    assert res.baseline_source == "pre-emission"
    # The whole-record minimum carries the pickup (+80 kPa where it overlaps the
    # arrival) and the offset (-60 kPa): (0.025 + 0.004 - 0.003) V -> 0.52 MPa.
    assert res.whole_record_pnp_mpa == pytest.approx(0.52, rel=0.01)
    assert res.data_path_ratio == pytest.approx(1.0, abs=1e-9)
    assert any("baseline" in f for f in res.flags)
    # Body intensity from mean-square pressure: a 0.5 MPa sine gives 0.125 MPa^2.
    assert res.isppa_w_cm2 == pytest.approx((0.5e6) ** 2 / (2 * 1.48e6) / 1e4, rel=0.03)
    assert res.prms_mpa == pytest.approx(0.5 / np.sqrt(2), rel=0.02)
    # Linear 4 us ramps keep 1/3 of their energy: shortfall 2 * (4 - 4/3) us.
    assert res.ringup_shortfall_us == pytest.approx(2 * (4 - 4 / 3), abs=0.6)
    assert res.noise_inband_kpa_rms > 10  # the 2 MHz pickup before the arrival


def test_rms_follows_distortion_where_pnp_does_not():
    wf, timing = _burst_wf(pnp=0.5, offset_v=0.0, pickup_v=0.0)
    t = wf.time_from_trigger_us() - 114.3
    # Add a 2nd harmonic: peaks become unequal, the mean square rises.
    wf.volts = wf.volts + 0.15 * 0.025 * np.sin(2 * np.pi * 0.8 * (t - 22.0) + np.pi / 2) * (wf.volts != 0)
    res, _ = analyze_shot(wf, timing, transmit_delay_us=114.3, frequency_kHz=400, v_per_mpa=0.05)
    expected_ms = 0.5 ** 2 / 2 + (0.15 * 0.5) ** 2 / 2
    assert res.prms_mpa ** 2 == pytest.approx(expected_ms, rel=0.03)
    assert res.ppp_mpa != pytest.approx(res.pnp_mpa, rel=0.05)


def test_clipping_and_short_window_are_flagged():
    wf, timing = _burst_wf(pnp=2.5, vdiv=0.02)  # 0.125 V peak against 0.1 V full scale
    wf.volts = np.clip(wf.volts, -0.1, 0.1)
    res, _ = analyze_shot(wf, timing, transmit_delay_us=114.3, frequency_kHz=400, v_per_mpa=0.05)
    assert res.clipped
    near, t2 = _burst_wf(arrival=7.4)  # 11 mm plane: under 3 cycles after the margins
    res2, _ = analyze_shot(near, t2, transmit_delay_us=114.3, frequency_kHz=400, v_per_mpa=0.05)
    assert res2.window_cycles < 3
    assert any("cycles" in f or "no clean window" in f for f in res2.flags)


def _noise(t, pos):
    """A live record: noise, so it is neither flat nor identical to the last one."""
    return np.random.default_rng().normal(0, 1e-3, np.size(t))


def test_capture_refires_when_pulse_beats_the_arm():
    fake = FakeSoniq(_noise, arm_latency_s=0.15)
    with SoniqClient(fake) as s:
        wf, cap = capture_shot(s, fake.fire, arm_delay_s=0.0, refire_after_s=0.2, max_fires=3)
    assert cap["fires"] == 2
    assert wf.volts.size == fake.scope["points"]


def test_capture_gives_up_after_max_fires():
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t), arm_latency_s=0.05)
    with SoniqClient(fake) as s:
        with pytest.raises(SoniqError):
            capture_shot(s, lambda: None, arm_delay_s=0.0, refire_after_s=0.05, max_fires=2,
                         timeout_s=0.5)


def test_set_record_places_window():
    mod = _load_script()
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t))
    with SoniqClient(fake) as s:
        got = mod.set_record(s, start_em_us=-20.0, stop_em_us=130.0, transmit_delay_us=114.3,
                             freq_kHz=400.0)
        wf = Waveform(volts=np.zeros(got["points"]), timebase_us=got["timebase_us"],
                      delay_us=got["delay_us"], volts_per_div=0.02)
    t = wf.time_from_trigger_us() - 114.3
    assert t[0] == pytest.approx(-20.0)
    assert got["timebase_us"] == 20.0  # 15 us/div is not a SONIQ timebase: the next 1-2-5 step up
    assert t[-1] + wf.dt_us == pytest.approx(180.0)


def test_set_record_stops_if_soniq_cuts_the_record_short():
    """Bench, 9 Dec: asked for 29.3 us/div, SONIQ set 20 and the record ended at 189 us."""
    mod = _load_script()
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t))
    fake.SetScopeTimebase = lambda v: fake.scope.update(tb=min(v, 20.0))
    with SoniqClient(fake) as s, pytest.raises(SoniqError, match="covers"):
        mod.set_record(s, start_em_us=-20.0, stop_em_us=273.0, transmit_delay_us=114.3, freq_kHz=400.0)


@pytest.mark.parametrize("step,extra", [
    ("info", []), ("config", []), ("move", []),
    ("depth", ["--repeats", "4"]),
    ("shot", ["--repeats", "2"]),
    ("foci", ["--repeats", "1", "--n-ring", "3"]),
    ("line", ["--repeats", "1", "--half-width-mm", "1", "--step-mm", "1", "--soniq-native"]),
])
def test_fake_steps_run(tmp_path, step, extra, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    mod = _load_script()
    mod.main([step, "--fake", "--out", str(tmp_path), "--arm-delay-s", "0.06", *extra])
    (folder,) = [p for p in tmp_path.iterdir() if p.name.endswith("_fake")]
    assert (folder / "log.txt").is_file()
    if step in ("depth", "shot", "foci", "line"):
        assert (folder / "shots.npz").is_file()
        info = json.loads((folder / "info.json").read_text())
        assert info["v_per_mpa"] == pytest.approx(0.05)
    if step == "depth":
        rows = (folder / "results.csv").read_text().splitlines()
        z = float(dict(zip(rows[0].split(","), rows[1].split(",")))["offset_mm"])
        assert abs(z) < 0.4  # fake noise with 4 repeats; picker scatter ~0.1-0.2 mm, +0.1 mm bias
    if step == "shot":
        mod.main(["analyze", "--folder", str(folder)])
        assert any(p.name.endswith("_reanalysis") for p in folder.iterdir())


def test_fire_only_counts_when_armed():
    fake = FakeSoniq(lambda t, pos: np.ones_like(t) * 0.01)
    done = threading.Event()

    def arm():
        fake.DigitizeWaveform()
        done.set()

    th = threading.Thread(target=arm)
    fake.fire()  # before arming: ignored
    th.start()
    assert not done.wait(0.02)
    import time
    time.sleep(0.1)
    fake.fire()
    assert done.wait(1.0)
    th.join()


def test_empty_record_is_rearmed_and_refired():
    # Real SONIQ returns from DigitizeWaveform with 0 points when it sees no
    # trigger. The first arm misses (nothing fires within 0.1 s), the second catches.
    fake = FakeSoniq(_noise, arm_latency_s=0.01, empty_after_s=0.1)
    calls = []

    def fire():
        calls.append(1)
        if len(calls) > 1:
            fake.fire()

    with SoniqClient(fake) as s:
        wf, cap = capture_shot(s, fire, arm_delay_s=0.03, refire_after_s=0.3, max_fires=3)
    assert len(cap["empty_records"]) == 1
    assert cap["fires"] == 2
    assert wf.volts.size == fake.scope["points"]


def test_empty_records_without_fires_say_soniq_is_not_waiting():
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t), arm_latency_s=0.0, empty_after_s=0.0)
    with SoniqClient(fake) as s:
        with pytest.raises(SoniqError, match="not waiting for a trigger"):
            capture_shot(s, lambda: None, arm_delay_s=0.05, refire_after_s=0.05, max_fires=2)


def test_fetch_refuses_an_empty_record():
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t))
    with SoniqClient(fake) as s:
        with pytest.raises(SoniqError, match="0 points"):
            s.fetch_waveform()


def test_scope_settings_restored_on_disconnect():
    from openlifu_verification.soniq_client import ScopeConfig
    fake = FakeSoniq(lambda t, pos: np.zeros_like(t))
    fake.scope.update(tmode="Auto", tb=50.0, points=1000)
    with SoniqClient(fake) as s:
        s.configure(ScopeConfig(timebase_us=10.0, points=10000), freq_MHz=0.4, prf_Hz=50.0)
        assert fake.scope["tb"] == 10.0  # configured; trigger mode is Normal only while capturing
    assert fake.scope["tmode"] == "Auto"
    assert fake.scope["tb"] == 50.0 and fake.scope["points"] == 1000


def test_depth_skip_window_keeps_shallow_arrivals():
    mod = _load_script()
    assert mod._depth_skip_us(8.0, 13.4) == pytest.approx(9.4)   # 20 mm: arrival kept
    assert mod._depth_skip_us(8.0, 33.6) == pytest.approx(14.0)  # 50 mm: full pickup margin
    assert mod._depth_skip_us(8.0, 8.0) == pytest.approx(9.0)    # never inside the pulse


def test_fake_depth_fit_over_several_depths(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    mod = _load_script()
    mod.main(["depth", "--fake", "--out", str(tmp_path), "--arm-delay-s", "0.06", "--repeats", "8",
              "--depths", "20", "30", "40", "50"])
    (folder,) = [p for p in tmp_path.iterdir() if p.name.endswith("_fake")]
    rows = (folder / "results.csv").read_text().splitlines()
    assert len(rows) == 5  # header + all four depths, 20 mm included
    fit = json.loads((folder / "depth_fit.json").read_text())
    # 20 mm runs with a shortened pulse; all four must land on one line.
    # The band-passed onset pick lands about 0.1 mm late (0.2-0.3 mm with the
    # one-cycle pulse at 20 mm); a constant part is removed by --apply.
    assert fit["sos_fit_m_s"] == pytest.approx(mod.SOS_DEFAULT, rel=0.01)
    assert abs(fit["offset_fit_mm"]) < 0.5
    assert fit["residual_rms_um"] < 100


def test_effective_bits_reads_the_step_size():
    from openlifu_verification.soniq_shot import effective_bits
    fs = 0.1
    for bits in (8, 14):
        lsb = 2 * fs / 2 ** bits
        v = np.round(np.random.default_rng(1).normal(0, 20 * lsb, 5000) / lsb) * lsb
        assert effective_bits(v, fs) == pytest.approx(bits, abs=0.05)


def test_depth_pick_survives_8_bit_records(tmp_path, monkeypatch):
    """Bench case: 8-bit scope, a ~5 mV arrival. On 20 mV/div (0.8 mV steps)
    single-step blips were picked as the onset (28.4 us for a ~33.5 us arrival).
    The depth step now runs at 5 mV/div (0.2 mV steps at 8 bits) and ignores
    anything within 2 steps of zero, so the pick lands on the onset."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    mod = _load_script()
    orig = mod.FakeWorld.__init__

    def init(self, args, v_per_mpa=0.05):
        orig(self, args, v_per_mpa)
        self.soniq.bits = 8

    monkeypatch.setattr(mod.FakeWorld, "__init__", init)
    mod.main(["depth", "--fake", "--out", str(tmp_path), "--arm-delay-s", "0.06", "--repeats", "8",
              "--voltage", "5", "--depths", "30", "50"])
    (folder,) = [p for p in tmp_path.iterdir() if p.name.endswith("_fake")]
    lines = (folder / "results.csv").read_text().splitlines()
    rows = [dict(zip(lines[0].split(","), r.split(","))) for r in lines[1:]]
    assert len(rows) == 2
    for r in rows:
        assert abs(float(r["offset_mm"])) < 0.4
    assert "8 bits" in (folder / "log.txt").read_text()


def test_stale_record_is_refused_as_a_repeat():
    """SONIQ ignoring ClearWaveform hands the previous record back: refused,
    re-armed, then stopped with the reason."""
    fake = FakeSoniq(lambda t, pos: np.random.default_rng().normal(0, 1e-3, t.size))
    with SoniqClient(fake) as s:
        capture_shot(s, fake.fire, arm_delay_s=0.06)
        fake.stale = True
        with pytest.raises(SoniqError, match="previous record"):
            capture_shot(s, fake.fire, arm_delay_s=0.02, max_rearms=2)


def test_record_held_before_connecting_counts_as_previous():
    """A record left in SONIQ by an earlier run (bench, 8 Dec: the 50 mm record
    came back in the next 30 mm run) is caught on the first shot."""
    fake = FakeSoniq(lambda t, pos: np.random.default_rng().normal(0, 1e-3, t.size))
    with SoniqClient(fake) as s:
        capture_shot(s, fake.fire, arm_delay_s=0.06)
    fake.stale = True
    with SoniqClient(fake) as s:
        with pytest.raises(SoniqError, match="previous record"):
            capture_shot(s, fake.fire, arm_delay_s=0.02, max_rearms=1)


def test_flat_records_stop_with_the_timed_out_hint():
    """Bench, 8 Dec: after "oscilloscope timed out" SONIQ returned flat records
    at once and the depth step read them as data."""
    fake = FakeSoniq(lambda t, pos: np.random.default_rng().normal(0, 1e-3, t.size))
    fake.flat = True
    with SoniqClient(fake) as s:
        with pytest.raises(SoniqError, match="oscilloscope timed out"):
            capture_shot(s, fake.fire, arm_delay_s=0.02)


def test_pickup_shift_is_reported_not_retaken(tmp_path, monkeypatch):
    """A transmit-delay error shifts the pickup in every record: one CHECK
    line with the median, no retakes."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    mod = _load_script()
    args = mod.build_parser().parse_args(["depth", "--fake", "--arm-delay-s", "0.06"])
    world = mod.FakeWorld(args)
    tx = mod.FakeTransmitter(args, world)
    with SoniqClient(world.soniq) as s:
        tx.configure(voltage=10, duration_us=8, focus=(0, 0, 1e6))
        mod.set_record(s, start_em_us=-20, stop_em_us=80, transmit_delay_us=args.transmit_delay_us,
                       freq_kHz=400)
        wf, cap = mod.capture_fresh(s, tx, args, 8.0)
        assert abs(cap["pickup_onset_us"]) < mod.PICKUP_TOL_US
        import copy
        wrong = copy.copy(args)  # the script's transmit delay, 1.35 us off the hardware's
        wrong.transmit_delay_us += 1.35
        onsets = [mod.capture_fresh(s, tx, wrong, 8.0)[1]["pickup_onset_us"] for _ in range(3)]
    assert mod._check_pickup(onsets, "test") == pytest.approx(-1.35, abs=0.3)


def test_capture_clears_the_previous_record():
    fake = FakeSoniq(_noise, empty_after_s=0.1)
    with SoniqClient(fake) as s:
        capture_shot(s, fake.fire, arm_delay_s=0.06)
        # Nothing fires now: the old record must not come back as this shot.
        with pytest.raises(SoniqError, match="unusable record"):
            capture_shot(s, lambda: None, arm_delay_s=0.02, refire_after_s=0.05, max_fires=2,
                         timeout_s=2.0)


def _run_depth_with_tail(mod, tmp_path, monkeypatch, tail_v):
    orig = mod.FakeWorld.__init__

    def init(self, args, v_per_mpa=0.05):
        orig(self, args, v_per_mpa)
        self.tail_v = tail_v

    monkeypatch.setattr(mod.FakeWorld, "__init__", init)
    mod.main(["depth", "--fake", "--out", str(tmp_path), "--arm-delay-s", "0.06", "--repeats", "4",
              "--depths", "50"])
    (folder,) = [p for p in tmp_path.iterdir() if p.name.endswith("_fake")]
    lines = (folder / "results.csv").read_text().splitlines()
    return [dict(zip(lines[0].split(","), r.split(","))) for r in lines[1:]]


def test_depth_pick_levels_the_offset_left_by_the_pickup(tmp_path, monkeypatch):
    """Bench, 8 Dec (14 bits, better trigger): at 50 mm the pick landed at
    14.01 us, right at the skip, on the decaying offset the plane-wave firing
    step leaves behind the pickup; verificationtank found 33.7 us. Levelled
    on the quiet stretch after the skip, as the tank does, the pick is right."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    mod = _load_script()
    rows = _run_depth_with_tail(mod, tmp_path, monkeypatch, tail_v=0.004)
    assert len(rows) == 1
    # The unlevelled pick was 29 mm off; with 4 repeats the noise alone moves it about 0.4 mm.
    assert abs(float(rows[0]["offset_mm"])) < 1.0


def test_trigger_channel_set_not_inverted_1x_and_kept_after_restore():
    """Bench, 8 Dec: SONIQ had channel B (the trigger) inverted and on a 10x
    probe. configure sets it right and the restore on disconnect keeps it."""
    from openlifu_verification.soniq_client import ScopeConfig
    fake = FakeSoniq(_noise)
    fake.scope.update(tsrc="Channel2")
    fake.chan[2] = {"inverted": True, "probe": 10.0}  # as SONIQ had it, so the restore loads it back
    with SoniqClient(fake) as s:
        rb = s.configure(ScopeConfig(channel=1), freq_MHz=0.4, prf_Hz=50)
        assert rb["trigger_channel_inverted"] is False
        assert rb["trigger_channel_probe"] == 1.0
        assert rb["probe"] == 1.0
        assert not any("trigger_channel" in m or "probe" in m for m in rb["mismatches"])
    assert fake.chan[2] == {"inverted": False, "probe": 1.0}


def test_scope_waits_in_auto_between_batches():
    """Bench, 8 Dec: in Normal through a move and a new pulse (about 9 s) SONIQ's
    own acquisition timed out between depths. Normal only while capturing."""
    from openlifu_verification.soniq_client import ScopeConfig
    fake = FakeSoniq(_noise)
    modes = []
    orig = fake.DigitizeWaveform

    def digitize():
        modes.append(fake.scope["tmode"])
        return orig()

    fake.DigitizeWaveform = digitize
    with SoniqClient(fake) as s:
        s.configure(ScopeConfig(channel=1), freq_MHz=0.4, prf_Hz=50)
        assert fake.scope["tmode"] == "Auto"
        capture_shot(s, fake.fire, arm_delay_s=0.06)
        s.idle()
        assert fake.scope["tmode"] == "Auto"
    assert modes == ["Normal"]


def test_channel_settings_written_only_when_they_differ():
    """Writing probe/inversion seems to re-open the PicoScope at 8 bits."""
    from openlifu_verification.soniq_client import ScopeConfig
    fake = FakeSoniq(_noise)
    fake.scope.update(tsrc="Channel2")
    fake.chan = {1: {"probe": 1.0}, 2: {"inverted": False, "probe": 1.0}}
    writes = []
    for name in ("SetScopeProbe", "SetScopeInverted"):
        orig = getattr(fake, name)
        setattr(fake, name, lambda ch, v, _o=orig, _n=name: (writes.append((_n, ch)), _o(ch, v)))
    with SoniqClient(fake) as s:
        s.configure(ScopeConfig(channel=1), freq_MHz=0.4, prf_Hz=50)
    assert writes == []


def test_low_scope_resolution_stops_the_step_when_asked():
    sd = _load_script()
    wf = _burst_wf(vdiv=0.005)[0]
    step = 2 * wf.full_scale_v() / 2 ** 9           # a 9-bit record, as on the bench on 16 Dec
    wf.volts = np.round(wf.volts / step) * step
    assert sd._check_resolution(wf) == pytest.approx(9.0, abs=0.1)   # default: warn and carry on
    sd.STOP_BELOW_BITS = 12
    with pytest.raises(SystemExit, match="14 bits"):
        sd._check_resolution(wf)
    wf = _burst_wf(vdiv=0.005)[0]
    fine = 2 * wf.full_scale_v() / 2 ** 14
    wf.volts = np.round(wf.volts / fine) * fine
    assert sd._check_resolution(wf) > 12               # a 14-bit record passes


def test_set_record_keeps_read_back_records_small():
    """Records SONIQ hands back through the DLL stay at or under MAX_FETCH_POINTS (about 200,000
    crashed SONIQ): a long record takes fewer points if still fine enough, else it is refused."""
    from openlifu_verification.soniq_client import MAX_FETCH_POINTS, SoniqError
    sd = _load_script()

    class Scope:
        def __init__(self):
            self.v = {}

        def call(self, name, *a):
            if name == "GetScopeMaxPoints":
                return 1_000_000
            if name.startswith("Set"):
                self.v[name[3:]] = a[0]
                return None
            return self.v[name[3:]]

    s = Scope()  # 20 ms at 10 a cycle (80,000): untouched
    sd.set_record(s, start_em_us=-20, stop_em_us=19000, transmit_delay_us=114.3, freq_kHz=400, samples_per_cycle=10)
    assert s.v["ScopePoints"] == 80000
    s = Scope()  # 20 ms at 40 a cycle (320,000): capped to 100,000, still 12.5 a cycle
    sd.set_record(s, start_em_us=-20, stop_em_us=19000, transmit_delay_us=114.3, freq_kHz=400, samples_per_cycle=40)
    assert s.v["ScopePoints"] == MAX_FETCH_POINTS
    with pytest.raises(SoniqError, match="Use a shorter record"):  # 50 ms at 10 a cycle: 5 a cycle once capped
        sd.set_record(Scope(), start_em_us=-20, stop_em_us=24000, transmit_delay_us=114.3, freq_kHz=400,
                      samples_per_cycle=10)
