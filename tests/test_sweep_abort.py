"""Abort / missed-trigger behaviour of the rapid-block sweep path.

Reproduces the field hang (operator pressed Abort during the 1-D
lateral peak-offset scan and the app never stopped): the real
:meth:`VerificationTank.run_averaged_sweep` -> ``run_rapid_sweep`` ->
``finish_rapid_capture`` chain is driven against a fake scope that can
miss a trigger, so ``wait_ready`` never reports the block complete.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from openlifu_verification import verificationtank as vt
from openlifu_verification.verificationtank import ScanAborted, VerificationTank


class _FakeScope:
    """Rapid-block scope stand-in. ``miss`` is a set of global trigger
    indices (0-based) the scope does not see."""

    enabled_channels = ["A", "B"]

    def __init__(self, miss=()):
        self.miss = set(miss)
        self.n_triggers = 0
        self.armed = 0
        self.seen = 0
        self.calls: list[str] = []

    # --- arm / trigger ---
    def get_max_segments(self):
        return 10_000

    def set_trigger_delay(self, _samples):
        pass

    def run_block(self, **_kw):
        self.seen = 0
        self.calls.append("run_block")

    def on_trigger(self):
        if self.n_triggers not in self.miss:
            self.seen += 1
        self.n_triggers += 1

    # --- wait / fetch (mirrors Picoscope.wait_ready's contract) ---
    def wait_ready(self, timeout_s=None, poll_interval_s=0.005, stop_event=None):
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while self.seen < self.armed:
            if stop_event is not None and stop_event.is_set():
                return False
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(poll_interval_s)
        return True

    def stop(self):
        self.calls.append("stop")

    def get_no_of_captures(self):
        return self.seen

    def reset_rapid_block(self):
        self.calls.append("reset_rapid_block")

    def get_data_rapid(self, samples_per_segment, timebase):
        n = self.armed
        t_ns = np.arange(samples_per_segment) * 100.0
        return {"time": t_ns,
                "A": np.zeros((n, samples_per_segment)),
                "B": np.zeros((n, samples_per_segment)),
                "overflow": np.zeros(n, dtype=np.int16)}


class _FakeTx:
    def __init__(self, scope):
        self.scope = scope
        self.n_start_trigger = 0

    def start_trigger(self):
        self.n_start_trigger += 1
        self.scope.on_trigger()


class _StubTank:
    """Real sweep methods bound onto a hardware-free stub."""

    run_averaged_sweep = VerificationTank.run_averaged_sweep
    run_rapid_sweep = VerificationTank.run_rapid_sweep
    finish_rapid_capture = VerificationTank.finish_rapid_capture
    arm_rapid_capture = VerificationTank.arm_rapid_capture
    trigger_once = VerificationTank.trigger_once
    _make_progress = VerificationTank._make_progress

    def __init__(self, miss=()):
        self.scope = _FakeScope(miss)
        self.lifu = type("L", (), {})()
        self.lifu.txdevice = _FakeTx(self.scope)
        self.hydrophone_channel = "A"
        self.system_transmit_delay_us = 0.0
        self.abort_event = threading.Event()

    def configure_rapid_capture(self, n_captures, **_kw):
        self.scope.armed = n_captures
        return {"n_captures": n_captures, "samples_per_segment": 64,
                "timebase": 1, "delay_samples": 0,
                "pre_trigger_samples": 0, "post_trigger_samples": 64,
                "sampling_interval_ns": 100.0,
                "time_start_s": 0.0, "time_stop_s": 6.4e-6}


# The field run: 37 points x 3 averages, chunk_size=37 from scan_1d ->
# run_averaged_sweep rounds to 36 segments, so chunk 0 ends after
# trigger 36, exactly where the operator's tqdm bar froze (36/111).
_POINTS = [(float(x), 0.0, 50.0) for x in np.linspace(-9, 9, 37)]
_SWEEP_KW = dict(points=_POINTS, apply_point=lambda p: None,
                 time_start_s=0.0, time_stop_s=6.4e-6,
                 sampling_interval_ns=100, n_averages=3,
                 chunk_size=len(_POINTS), progress=None)


def _run_in_thread(tank, **kw):
    box: dict = {}

    def target():
        try:
            box["result"] = tank.run_averaged_sweep(**{**_SWEEP_KW, **kw})
        except BaseException as e:  # noqa: BLE001 - surfaced to the test
            box["error"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    return th, box


def test_missed_trigger_times_out_instead_of_hanging(monkeypatch):
    """A missed trigger used to leave ``wait_ready(timeout_s=None)``
    polling forever. Now the default wait is finite: the chunk is
    marked not-captured and the sweep carries on."""
    monkeypatch.setattr(vt, "RAPID_READY_TIMEOUT_S", 0.3)
    tank = _StubTank(miss={20})
    tank.abort_event = None
    th, box = _run_in_thread(tank)
    th.join(timeout=5.0)
    assert not th.is_alive(), "sweep hung on a missed trigger"
    outputs, timings, _avg = box["result"]
    # Chunk 0 (points 0..11) lost; the rest captured.
    assert all(o is None for o in outputs[:12])
    assert all(o is not None for o in outputs[12:])
    assert tank.lifu.txdevice.n_start_trigger == 111


def test_abort_while_waiting_on_missed_trigger_stops_promptly():
    """The field hang: Abort pressed while ``finish_rapid_capture``
    waits on a block that will never complete."""
    tank = _StubTank(miss={20})
    th, box = _run_in_thread(tank, timeout_s=3600.0)
    # Let chunk 0 fire all 36 triggers and park in wait_ready.
    t0 = time.monotonic()
    while tank.lifu.txdevice.n_start_trigger < 36:
        assert time.monotonic() - t0 < 5.0
        time.sleep(0.01)
    time.sleep(0.2)
    assert th.is_alive()
    t_abort = time.monotonic()
    tank.abort_event.set()
    th.join(timeout=2.0)
    assert not th.is_alive(), "Abort did not interrupt the sweep"
    assert time.monotonic() - t_abort < 1.0
    assert isinstance(box.get("error"), ScanAborted)
    # No pulses fired after the abort; scope disarmed and left in
    # single-segment mode.
    assert tank.lifu.txdevice.n_start_trigger == 36
    assert "stop" in tank.scope.calls
    assert tank.scope.calls[-1] == "reset_rapid_block"


def test_abort_between_triggers_fires_no_more_pulses():
    """Abort mid-chunk stops before the next apply/trigger and disarms
    the scope (finish_rapid_capture is never reached)."""
    tank = _StubTank()
    fired = []

    def apply_point(p):
        fired.append(p)
        if len(fired) == 5:
            tank.abort_event.set()

    with pytest.raises(ScanAborted):
        tank.run_averaged_sweep(**{**_SWEEP_KW, "apply_point": apply_point})
    # apply_point runs once per point (repeat 0); the abort set in the
    # 5th point's apply stops before that point's trigger.
    assert tank.lifu.txdevice.n_start_trigger == 4 * 3
    assert "stop" in tank.scope.calls
    assert tank.scope.calls[-1] == "reset_rapid_block"


def test_abort_already_set_fires_nothing():
    tank = _StubTank()
    tank.abort_event.set()
    with pytest.raises(ScanAborted):
        tank.run_averaged_sweep(**_SWEEP_KW)
    assert tank.lifu.txdevice.n_start_trigger == 0


def test_no_abort_event_is_unchanged():
    """No abort event (scripts, notebooks): a clean sweep still runs."""
    tank = _StubTank()
    tank.abort_event = None
    outputs, _t, _a = tank.run_averaged_sweep(**_SWEEP_KW)
    assert len(outputs) == 37 and all(o is not None for o in outputs)
    assert tank.lifu.txdevice.n_start_trigger == 111


# ----------------------------------------------------------------------
# Characterization.run: abort raised inside a phase
# ----------------------------------------------------------------------
def _chz(tank):
    from openlifu_verification import AcceptanceCriteria, ScanConfig
    from openlifu_verification.characterization import Characterization
    from openlifu_verification.operator_prefs import OperatorPrefs
    prefs = OperatorPrefs(tester_name="t", test_app_version="t",
                          hydrophone_sn="t", txm_sn="t", console_sn="t")
    return Characterization(tank, prefs=prefs, criteria=AcceptanceCriteria(),
                            scan_config=ScanConfig(), frequency_kHz=400.0)


def test_abort_mid_phase_becomes_run_aborted_not_setup_failure():
    """The peak search is wrapped in ``except Exception`` (a failure
    there asks the operator whether to continue). An abort raised from
    inside it must still stop the run, not be graded as a failure."""
    from openlifu_verification.characterization import (
        OperatorStoppedRun, RunAborted)
    from openlifu_verification.dry_run import DryRunTank

    tank = DryRunTank(rng_seed=0)
    event = threading.Event()
    seen = {}

    def find_peak(**_kw):
        seen["event"] = tank.abort_event
        event.set()                    # operator presses Abort mid-sweep
        vt._check_scan_abort(tank)     # what the real sweep loop does

    def never(*_a, **_k):
        raise AssertionError("ran after abort")

    tank.find_peak = find_peak
    chz = _chz(tank)
    chz.run_beam_scans = never
    with pytest.raises(RunAborted) as info:
        chz.run(skip_frequency=True, skip_voltage=True, abort_event=event,
                on_setup_failure=never)
    assert not isinstance(info.value, OperatorStoppedRun)
    assert isinstance(info.value.__cause__, ScanAborted)
    assert seen["event"] is event      # the tank saw the run's event
    assert tank.abort_event is None    # and it is cleared afterwards
