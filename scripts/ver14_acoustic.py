"""VER-14 acoustic output characterization on the Onda AIMS tank, scripted through SONIQ.

Every acquisition fires the released clinical preset's own delays and
apodization (``--preset``: the preset settings JSON from the installed
release package; its SHA-256 is recorded). The scope, positioner and
hydrophone calibration stay in SONIQ; the script arms SONIQ's scope, fires,
reads the record back and cleans it with the verification-tank method
(docs/ver14_protocol.md).

Two ways to fire the preset:

  focus  one preset row (one focus) per record, single pulse
  train  the whole 16-focus sequence per record, as the released preset
         runs it (profiles cycle at pulse boundaries), with short pulses
         1.25 ms apart; each focus is cut out of the record and cleaned
         on its own. About 16x faster for the maps. The `train` step must
         show it agrees with `focus` before the maps use it.

Repeats: SONIQ's API has no segmented (rapid-block) capture; its one
built-in repeat mode is its own waveform averaging, which collects N scope
triggers inside one DigitizeWaveform call. So, as the mini tank does with
rapid block, one fire sends N pulses (focus mode) or N whole trains (train
mode) and SONIQ averages the N records it triggers on. The `acq` step
checks that against single records before anything else uses it.

Transmit pickup (no absorber): the pickup is switching noise, a spike at
every level change of every transmitter, not repeated pulse to pulse.
Intensity and PNP come from the clean window after the last element stops
switching and before the sound starts to fall. That window is about the
one-way time of flight less the element delays, about 3 cycles at 11 mm
before margins; the start margin is the time the pickup takes to die away,
which `rfcheck` measures. `rfcheck` also checks that one cycle of clean
window reads the same as many, and how far averaging lowers the noise
while elements switch. Where a point still holds under one clean cycle, the
emission-window reading (noise power subtracted) stands in if `rfcheck`
found it agrees with the clean window.

Two uses (docs/ver14_protocol.md):

  run      THE VER-14 TEST on one unit: session, depth, align, peaks, maps,
           analyze in order into one session folder, then the report. Takes the
           method results (start margin, pickup spread, train check, pulse
           shortfall) from openlifu_verification/ver14_method.json, or from a
           newer method-validation session (--method-session).
           Stops with a message if a set-up check fails; run it again to resume.
           Each step is its own program, and is repeated if SONIQ's connection is lost.

  The single steps below, one at a time. acq, rfcheck, pickup, pulse and
  train validate the measurement method on a tank set-up and hydrophone; they
  are run once into a method-validation session, not on each unit.

  session  record configuration; check scope resolution and drive
  depth    plane-wave depth calibration at 30/40/50 mm; relabels SONIQ z
  align    find the focus-1 peak, relabel SONIQ x/y = 0 there; measure the array tilt and flag
           a bad mount (no correction: every step works in SONIQ's machine axes)
  acq      SONIQ averaging vs single records, timing, trigger jitter (gate for --averages > 1)
  rfcheck  pickup settle time, short clean windows (gate for shallow points)
  pickup   deep on axis: does averaging / band-pass bring the emission window to the clean window?
  pulse    pulse lengths 20-500 us at focus 1: PII line, shortfall, drift, clinical-pulse extrapolation;
           working frequency
  train    train vs focus firing at four points (gate for `maps --mode train`)
  peaks    per-focus peak search and a 32-shot point at each peak
  maps     axial planes, z_peak plane, 11 mm plane, post-target plane
  analyze  every VER-14 quantity from the saved data, acceptance table, report

``--fake`` runs any step on a simulated tank (no hardware).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import importlib.util
import json
import logging
import math
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("soniq_dryrun", Path(__file__).with_name("soniq_dryrun.py"))
sd = importlib.util.module_from_spec(_spec)
sys.modules["soniq_dryrun"] = sd
_spec.loader.exec_module(sd)

from openlifu_verification.preset_foci import (  # noqa: E402
    BUNDLED_PRESET, arrival_timing_us, axis_preset, element_positions_mm, fit_foci,
    load_preset)
from openlifu_verification.pulse_align import estimate_lag_samples, shift_trace  # noqa: E402
from openlifu_verification.soniq_client import (  # noqa: E402
    PARAM_PII, PARAM_PNP, PARAM_PPP, read_soniq_file, soniq_scan_flags, SoniqClient, SoniqConnectionLost,
    SoniqError, Waveform, capture_shot)
from openlifu_verification.soniq_shot import (  # noqa: E402
    MIN_WINDOW_CYCLES, PRE_EMISSION_GUARD_US, ShotTiming, analyze_shot, averaging_gain, bandpass, drift_fit,
    emission_vs_clean, emission_window_intensity, intensity_envelope, pickup_onset_us, plot_shot, pulse_length_fit,
    switching_settle_us)
from openlifu_verification.pnp import clean_pnp_window_us, windowed_pnp  # noqa: E402

logger = logging.getLogger("ver14")

PAD_MM = 8.0                 # coupling pad: depth below the pad surface = z - 8 mm
SOS_WATER_DEFAULT = 1484.0   # m/s, for arrival times until the depth fit gives one
VDIV_STEPS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
SECONDS_PER_RECORD = 0.8     # bench, 8 Dec: about 0.7 s per arm/fire/fetch, plus the move
MIN_Z_MM = 9.0               # never bring the hydrophone closer to the array face than this
MAX_PULSE_US = 500.0         # 7 Dec: 500 us pulses at clinical drive are agreed for the hydrophone
TILT_LEVEL_DEG = 1.0         # the fixture holds the array square; more (at 2 standard errors) is a bad mount
MIN_INTERVAL_MS = 20.0       # single-focus repeat interval agreed for the hydrophone
TRAIN_INTERVAL_MS = 1.25     # train mode: pulse + the firmware's 1 ms profile switch, with margin
MAX_TRAIN_ON_US = 2000.0     # train mode: sound per record (16 x 100 us = 1.6 ms)
TRAIN_SAMPLES_PER_CYCLE = 10  # SONIQ crashed on 25 (200k points), bench 11 Dec
SHOT_INTERVAL_MS = 50.0      # SONIQ averaging, focus mode: one pulse per scope trigger (>= MIN_INTERVAL_MS)
TRAIN_REPEAT_MS = 100.0      # SONIQ averaging, train mode: one whole train per scope trigger
CLEAN_END_MARGIN_US = 1.25   # clean window ends half a cycle before the first element's sound falls
CLEAN_START_MARGIN_US = 2.0  # until `rfcheck` measures how long the pickup takes to die away
FREE_FOCUS_MIN_INTERVAL_MS = 5.0  # Peter, 15 Dec: one focus free-running, 100 us every 5 ms (2 % duty), is ok
FREE_POINT_S = 5.5  # maps --mode free: move, record and analysis per point (bench, 15 Dec: 5.5 s; 16 Dec: 3.8 s)
FREE_CHECK_TOL = 0.10  # maps --mode free: the train's reading at each focus's peak against `peaks`, before each grid
FREE_TRAIN_INTERVAL_MS = 1.2  # free-running train: 17 slots must fit a 20 ms record (SONIQ's next timebase is 50 ms)
TRAIN_MODE_DUTY = MAX_TRAIN_ON_US / (2 * 16 * TRAIN_INTERVAL_MS * 1e3)  # the repeated-train limit: 1.6 ms per 40 ms
# Peter, 16 Dec: the free-running train's 7.8 % (16 x 100 us every 17 x 1.2 ms) is accepted without a flag.
D_MAX_TIMEBASE_US = 2000.0  # SONIQ 5.3.7 closed itself on 5 ms/div records twice (18 Dec)
SONIQ_POINT_S = 0.45  # maps --mode soniq: SONIQ's 2D scan per point (bench, 18 Dec: 0.40-0.48 s)
REF_TOL_DB = 1.0  # maps --mode soniq: the grid's centre read after the scans against before them (per-focus PNP, median)
D_SPOT_TOL = 0.05  # maps --mode soniq: the spot checks' median against the scan, before it is flagged
FREE_TRAIN_DUTY = 16 * 100.0 / (17 * FREE_TRAIN_INTERVAL_MS * 1e3)

# The default scan plan (Q14-9, Q14-10). Every grid is in SONIQ positions in the
# array frame once `depth` and `align` have relabelled SONIQ.
DEFAULT_PLAN = {
    "pulse_us": 100.0,
    "axial": {"lateral_half_mm": 12.0, "lateral_step_mm": 1.0, "z_from_mm": 10.0, "z_to_mm": 65.0,
              "z_step_mm": 2.5},
    "zpeak": {"inner_half_mm": 15.0, "inner_step_mm": 1.0, "outer_half_mm": 75.0, "outer_step_mm": 5.0},
    "plane11": {"z_mm": 11.0, "inner_half_mm": 20.0, "inner_step_mm": 1.0, "outer_half_mm": 40.0,
                "outer_step_mm": 5.0},
    "post": {"z_mm": 58.0, "inner_half_mm": 15.0, "inner_step_mm": 1.0, "outer_half_mm": 75.0,
             "outer_step_mm": 5.0},
}
GRID_ORDER = ("axial_xz", "axial_yz", "zpeak", "plane11", "post")
# How far the hydrophone can go from the beam axis (SONIQ labels after `align`), each side, mm. Bench,
# 18 Dec: the +x limit switch trips at x +49.1; -x reaches -99 (SONIQ's soft limit); y reaches +/-75
# (tested no further). A 2 mm margin on the switch. maps --mode soniq stops a coarse plane at the last
# step inside these and refuses any scan that would go past them.
STAGE_REACH_MM = {"x": (-95.0, 47.0), "y": (-75.0, 75.0)}

# ---------------------------------------------------------------- stop request
#: Set (from another thread) to stop the run at the next point. The step then leaves the same way as on
#: Ctrl+C: the transmitter stops, HV goes off and SONIQ is put back as it was.
ABORT = threading.Event()
#: The same request from another program (the VER-14 GUI's Stop button): this file in the session folder.
#: Each step checks for it at the next line scan, map point or SONIQ scan and between grids; `run` between
#: steps. `run` deletes an old one when it starts.
STOP_FILE_NAME = "STOP_REQUESTED"
STOPPED_EXIT = 76  # a step's or run's exit code when it stopped on request
_stop_file: Path | None = None


class RunAborted(Exception):
    """The operator asked the run to stop. Running the same command again resumes."""


def check_abort() -> None:
    if ABORT.is_set() or (_stop_file is not None and _stop_file.exists()):
        logger.warning("STOPPED on request: stopping here; run the same command again to resume")
        raise RunAborted("stopped by the operator")


# ---------------------------------------------------------------- session folder
class Step:
    """One step's folder inside the session: log, rows (results.csv), raw records, json."""

    def __init__(self, session: Path, name: str, args=None):
        self.path = session / name
        self.path.mkdir(parents=True, exist_ok=True)
        self.args = args
        self._fh = logging.FileHandler(self.path / "log.txt", encoding="utf-8")
        self._fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(self._fh)
        self.rows: list[dict] = []
        self.records: list[np.ndarray] = []
        self.meta: list[dict] = []
        logger.info("---- %s, %s", name, datetime.now().isoformat(timespec="seconds"))

    def json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=2, default=sd._jsonable), encoding="utf-8")

    def add_shot(self, wf, meta: dict) -> None:
        """Keep one raw record (the dry-run depth step calls this too)."""
        self.records.append(np.asarray(wf.volts, dtype=np.float32))
        self.meta.append({**meta, "timebase_us": wf.timebase_us, "delay_us": wf.delay_us,
                          "offset_to_first_div_us": wf.offset_to_first_div_us,
                          "volts_per_div": wf.volts_per_div, "soniq_params": wf.soniq_params})

    def close(self) -> None:
        if self.rows:
            write_csv(self.path / "results.csv", self.rows)
        if self.records:
            save_records(self.path / "records.npz", self.records, self.meta)
        logging.getLogger().removeHandler(self._fh)
        self._fh.close()


def write_csv(path: Path, rows: list[dict], append: bool = False) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if append and path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            keys = next(csv.reader(f))
    with open(path, "a" if append and path.exists() else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if not (append and f.tell()):
            w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save_records(path: Path, records: list[np.ndarray], meta: list[dict]) -> None:
    n = max(len(v) for v in records)
    arr = np.full((len(records), n), np.nan, dtype=np.float32)
    for i, v in enumerate(records):
        arr[i, :len(v)] = v
    np.savez_compressed(path, volts=arr, meta=json.dumps(meta, default=sd._jsonable))


def session_state(session: Path) -> dict:
    f = session / "session.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def update_session(session: Path, **kv) -> dict:
    st = session_state(session)
    st.update(kv)
    (session / "session.json").write_text(json.dumps(st, indent=2, default=sd._jsonable), encoding="utf-8")
    return st


# ---------------------------------------------------------------- transmitter
def whole_cycles(duration_us: float, frequency_khz: float) -> tuple[int, float]:
    """n whole cycles for duration_us; ask the SDK for n + 1/2 (it floors to whole cycles)."""
    n = max(1, int(round(duration_us * frequency_khz / 1000.0)))
    return n, (n + 0.5) * 1000.0 / frequency_khz


def check_voltage(preset, voltage: float) -> None:
    lo, hi = preset.voltage_range
    if not lo <= voltage <= hi:
        raise SystemExit(f"{voltage:g} V is outside the preset's range {lo:g}-{hi:g} V")


def check_focus_drive(preset, voltage: float, duration_us: float, interval_ms: float) -> None:
    check_voltage(preset, voltage)
    if duration_us > MAX_PULSE_US or interval_ms < MIN_INTERVAL_MS:
        raise SystemExit(f"{duration_us:g} us every {interval_ms:g} ms is beyond what was agreed for the "
                         f"hydrophone ({MAX_PULSE_US:g} us, >= {MIN_INTERVAL_MS:g} ms)")


def check_train_drive(preset, voltage: float, duration_us: float, interval_ms: float,
                      repeat_ms: float = TRAIN_REPEAT_MS) -> None:
    check_voltage(preset, voltage)
    if duration_us * preset.n_foci > MAX_TRAIN_ON_US:
        raise SystemExit(f"train: {preset.n_foci} x {duration_us:g} us is more sound per record than "
                         f"{MAX_TRAIN_ON_US:g} us")
    if interval_ms * 1e3 < duration_us + 1000.0:
        raise SystemExit("train: the pulse interval must exceed the pulse by the firmware's 1 ms "
                         "profile-switch time")
    if repeat_ms < 2 * preset.n_foci * interval_ms:
        raise SystemExit(f"train: repeat trains at least {2 * preset.n_foci * interval_ms:g} ms apart, so the "
                         "scope has re-armed before the next train's first pulse")


def _pulse(preset, duration_us: float) -> tuple[dict, int]:
    n, dur = whole_cycles(duration_us, preset.frequency_khz)
    return {"frequency": preset.frequency_khz * 1e3, "duration": dur * 1e-6, "amplitude": 1.0}, n


class PresetTransmitter(sd.Transmitter):
    """Loads rows of the released preset into the transmitter unchanged."""

    def _prepare(self, voltage: float) -> None:
        self.tank._set_hv_voltage(voltage)
        try:
            self.tank.lifu.txdevice.async_mode(False)  # as configure_lifu: large writes race STATUS
        except Exception as e:  # noqa: BLE001
            logger.debug("async_mode(False): %s", e)
        # As the released image: compile_preset passes module_invert only when the preset has it.
        self.tank.lifu.txdevice.set_module_invert(self._preset.data.get("module_invert", False))

    def load_focus(self, preset, k: int, *, voltage: float, duration_us: float,
                   interval_ms: float = MIN_INTERVAL_MS, shots: int = 1) -> dict:
        """Focus k's row; one fire sends ``shots`` pulses ``interval_ms`` apart
        (one scope trigger each, for SONIQ's averaging)."""
        check_focus_drive(preset, voltage, duration_us, interval_ms)
        self._preset = preset
        self._prepare(voltage)
        pulse, n = _pulse(preset, duration_us)
        delays, apod = preset.row(k)
        self.tank.lifu.txdevice.set_solution(
            pulse=pulse, delays=delays, apodizations=apod,
            sequence={"pulse_interval": interval_ms * 1e-3, "pulse_count": int(shots),
                      "pulse_train_interval": 0.0, "pulse_train_count": 1},
            trigger_mode="single", profile_index=1, profile_increment=False)
        self.tank.enable_hv_output(wait=True)
        logger.info("loaded %s %d: %d cycles, %g V, %d elements on, %d pulse(s) per fire",
                    "steered on-axis focus" if preset.path.endswith("#axis") else "preset focus", k, n, voltage,
                    int(apod.sum()), shots)
        return {"mode": "focus", "focus": k, "cycles": n, "voltage": voltage, "shots": shots}

    def load_train(self, preset, *, voltage: float, duration_us: float,
                   interval_ms: float = TRAIN_INTERVAL_MS, shots: int = 1,
                   repeat_ms: float = TRAIN_REPEAT_MS) -> dict:
        """All rows, cycled at pulse boundaries as the released preset runs them
        (compile_preset: execution_order 1..N, pulse_count N); one fire sends
        ``shots`` whole trains ``repeat_ms`` apart."""
        check_train_drive(preset, voltage, duration_us, interval_ms, repeat_ms)
        self._preset = preset
        self._prepare(voltage)
        pulse, n = _pulse(preset, duration_us)
        self.tank.lifu.txdevice.set_solution(
            pulse=pulse, delays=preset.delays_s, apodizations=preset.apodization,
            sequence={"pulse_interval": interval_ms * 1e-3, "pulse_count": preset.n_foci,
                      "pulse_train_interval": repeat_ms * 1e-3 if shots > 1 else 0.0,
                      "pulse_train_count": int(shots)},
            trigger_mode="single", profile_index=1)
        self.tank.enable_hv_output(wait=True)
        logger.info("loaded the %d-focus train: %d cycles per pulse, %g ms apart, %g V, %d train(s) per fire",
                    preset.n_foci, n, interval_ms, voltage, shots)
        return {"mode": "train", "cycles": n, "voltage": voltage, "interval_ms": interval_ms, "shots": shots}


def check_free_focus(preset, voltage: float, duration_us: float, interval_ms: float) -> None:
    check_voltage(preset, voltage)
    if duration_us > DEFAULT_PLAN["pulse_us"] or interval_ms < FREE_FOCUS_MIN_INTERVAL_MS:
        raise SystemExit(f"free-running focus: {duration_us:g} us every {interval_ms:g} ms is beyond what was agreed "
                         f"({DEFAULT_PLAN['pulse_us']:g} us every {FREE_FOCUS_MIN_INTERVAL_MS:g} ms)")


def check_free_train(preset, voltage: float, duration_us: float, interval_ms: float, duty_ok: bool) -> float:
    """The free-running train's period (16 pulses and one empty slot); its duty needs --free-train-duty-ok
    when it is above the agreed 7.8 %."""
    check_voltage(preset, voltage)
    if interval_ms * 1e3 < duration_us + 1000.0:
        raise SystemExit("free-running train: the pulse interval must exceed the pulse by the firmware's 1 ms "
                         "profile switch")
    period_ms = (preset.n_foci + 1) * interval_ms
    duty = preset.n_foci * duration_us / (period_ms * 1e3)
    if duty > FREE_TRAIN_DUTY + 1e-9 and not duty_ok:
        raise SystemExit(f"free-running train: {preset.n_foci} x {duration_us:g} us every {period_ms:g} ms is "
                         f"{100 * duty:.1f} % duty at the hydrophone, above the {100 * FREE_TRAIN_DUTY:.1f} % agreed "
                         "for it. Add --free-train-duty-ok to run it")
    return period_ms


def _free_focus(self, preset, k: int, *, voltage: float, duration_us: float, interval_ms: float) -> dict:
    """Focus k's row, repeating every ``interval_ms`` until stop(): SONIQ's own scans run on it."""
    check_free_focus(preset, voltage, duration_us, interval_ms)
    self._preset = preset
    self._prepare(voltage)
    pulse, n = _pulse(preset, duration_us)
    delays, apod = preset.row(k)
    self.tank.lifu.txdevice.set_solution(
        pulse=pulse, delays=delays, apodizations=apod,
        sequence={"pulse_interval": interval_ms * 1e-3, "pulse_count": 1,
                  "pulse_train_interval": 0.0, "pulse_train_count": 1},
        trigger_mode="continuous", profile_index=1, profile_increment=False)
    self.tank.enable_hv_output(wait=True)
    self.tank.lifu.txdevice.start_trigger()
    logger.info("focus %d free-running: %d cycles every %g ms, %g V", k, n, interval_ms, voltage)
    return {"mode": "free_focus", "focus": k, "cycles": n, "voltage": voltage, "interval_ms": interval_ms}


def _free_train(self, preset, *, voltage: float, duration_us: float, interval_ms: float, duty_ok: bool) -> dict:
    """All 16 rows ``interval_ms`` apart, then one empty slot, repeating until stop(). The
    trigger output marks every pulse, so a record may start at any of them; the empty slot
    says which (focus 1 follows it)."""
    period_ms = check_free_train(preset, voltage, duration_us, interval_ms, duty_ok)
    self._preset = preset
    self._prepare(voltage)
    pulse, n = _pulse(preset, duration_us)
    self.tank.lifu.txdevice.set_solution(
        pulse=pulse, delays=preset.delays_s, apodizations=preset.apodization,
        sequence={"pulse_interval": interval_ms * 1e-3, "pulse_count": preset.n_foci,
                  "pulse_train_interval": period_ms * 1e-3, "pulse_train_count": 1},
        trigger_mode="continuous", profile_index=1)
    self.tank.enable_hv_output(wait=True)
    self.tank.lifu.txdevice.start_trigger()
    logger.info("the %d-focus train free-running: %d cycles per pulse, %g ms apart, one empty slot, %g ms period, "
                "%g V", preset.n_foci, n, interval_ms, period_ms, voltage)
    return {"mode": "free_train", "cycles": n, "voltage": voltage, "interval_ms": interval_ms, "period_ms": period_ms}


def _hv_reading(self) -> float:
    """The console's measured HV output (V), NaN if it cannot be read."""
    try:
        return float(self.tank.lifu.hvcontroller.get_voltage())
    except Exception as e:  # noqa: BLE001 -- a diagnostic, never a reason to stop
        logger.warning("HV readback failed: %s", e)
        return float("nan")


PresetTransmitter.run_free_focus = _free_focus
PresetTransmitter.run_free_train = _free_train
PresetTransmitter.hv_reading = _hv_reading


def timing_preset_path(clinical_path: str) -> Path:
    """The research `lowv` preset beside the clinical one in the release package (the same
    sequence at 15 V, so a hydrophone can sit in the beam for whole 50 ms pulses)."""
    p = Path(clinical_path)
    name = "diathermy_soft_tissue_lowv_settings.json"
    beside = p.parent / name  # a copy kept next to the clinical file
    if beside.exists() or len(p.parents) < 3:
        return beside
    return p.parents[2] / "research" / "diathermy_soft_tissue_lowv" / name


def _load_sequence(tx, preset, voltage: float) -> None:
    check_voltage(preset, voltage)
    tx._preset = preset
    tx._prepare(voltage)
    pulse, n = _pulse(preset, preset.pulse_length_us)
    tx.tank.lifu.txdevice.set_solution(
        pulse=pulse, delays=preset.delays_s, apodizations=preset.apodization,
        sequence={"pulse_interval": preset.pulse_interval_ms * 1e-3, "pulse_count": preset.n_foci,
                  "pulse_train_interval": 0.0, "pulse_train_count": 1},
        trigger_mode="single", profile_index=1)
    tx.tank.enable_hv_output(wait=True)
    logger.info("loaded the preset's own sequence: %d pulses of %g ms, %g ms apart, %g V", preset.n_foci,
                preset.pulse_length_us / 1000.0, preset.pulse_interval_ms, voltage)


PresetTransmitter.load_sequence = lambda self, preset, *, voltage: _load_sequence(self, preset, voltage)


class FakePresetWorld(sd.FakeWorld):
    """The fake tank, with a field built from the preset's own delays and apodization."""

    def __init__(self, args, v_per_mpa=0.05):
        super().__init__(args, v_per_mpa)
        self.preset = load_preset(args.preset)
        self.P = element_positions_mm()
        self.state.update(row=None, train=False)
        # The stage starts registered a little off the array frame; depth/align fix it.
        self.soniq.pos = {0: 0.0, 1: 0.0, 2: float(getattr(args, "fake_start_z_mm", None) or 45.0)}
        self.soniq.label_off = {0: 0.7, 1: -0.5, 2: float(getattr(args, "fake_z_label_off_mm", None) or 0.4)}
        self.k_mpa_mm_per_v = 0.4 * 35.0 / (34 * 30.0)  # about 0.4 MPa at the focus at 30 V
        self.c_mm_us = SOS_WATER_DEFAULT * 1e-3
        self.spike_v = 3e-4  # rms of one switching spike, per element at 30 V
        self.spike_tau_us = 0.3
        self.droop_pct_per_ms = float(getattr(args, "fake_droop_pct_per_ms", 0.0) or 0.0)
        tx_deg, ty_deg = getattr(args, "fake_tilt_deg", None) or (0.0, 0.0)
        self.tilt = (math.tan(math.radians(tx_deg)), math.tan(math.radians(ty_deg)))  # array axis per mm of z

    def _row(self, k, t, h, v_out):
        s = self.state
        f = self.args.frequency_khz / 1000.0
        pre = s.get("preset") or self.preset  # the tilt check loads steered rows
        on = pre.apodization[k - 1] > 0
        d = pre.delays_s[k - 1][on] * 1e6
        r = np.linalg.norm(self.P[on] - h, axis=1)
        D, ramp = s["duration"], 1.5
        lo = np.searchsorted(t, d.min() - 1.0)
        hi = np.searchsorted(t, d.max() + D + r.max() / self.c_mm_us + 2.0)
        tt = t[lo:hi]
        if tt.size < 2:  # this pulse falls outside the record
            return
        p = np.zeros_like(tt)
        for di, ri in zip(d, r):
            tau = tt - di - ri / self.c_mm_us
            env = np.clip(tau / ramp, 0, 1) * np.clip((D + ramp - tau) / ramp, 0, 1)  # rings down after the drive stops
            env *= 1.0 - self.droop_pct_per_ms / 200.0 * np.clip(tau, 0, D) / 1000.0  # pressure: half the I_PA droop
            p += self.k_mpa_mm_per_v * s["voltage"] / ri * env * np.sin(2 * np.pi * f * tau)
        v_out[lo:hi] += p * self.v_per_mpa
        # Transmit pickup: a spike at every level change of every element (up, ground,
        # down, ground: four per cycle at 66 % duty), random in size from pulse to
        # pulse, ringing for about a microsecond; the same wherever the hydrophone is.
        T = 1.0 / f
        n_cyc = int(round(D * f))
        offs = np.array([0.0, T / 3, T / 2, 5 * T / 6])
        edges = (d[:, None, None] + np.arange(n_cyc)[None, :, None] * T + offs[None, None, :]).ravel()
        edges = np.concatenate([edges, d + n_cyc * T])
        dt = float(tt[1] - tt[0])
        idx = np.round((edges - tt[0]) / dt).astype(int)
        keep = (idx >= 0) & (idx < tt.size)
        imp = np.zeros_like(tt)
        np.add.at(imp, idx[keep], self.rng.normal(0.0, 1.0, int(keep.sum())))
        th = np.arange(0.0, 8 * self.spike_tau_us, dt)
        kern = np.exp(-th / self.spike_tau_us) * np.sin(2 * np.pi * 1.5 * th)
        v_out[lo:hi] += self.spike_v * s["voltage"] / 30.0 * np.convolve(imp, kern)[:tt.size]

    def signal(self, t_trig, pos):
        s = self.state
        if s.get("row") is None and not s.get("train"):
            return super().signal(t_trig, pos)
        t = t_trig - self.args.transmit_delay_us
        # A tilted array: its axis drifts sideways in the stage frame by tilt x z.
        h = np.array([pos["x"] - self.tilt[0] * pos["z"], pos["y"] - self.tilt[1] * pos["z"], pos["z"]])
        v = np.zeros_like(t)
        if s.get("train"):
            T = s["interval_ms"] * 1e3
            n = self.preset.n_foci
            j = int(self.rng.integers(1, n + 1)) if s.get("free") else 1  # the pulse the scope triggered on
            for k in range(1, n + 1):
                tk = t - ((k - j) % (n + 1) if s.get("free") else k - 1) * T
                vk = np.zeros_like(t)
                self._row(k, tk, h, vk)
                v += vk
        else:
            self._row(s["row"], t, h, v)
        return v + 0.003 + self.rng.normal(0, 2e-4, t.size)


class FakePresetTransmitter(sd.FakeTransmitter):
    """The fake transmitter. ``world.state["hv_on"]`` follows HV as the real one does: on with each load,
    off when the transmitter is closed (VerificationTank.__exit__ turns HV off)."""

    def __exit__(self, *exc):
        self.world.state["hv_on"] = False

    def load_sequence(self, preset, *, voltage):
        check_voltage(preset, voltage)
        self.world.state["hv_on"] = True
        n, _ = whole_cycles(preset.pulse_length_us, preset.frequency_khz)
        self.world.state.update(row=None, train=True, preset=None, voltage=voltage,
                                interval_ms=preset.pulse_interval_ms, duration=n * 1000.0 / preset.frequency_khz)

    def configure(self, **kw):
        self.world.state.update(row=None, train=False, hv_on=True)
        return super().configure(**kw)

    def load_focus(self, preset, k, *, voltage, duration_us, interval_ms=MIN_INTERVAL_MS, shots=1):
        check_focus_drive(preset, voltage, duration_us, interval_ms)
        n, _ = whole_cycles(duration_us, preset.frequency_khz)
        self.world.state.update(row=k, train=False, voltage=voltage, duration=n * 1000.0 / preset.frequency_khz,
                                preset=preset, hv_on=True)
        return {"mode": "focus", "focus": k, "cycles": n, "voltage": voltage, "shots": shots}

    def run_free_focus(self, preset, k, *, voltage, duration_us, interval_ms):
        check_free_focus(preset, voltage, duration_us, interval_ms)
        n, _ = whole_cycles(duration_us, preset.frequency_khz)
        self.world.state.update(row=k, train=False, free=False, voltage=voltage,
                                duration=n * 1000.0 / preset.frequency_khz, preset=preset, hv_on=True)
        self.world.soniq.free_running = True
        return {"mode": "free_focus", "focus": k, "cycles": n, "voltage": voltage, "interval_ms": interval_ms}

    def run_free_train(self, preset, *, voltage, duration_us, interval_ms, duty_ok):
        period_ms = check_free_train(preset, voltage, duration_us, interval_ms, duty_ok)
        n, _ = whole_cycles(duration_us, preset.frequency_khz)
        self.world.state.update(row=None, train=True, free=True, preset=None, voltage=voltage,
                                interval_ms=interval_ms, duration=n * 1000.0 / preset.frequency_khz, hv_on=True)
        self.world.soniq.free_running = True
        return {"mode": "free_train", "cycles": n, "voltage": voltage, "interval_ms": interval_ms,
                "period_ms": period_ms}

    def stop(self):
        self.world.soniq.free_running = False
        self.world.state["free"] = False
        self.world.state["triggering"] = False

    def hv_reading(self):
        return float(self.world.state.get("voltage") or float("nan"))

    def load_train(self, preset, *, voltage, duration_us, interval_ms=TRAIN_INTERVAL_MS, shots=1,
                   repeat_ms=TRAIN_REPEAT_MS):
        check_train_drive(preset, voltage, duration_us, interval_ms, repeat_ms)
        n, _ = whole_cycles(duration_us, preset.frequency_khz)
        self.world.state.update(row=None, train=True, preset=None, voltage=voltage, interval_ms=interval_ms,
                                duration=n * 1000.0 / preset.frequency_khz, hv_on=True)
        return {"mode": "train", "cycles": n, "voltage": voltage, "interval_ms": interval_ms}


# ---------------------------------------------------------------- shots
class Ctx:
    """Everything one acquisition needs."""

    def __init__(self, soniq, tx, args, preset, v_per_mpa, step: Step):
        self.soniq, self.tx, self.args, self.preset = soniq, tx, args, preset
        self.v_per_mpa = v_per_mpa
        self.step = step
        st = session_state(Path(args.session))
        self.sos = float(st.get("sos_m_s") or SOS_WATER_DEFAULT)
        self.rho_c = rho_c_water(water_temp(st))
        self.voltage = float(st.get("drive_voltage") or preset.voltage)
        self.vdiv = args.vdiv
        self.range_down = None  # (V/div before, V/div after, peak volts before) of the last step down, until checked
        self.loaded = None
        self.last_wf = None
        self.positions = element_positions_mm()
        self.frequency_khz = float((st.get("frequency") or {}).get("frequency_khz") or preset.frequency_khz)
        if not np.isfinite(self.frequency_khz):
            self.frequency_khz = preset.frequency_khz
        self.state = st
        self.averages = 1
        self.free_running = False  # the transmitter repeats by itself: records need no fire
        self.search_focus = None  # set by searching(): this focus free-runs and SONIQ scans the search lines

    def set_averages(self, n: int, *, gated: bool = True) -> None:
        """SONIQ averages ``n`` triggers per record; one fire then sends n pulses (or trains)."""
        n = max(1, int(n))
        if gated and n > 1 and not self.state.get("acq_ok") and not self.args.fake:
            raise SystemExit(f"--averages {n} needs a passed `acq` step in this session (or use --averages 1)")
        if n != self.averages:
            self.averages = n
            self.write_averages()

    def write_averages(self) -> None:
        self.soniq.call("SetScopeWFAverage", self.averages > 1)
        self.soniq.call("SetScopeWFAveraging", self.averages)
        self.soniq.call("SetScopeMedianWF", False)
        self.soniq.call("SetScopeUseCorrelation", bool(self.args.soniq_correlation))

    def fire_period_s(self) -> float:
        """Time for one fire's worth of pulses or trains."""
        if self.loaded and self.loaded[0] == "train":
            return self.averages * self.args.train_repeat_ms * 1e-3
        return self.averages * self.args.shot_interval_ms * 1e-3

    def load(self, k: int, duration_us: float) -> None:
        if self.loaded != (k, duration_us, self.averages):
            iv = self.args.shot_interval_ms if self.averages > 1 else MIN_INTERVAL_MS
            self.tx.load_focus(self.preset, k, voltage=self.voltage, duration_us=duration_us, interval_ms=iv,
                               shots=self.averages)
            self.loaded = (k, duration_us, self.averages)

    def load_train(self, duration_us: float) -> None:
        if self.loaded != ("train", duration_us, self.averages):
            self.tx.load_train(self.preset, voltage=self.voltage, duration_us=duration_us,
                               interval_ms=self.args.train_interval_ms, shots=self.averages,
                               repeat_ms=self.args.train_repeat_ms)
            self.loaded = ("train", duration_us, self.averages)

    @property
    def start_margin_us(self) -> float:
        """Clean-window start margin: as `rfcheck` measured it, else the option."""
        m = self.state.get("clean_start_margin_us")
        return float(m) if m is not None and self.args.clean_start_margin_us is None else \
            float(self.args.clean_start_margin_us if self.args.clean_start_margin_us is not None
                  else CLEAN_START_MARGIN_US)

    def clean_cycles(self, timing: ShotTiming) -> float:
        try:
            lo, hi = clean_pnp_window_us(duration_us=timing.duration_us, arrival_us=timing.first_arrival_us,
                                         last_arrival_us=timing.last_arrival_us, max_delay_us=timing.max_delay_us,
                                         start_margin_us=self.start_margin_us,
                                         end_margin_us=self.args.clean_end_margin_us)
        except ValueError:
            return 0.0
        return (hi - lo) * self.preset.frequency_khz / 1000.0

    def set_vdiv(self, v: float) -> None:
        self.vdiv = v
        self.soniq.call("SetScopeSensitivity", self.args.channel, v)


def rho_c_water(temp_c: float) -> float:
    """rho c of pure water (Pa s/m): Marczak speed of sound and a cubic density fit, 15-30 C."""
    t = float(temp_c)
    c = (1.402385e3 + 5.038813 * t - 5.799136e-2 * t ** 2 + 3.287156e-4 * t ** 3
         - 1.398845e-6 * t ** 4 + 2.787860e-9 * t ** 5)
    rho = 999.84 + 0.0662 * t - 0.00845 * t ** 2 + 4.5e-5 * t ** 3
    return rho * c


def water_temp_from_sos(c_m_s: float) -> float:
    """Water temperature (C) whose Marczak speed of sound is c_m_s (pure water, 0-40 C)."""
    lo, hi = 0.0, 40.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if rho_c_water(mid) / (999.84 + 0.0662 * mid - 0.00845 * mid ** 2 + 4.5e-5 * mid ** 3) < c_m_s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def water_temp(st: dict) -> float:
    """The measured water temperature; else the one `depth` estimated from the speed of sound; else 22 C."""
    for k in ("water_temp_c", "water_temp_est_c"):
        if st.get(k) is not None:
            return float(st[k])
    return 22.0


def prepare_record(ctx: Ctx, *, duration_us: float, z_max_mm: float, train: bool = False,
                   slots: int | None = None, interval_ms: float | None = None) -> None:
    """Scope set up from the start of emission to past the ring-down at z_max (whole train if
    train; ``slots`` pulse slots ``interval_ms`` apart if given)."""
    ctx.soniq.configure(sd.scope_config_from_args(ctx.args), freq_MHz=ctx.preset.frequency_khz / 1000.0,
                        prf_Hz=50.0)
    ctx.write_averages()  # configure() writes SONIQ's averaging off; this sets ctx.averages
    ctx.set_vdiv(ctx.vdiv)
    d_max = float(ctx.preset.delays_s.max() * 1e6)
    tof = math.hypot(z_max_mm, 25.0) / (ctx.sos * 1e-3)
    if slots:
        lead = (slots - 1) * interval_ms * 1e3
    else:
        lead = (ctx.preset.n_foci - 1) * ctx.args.train_interval_ms * 1e3 if train else 0.0
    sd.set_record(ctx.soniq, start_em_us=-20.0, stop_em_us=lead + duration_us + d_max + tof + 30.0,
                  transmit_delay_us=ctx.args.transmit_delay_us, freq_kHz=ctx.preset.frequency_khz,
                  samples_per_cycle=ctx.args.train_samples_per_cycle if train or slots else 40)


def shot_timing(ctx: Ctx, k: int, h, duration_us: float) -> ShotTiming:
    a = arrival_timing_us(ctx.preset, k, h, ctx.positions, ctx.sos)
    n, _ = whole_cycles(duration_us, ctx.preset.frequency_khz)
    return ShotTiming(n * 1000.0 / ctx.preset.frequency_khz, a["first_arrival_us"], a["last_arrival_us"],
                      a["d_max_us"], emission_start_us=a["d_min_us"])


def range_scaling_ok(v_before: float, v_after: float, vdiv_before: float, vdiv_after: float) -> bool:
    """After the scope range steps down, the next record should read about the same volts (the
    signal did not change); if it reads them scaled by the range ratio instead, the scope kept its
    old range while the volts were scaled at the new one (14 Dec: 20 mV/div held, read at 10 and
    4 mV/div, 5x low). The limit is the geometric middle of 1 and the range ratio."""
    if v_before <= 0 or v_after <= 0 or vdiv_after >= vdiv_before:
        return True
    return v_after / v_before >= math.sqrt(vdiv_after / vdiv_before)


def capture_ranged(ctx: Ctx, windows: list[tuple[float, float]]):
    """One record; the scope range steps up and the record is retaken if the
    acoustic part (``windows``, emission frame) clips, and steps down for the
    next record when it uses under 15 % of full scale."""
    a = ctx.args
    # One fire sends ctx.averages pulses (or trains); refire only once they are all out.
    refire = max(a.refire_after_s, ctx.fire_period_s() + 0.5)
    for _ in range(len(VDIV_STEPS)):
        if ctx.free_running:  # the next trigger comes by itself; "fires" count waits
            wf, cap = capture_shot(ctx.soniq, lambda: None, arm_delay_s=0.0, refire_after_s=1.0, max_fires=5,
                                   timeout_s=8.0)
        else:
            wf, cap = capture_shot(ctx.soniq, ctx.tx.fire, arm_delay_s=a.arm_delay_s, refire_after_s=refire,
                                   max_fires=a.max_fires, timeout_s=refire * a.max_fires + 2.0)
        cap["averages"] = ctx.averages
        t = wf.time_from_trigger_us() - ctx.args.transmit_delay_us
        acoustic = np.zeros(t.size, bool)
        for lo, hi in windows:
            acoustic |= (t >= lo) & (t <= hi)
        vmax = float(np.max(np.abs(wf.volts[acoustic]))) if acoustic.any() else 0.0
        if ctx.range_down is not None:
            before, after, v_before = ctx.range_down
            ctx.range_down = None
            if abs(ctx.vdiv - after) < 1e-12 and not range_scaling_ok(v_before, vmax, before, after):
                raise SystemExit(f"STOPPED: after the scope range stepped down from {before:g} to {after:g} V/div the "
                                 f"signal reads {vmax / v_before:.2f} x the record before, about the range ratio "
                                 f"({after / before:.2f}): the scope likely kept its old range while SONIQ scaled the "
                                 "volts at the new one (14 Dec). Check the scope's range in SONIQ, restart SONIQ if "
                                 "it is stuck, and rerun the step.")
        fs = wf.full_scale_v()
        bigger = [v for v in VDIV_STEPS if v > ctx.vdiv + 1e-12]
        if vmax >= 0.98 * fs and bigger:
            logger.info("clipped at %.3g V/div; retaking at %.3g", ctx.vdiv, bigger[0])
            ctx.set_vdiv(bigger[0])
            continue
        smaller = [v for v in VDIV_STEPS if v < ctx.vdiv - 1e-12]
        if vmax < 0.15 * fs and smaller and ctx.args.autorange_down:
            ctx.range_down = (ctx.vdiv, smaller[-1], vmax)
            ctx.set_vdiv(smaller[-1])  # for the next record; this one is kept
        return wf, cap
    return wf, cap


def segment(wf: Waveform, k: int, interval_us: float, transmit_delay_us: float) -> Waveform:
    """The part of a train record that belongs to pulse ``k``, re-timed so that
    pulse k's emission is at the record's emission zero."""
    t = wf.time_from_trigger_us() - transmit_delay_us
    off = (k - 1) * interval_us
    i0 = int(np.searchsorted(t, off - 20.0))
    i1 = int(np.searchsorted(t, off + interval_us - 20.0))
    v = wf.volts[i0:i1]
    tb = wf.dt_us * len(v) / 10.0
    delay = (t[i0] - off + transmit_delay_us) + tb - wf.offset_to_first_div_us
    return replace(wf, volts=v, timebase_us=tb, delay_us=delay, soniq_params={})


def _analyze(ctx: Ctx, wf, timing: ShotTiming, base: dict) -> tuple[dict, dict, object]:
    res, arrays = analyze_shot(wf, timing, transmit_delay_us=ctx.args.transmit_delay_us,
                               frequency_kHz=ctx.preset.frequency_khz, v_per_mpa=ctx.v_per_mpa, rho_c=ctx.rho_c,
                               start_margin_us=ctx.start_margin_us, end_margin_us=ctx.args.clean_end_margin_us)
    em = emission_window_intensity(arrays, timing, frequency_kHz=ctx.preset.frequency_khz, rho_c=ctx.rho_c)
    # Between one and three clean cycles it is a short window, which `rfcheck` shows reads
    # the same as a long one. Under one cycle (shallow points, e.g. the 11 mm plane) the
    # emission-window reading (switching-noise power subtracted) stands in, marked
    # "emission": it carries the pickup and hydrophone-echo uncertainty `pickup` measures
    # (a few %), accepted for those points.
    clean_ok = res.window_cycles >= MIN_WINDOW_CYCLES and np.isfinite(res.isppa_w_cm2)
    em_ok = not clean_ok and np.isfinite(em["isppa_em_w_cm2"])
    row = {**base, "duration_us": timing.duration_us, "vdiv": wf.volts_per_div,
           "ipa_w_cm2": res.isppa_w_cm2 if clean_ok else em["isppa_em_w_cm2"] if em_ok else float("nan"),
           "ipa_method": ("clean" if res.window_cycles >= 3 else "clean_short") if clean_ok
           else "emission" if em_ok else "none",
           **{kk: v for kk, v in res.as_dict().items() if kk not in ("flags", "window_us")},
           **em, "flags": "; ".join(res.flags)}
    return row, arrays, res


def take(ctx: Ctx, k: int, *, duration_us: float, repeats: int, label: str, keep: bool = True,
         plot: bool = False, extra: dict | None = None) -> list[dict]:
    """``repeats`` single-focus records of focus ``k`` here; one row per record."""
    ctx.load(k, duration_us)
    pos = ctx.soniq.position()
    h = (pos["x"], pos["y"], pos["z"])
    timing = shot_timing(ctx, k, h, duration_us)
    win = [(timing.first_arrival_us - 2.0, timing.last_arrival_us + timing.duration_us + 5.0)]
    rows = []
    for r in range(repeats):
        wf, cap = capture_ranged(ctx, win)
        base = {"label": label, "mode": "focus", "focus": k, "repeat": r, "x_mm": h[0], "y_mm": h[1],
                "z_mm": h[2], "averages": ctx.averages, "fires": cap["fires"], "record_s": round(cap["record_s"], 3),
                **(extra or {})}
        row, arrays, res = _analyze(ctx, wf, timing, base)
        rows.append(row)
        ctx.last_wf = wf
        if keep:
            ctx.step.add_shot(wf, {"label": label, "focus": k, "repeat": r, "position": h,
                                   "timing": timing.__dict__, "capture": cap,
                                   "t_first_us": float(wf.time_from_trigger_us()[0] - ctx.args.transmit_delay_us),
                                   "dt_us": wf.dt_us})
        if plot and r == 0:
            plot_shot(arrays, res, ctx.step.path / f"{label}.png", title=label)
    ctx.soniq.idle()
    ctx.step.rows.extend(rows)
    return rows


def take_train(ctx: Ctx, *, duration_us: float, repeats: int, label: str, keep: bool = True,
               plot: bool = False, extra: dict | None = None) -> list[dict]:
    """``repeats`` train records here; one row per focus per record."""
    ctx.load_train(duration_us)
    pos = ctx.soniq.position()
    h = (pos["x"], pos["y"], pos["z"])
    T = ctx.args.train_interval_ms * 1e3
    timings = {k: shot_timing(ctx, k, h, duration_us) for k in range(1, ctx.preset.n_foci + 1)}
    win = [((k - 1) * T + tm.first_arrival_us - 2.0, (k - 1) * T + tm.last_arrival_us + tm.duration_us + 5.0)
           for k, tm in timings.items()]
    rows = []
    for r in range(repeats):
        wf, cap = capture_ranged(ctx, win)
        ctx.last_wf = wf
        for k, tm in timings.items():
            seg = segment(wf, k, T, ctx.args.transmit_delay_us)
            base = {"label": label, "mode": "train", "focus": k, "repeat": r, "x_mm": h[0], "y_mm": h[1],
                    "z_mm": h[2], "averages": ctx.averages, "fires": cap["fires"],
                    "record_s": round(cap["record_s"], 3), **(extra or {})}
            row, arrays, res = _analyze(ctx, seg, tm, base)
            ts = seg.time_from_trigger_us() - ctx.args.transmit_delay_us
            # The pickup starts when this focus's first element fires (preset delays start above 0).
            row["pickup_slot_error_us"] = (pickup_onset_us(ts, seg.volts, tm.duration_us + tm.max_delay_us)
                                           - tm.emission_start_us)
            rows.append(row)
            if plot and r == 0 and k in (1, 2):
                plot_shot(arrays, res, ctx.step.path / f"{label}_f{k:02d}.png", title=f"{label} focus {k}")
        if keep:
            ctx.step.add_shot(wf, {"label": label, "mode": "train", "repeat": r, "position": h,
                                   "interval_us": T, "timings": {k: tm.__dict__ for k, tm in timings.items()},
                                   "capture": cap, "dt_us": wf.dt_us,
                                   "t_first_us": float(wf.time_from_trigger_us()[0] - ctx.args.transmit_delay_us)})
    ctx.soniq.idle()
    ctx.step.rows.extend(rows)
    return rows


def take_point(ctx: Ctx, k: int | None, p: dict, *, duration_us: float, label: str, keep: bool,
               extra: dict | None = None) -> list[dict]:
    """One map point (already moved there); ``k`` None = the whole train."""
    if k is None:
        return take_train(ctx, duration_us=duration_us, repeats=1, label=label, keep=keep, extra=extra)
    return take(ctx, k, duration_us=duration_us, repeats=1, label=label, keep=keep, extra=extra)


def point_clean_cycles(ctx: Ctx, k: int | None, p: dict, duration_us: float) -> float:
    """Fewest clean-window cycles over the foci a record at ``p`` holds."""
    h = (p["x"], p["y"], p["z"])
    foci = range(1, ctx.preset.n_foci + 1) if k is None else [k]
    return min(ctx.clean_cycles(shot_timing(ctx, f, h, duration_us)) for f in foci)


def median_of(rows, key):
    v = np.array([r[key] for r in rows if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])], float)
    return float(np.median(v)) if v.size else float("nan")


# ---------------------------------------------------------------- peak search
@contextmanager
def searching(ctx: Ctx, k: int, duration_us: float):
    """Around one focus's line searches. With --search-mode soniq (the default) focus k free-runs
    (100 us every 5 ms, agreed 15 Dec) and SONIQ's own scan reads each line (0.3-0.4 s a point,
    compare C/D); otherwise each point is fired and recorded, and the scope range is held (never
    stepped down) so a weak point does not leave a clipped record and a retake at the next.
    Only the position comes from the search: values at a peak come from records taken there."""
    down = ctx.args.autorange_down
    ctx.args.autorange_down = False
    soniq_mode = ctx.args.search_mode == "soniq"
    if soniq_mode:
        averages = ctx.averages
        ctx.set_averages(1, gated=False)
        ctx.tx.run_free_focus(ctx.preset, k, voltage=ctx.voltage, duration_us=duration_us,
                              interval_ms=ctx.args.free_focus_interval_ms)
        ctx.free_running, ctx.search_focus, ctx.loaded = True, k, None
    try:
        yield
    finally:
        ctx.args.autorange_down = down
        if soniq_mode:
            ctx.tx.stop()
            ctx.free_running, ctx.search_focus, ctx.loaded = False, None, None
            ctx.set_averages(averages)


def _scan_line_soniq(ctx: Ctx, k: int, axis: str, centre: dict, offs: np.ndarray, label: str,
                     duration_us: float) -> np.ndarray:
    """SONIQ's scan along one line with focus k free-running: the pulse intensity integral at each
    offset (proportional to I_PA; the pickup it also integrates is under 1 % of it, compare D).
    The range is set on one record at the line's centre, one step up for the stronger points the
    line may reach, and held through the scan (SONIQ's own autoscale stays off)."""
    ok = np.array([(centre["z"] + o if axis == "z" else centre["z"]) >= MIN_Z_MM for o in offs])
    vals = np.full(offs.size, np.nan)
    use = offs[ok]
    ctx.soniq.move_abs(**centre)
    tm = shot_timing(ctx, k, (centre["x"], centre["y"], centre["z"]), duration_us)
    capture_ranged(ctx, [(tm.first_arrival_us - 2.0, tm.last_arrival_us + tm.duration_us + 5.0)])
    bigger = [v for v in VDIV_STEPS if v > ctx.vdiv + 1e-12]
    if bigger:
        ctx.set_vdiv(bigger[0])
    scan = ctx.soniq.scan_1d(axis=axis, start_mm=centre[axis] + use[0], end_mm=centre[axis] + use[-1],
                             points=use.size, params=(PARAM_PII,), record_waveforms=False)
    got = np.asarray(scan["columns"][PARAM_PII], float)
    if got.size != use.size:
        raise SoniqError(f"{label}: SONIQ's {axis} scan returned {got.size} points for {use.size}")
    vals[ok] = got
    logger.debug("%s: SONIQ %s line scan of %d points at %.3g V/div", label, axis, use.size, ctx.vdiv)
    return vals


def scan_line(ctx: Ctx, k: int, axis: str, centre: dict, half: float, step: float, label: str,
              duration_us: float) -> tuple[np.ndarray, np.ndarray]:
    """Focus ``k``'s level at offsets along ``axis`` through ``centre`` (nan where z is too near):
    I_PA point by point, or SONIQ's PII per point inside searching() in soniq mode."""
    offs = np.arange(-half, half + 1e-9, step)
    check_abort()
    if ctx.search_focus == k:
        return offs, _scan_line_soniq(ctx, k, axis, centre, offs, label, duration_us)
    vals = []
    for o in offs:
        check_abort()
        tgt = dict(centre)
        tgt[axis] = centre[axis] + o
        if tgt["z"] < MIN_Z_MM:
            vals.append(np.nan)
            continue
        ctx.soniq.move_abs(**tgt)
        rows = take(ctx, k, duration_us=duration_us, repeats=1, label=label, keep=False,
                    extra={"search_axis": axis, "offset_mm": float(o)})
        vals.append(median_of(rows, "ipa_w_cm2"))
    return offs, np.array(vals)


def line_search(ctx: Ctx, k: int, axis: str, centre: dict, half: float, step: float, label: str,
                duration_us: float) -> float:
    """Move along ``axis`` through ``centre``; return the I_PA peak position (parabolic refinement)."""
    offs, vals = scan_line(ctx, k, axis, centre, half, step, label, duration_us)
    if not np.isfinite(vals).any():
        raise SoniqError(f"{label}: no signal along {axis}")
    i = int(np.nanargmax(vals))
    best = centre[axis] + offs[i]
    if 0 < i < len(vals) - 1 and np.all(np.isfinite(vals[i - 1:i + 2])):
        y0, y1, y2 = vals[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            best += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * step
    if i in (0, len(vals) - 1):
        logger.warning("CHECK: %s: the %s peak is at the end of the search (%+.2f mm); widen it",
                       label, axis, offs[i])
    logger.info("%s: %s peak at %.2f mm (%s %.3g)", label, axis, best,
                "SONIQ PII, mJ/cm2" if ctx.search_focus == k else "I_PA, W/cm2", np.nanmax(vals))
    return float(best)


def find_peak(ctx: Ctx, k: int, guess: dict, *, lateral_half: float, lateral_step: float,
              z_half: float, z_step: float, label: str, duration_us: float) -> dict:
    """Coarse z, x, y line searches, then fine ones around the result."""
    c = dict(guess)
    t0 = time.perf_counter()
    with searching(ctx, k, duration_us):
        c["z"] = line_search(ctx, k, "z", c, z_half, z_step, label, duration_us)
        c["x"] = line_search(ctx, k, "x", c, lateral_half, lateral_step, label, duration_us)
        c["y"] = line_search(ctx, k, "y", c, lateral_half, lateral_step, label, duration_us)
        c["z"] = line_search(ctx, k, "z", c, 4.0, 0.5, label, duration_us)
        c["x"] = line_search(ctx, k, "x", c, 1.5, 0.25, label, duration_us)
        c["y"] = line_search(ctx, k, "y", c, 1.5, 0.25, label, duration_us)
    logger.info("%s: search took %.0f s (%s)", label, time.perf_counter() - t0, ctx.args.search_mode)
    return c


# ---------------------------------------------------------------- steps
def drive_voltage(tx, preset) -> dict:
    """The drive the released application applies: preset voltage x preset sensitivity / array sensitivity."""
    nominal = preset.voltage
    try:
        from openlifu_sdk.io.LIFUTXPresets import adjusted_voltage, module_user_configs
        adj = adjusted_voltage(preset.data, module_user_configs(tx.tank.lifu.txdevice))
        return {**adj, "voltage": float(adj["voltage"]), "nominal": nominal,
                "source": "openlifu_sdk adjusted_voltage"}
    except Exception as e:  # noqa: BLE001 - fake, or an SDK without the helper
        return {"voltage": nominal, "nominal": nominal, "adjusted": False, "source": f"preset nominal ({e})"}


def step_session(parts, args, step: Step):
    soniq, tx, preset, v_per_mpa, info = parts
    foci = fit_foci(preset)
    drive = drive_voltage(tx, preset)
    if not drive.get("adjusted"):
        logger.warning("CHECK: drive not adjusted for this array's sensitivity (%s); using the preset's %g V",
                       drive.get("reason", drive["source"]), drive["voltage"])
    # Serial numbers come from the connected devices' own user configs, not from the operator.
    ident = tx.info.get("identity") or {"console": {}, "modules": []}
    console_sn = ident["console"].get("sn", "")
    module_sns = [m.get("sn", "") for m in ident["modules"]]
    array_sn = "/".join(dict.fromkeys(sn for sn in module_sns if sn))
    if not console_sn or not module_sns or not all(module_sns):
        logger.error("CHECK: a serial number is missing from the device user configs (console %r, transmitter "
                     "modules %s); program it before recording this session", console_sn, module_sns)
    logger.info("devices: transmitter %s (modules %s), console %s", array_sn or "-",
                ", ".join(f"{m['module']}: {m.get('sn') or '-'} fw {m.get('fw') or '-'}" for m in ident["modules"]),
                console_sn or "-")
    st = update_session(
        Path(args.session), created=datetime.now().isoformat(timespec="seconds"),
        array_serial=array_sn, console_serial=console_sn, devices=ident, operator=args.operator,
        water_temp_c=args.water_temp_c, water_do_mg_l=args.water_do_mg_l, preset_path=preset.path,
        preset_sha256=preset.sha256, preset_is_bundled_copy=Path(preset.path).resolve() == BUNDLED_PRESET.resolve(),
        preset_foci=[f.as_dict() for f in foci], drive_voltage=drive["voltage"], drive=drive,
        v_per_mpa=v_per_mpa, soniq=info, transmitter=tx.info, transmit_delay_us=args.transmit_delay_us,
        rho_c=rho_c_water(water_temp({"water_temp_c": args.water_temp_c})))
    if args.water_temp_c is None:
        logger.warning("CHECK: no water temperature entered; using 22 C until `depth` estimates it from the speed "
                       "of sound. A session for a report needs --water-temp-c (and --water-do-mg-l) measured.")
    ring = [math.hypot(f.x_mm, f.y_mm) for f in foci[1:]]
    logger.info("preset %s (sha256 %s...): %d foci; centre at z %.2f mm; ring %.3f mm at z %.2f mm; "
                "%d-%d elements on; %g V nominal, range %s", Path(preset.path).name, preset.sha256[:12], len(foci),
                foci[0].z_mm, float(np.mean(ring)), float(np.mean([f.z_mm for f in foci[1:]])),
                min(f.n_active for f in foci), max(f.n_active for f in foci), preset.voltage, preset.voltage_range)
    for f in foci:
        logger.info("  focus %2d: (%6.3f, %6.3f, %6.3f) mm, fit %.2f ns RMS, %d elements, fires %.2f-%.2f us",
                    f.index, f.x_mm, f.y_mm, f.z_mm, f.fit_rms_ns, f.n_active, f.d_min_us, f.d_max_us)
    logger.info("drive: %.3f V (%s)", drive["voltage"], drive["source"])
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    prepare_record(ctx, duration_us=DEFAULT_PLAN["pulse_us"], z_max_mm=60.0)
    rows = take(ctx, 1, duration_us=DEFAULT_PLAN["pulse_us"], repeats=3, label="session_check", plot=True)
    bits = sd._check_resolution(ctx.last_wf)
    update_session(Path(args.session), scope_bits=bits, seconds_per_record=median_of(rows, "record_s"))
    if not np.isfinite(bits) or bits < 12:
        logger.error("CHECK: the scope is digitizing at %.1f bits; set 14 bits in SONIQ's oscilloscope dialog "
                     "before any measurement step", bits)
    else:
        logger.info("session: OK (scope %.1f bits)", bits)


def step_depth(parts, args, step: Step):
    soniq, tx, preset, v_per_mpa, info = parts
    a = argparse.Namespace(**vars(args))
    a.apply = True
    a.depth_rough_in = True  # find where the hydrophone is before moving: --depths are from the face
    a.voltage = args.depth_voltage
    step.args = a
    sd.step_depth(soniq, tx, a, step, v_per_mpa)  # plane waves; relabels SONIQ z
    f = step.path / "depth_fit.json"
    if f.exists():
        fit = json.loads(f.read_text())
        ok = fit["residual_rms_um"] <= 100 and 1450 <= fit["sos_fit_m_s"] <= 1530
        t_est = water_temp_from_sos(fit["sos_fit_m_s"]) if 1450 <= fit["sos_fit_m_s"] <= 1530 else None
        st = update_session(Path(args.session), sos_m_s=fit["sos_fit_m_s"], depth_fit=fit, depth_ok=ok,
                            water_temp_est_c=t_est)
        if t_est is not None:
            measured = st.get("water_temp_c")
            logger.info("speed of sound %.1f m/s = pure water at %.1f C%s", fit["sos_fit_m_s"], t_est,
                        f" (measured {measured:g} C)" if measured is not None else
                        "; used for rho c until a measured temperature is entered")
            if measured is None:
                update_session(Path(args.session), rho_c=rho_c_water(t_est))
        (logger.info if ok else logger.error)("depth calibration %s", "OK" if ok else "CHECK: rerun depth")


def step_align(parts, args, step: Step):
    soniq, tx, preset, v_per_mpa, info = parts
    soniq.use_machine_coordinates()  # every step works in SONIQ's machine axes; the tilt is only checked
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    f1 = fit_foci(preset)[0]
    d = DEFAULT_PLAN["pulse_us"]
    prepare_record(ctx, duration_us=d, z_max_mm=55.0)
    here = soniq.position()
    guess = {"x": here["x"] if args.align_from_here else 0.0, "y": here["y"] if args.align_from_here else 0.0,
             "z": f1.z_mm}
    peak = find_peak(ctx, 1, guess, lateral_half=args.align_half_mm, lateral_step=0.5, z_half=12.0, z_step=1.0,
                     label="align_focus1", duration_us=d)
    soniq.move_abs(**peak)
    soniq.set_position_label("x", 0.0)
    soniq.set_position_label("y", 0.0)
    logger.info("align: focus-1 peak at SONIQ x %.3f, y %.3f, z %.2f mm; x/y relabelled 0, 0 there",
                peak["x"], peak["y"], peak["z"])
    if args.skip_tilt:
        st = session_state(Path(args.session))
        if "tilt" not in st:
            raise SystemExit("--skip-tilt needs a tilt from an earlier align of this mounting; run align without it")
        logger.info("align: tilt not re-measured (--skip-tilt); keeping this mounting's earlier result "
                    "(%+.2f deg in x, %+.2f deg in y, %s)", st["tilt"]["tilt_x_deg"], st["tilt"]["tilt_y_deg"],
                    "OK" if st.get("tilt_ok", True) else "CHECK")
        update_session(Path(args.session), focus1_peak_z_mm=peak["z"])
        step.json("align.json", {"peak_before_relabel": peak, "tilt": st["tilt"], "tilt_skipped": True})
        return
    # Tilt: foci steered onto the array axis at several depths with focus 1's elements. Each
    # one's lateral peak at its own focal depth lies on the axis, so a straight line through
    # them gives the axis direction in SONIQ's machine axes. The focus-1 peak is kept for the
    # record but not fitted: it comes from the I_PA peak search, a different estimator that sat
    # 0.25 mm off the beam centres on the bench (14 Dec) and made a straight axis look scattered.
    axis = axis_preset(preset, args.tilt_depths_mm, ctx.sos, ctx.positions)
    actx = Ctx(soniq, tx, args, axis, v_per_mpa, step)
    prepare_record(actx, duration_us=d, z_max_mm=max(args.tilt_depths_mm) + 5.0)
    pts = [(0.0, 0.0, peak["z"])]  # focus 1: x/y were just relabelled 0, 0 at its peak
    for j, z in enumerate(args.tilt_depths_mm, start=1):
        c = axis_centre(actx, j, {"x": 0.0, "y": 0.0, "z": float(z)}, args.tilt_half_mm, d, f"tilt_axis_z{z:g}")
        pts.append((c["x"], c["y"], float(z)))
    tilt = {"points_mm": np.array(pts).tolist(), "focus1_peak_fitted": False}
    P = np.array(pts[1:])
    tilt["z_span_mm"] = float(np.ptp(P[:, 2]))
    for ax, col in (("x", 0), ("y", 1)):
        slope, se, rms = _line_fit(P[:, 2], P[:, col])
        tilt[f"tilt_{ax}_deg"] = math.degrees(math.atan(slope))
        tilt[f"tilt_{ax}_se_deg"] = math.degrees(se)
        tilt[f"residual_{ax}_um"] = rms * 1e3
    ok, why = tilt_decision(tilt)
    (logger.info if ok else logger.error)(
        "tilt %s: the array axis leans %+.2f deg (+- %.2f) in x and %+.2f deg (+- %.2f) in y, from %d on-axis foci "
        "over %.0f mm of z (line residual %.0f / %.0f um rms); %s", "OK" if ok else "CHECK", tilt["tilt_x_deg"],
        tilt["tilt_x_se_deg"], tilt["tilt_y_deg"], tilt["tilt_y_se_deg"], len(P), tilt["z_span_mm"],
        tilt["residual_x_um"], tilt["residual_y_um"], why)
    soniq.move_abs(x=0.0, y=0.0, z=peak["z"])
    update_session(Path(args.session), focus1_peak_z_mm=peak["z"], tilt=tilt, tilt_ok=ok)
    step.json("align.json", {"peak_before_relabel": peak, "tilt": tilt})


def tilt_decision(tilt: dict) -> tuple[bool, str]:
    """(ok, why). No tilt correction is made: the fixture holds the array square to the stage,
    so this only catches a bad mount. OK when level within TILT_LEVEL_DEG on each axis at
    2 standard errors."""
    t = [abs(tilt[f"tilt_{a}_deg"]) for a in ("x", "y")]
    se = [tilt[f"tilt_{a}_se_deg"] for a in ("x", "y")]
    bound = max(a + 2 * e for a, e in zip(t, se))
    if bound <= TILT_LEVEL_DEG:
        return True, f"level within {bound:.2f} deg (2 standard errors), under {TILT_LEVEL_DEG:g}"
    if max(t) > TILT_LEVEL_DEG:
        return False, f"over {TILT_LEVEL_DEG:g} deg: check the array in its fixture and run align again"
    return False, (f"could be up to {bound:.2f} deg: beam centres too scattered; run align again "
                   "(more --tilt-depths-mm, or a wider span)")


def axis_centre(actx: Ctx, j: int, c: dict, half: float, d: float, label: str) -> dict:
    """x and y beam centre of steered on-axis focus ``j`` at depth c["z"], two passes."""
    c = dict(c)
    with searching(actx, j, d):
        for _ in range(2):  # the second pass centres each scan on the other axis's result
            for ax in ("x", "y"):
                offs, vals = scan_line(actx, j, ax, c, half, 0.5, label, d)
                c[ax] += beam_centre(offs, vals)
    logger.info("%s: beam centre at x %+.3f, y %+.3f mm (z %g)", label, c["x"], c["y"], c["z"])
    return c


def beam_centre(offs, vals) -> float:
    """Centre of a beam profile: a Gaussian (parabola in log I) fitted to the points above half
    the maximum. Uses the whole main lobe, so it is steadier than the top three points of a
    broad beam; falls back to the largest point if fewer than three are above half."""
    offs, vals = np.asarray(offs, float), np.asarray(vals, float)
    top = np.isfinite(vals) & (vals >= 0.5 * np.nanmax(vals))
    if top.sum() < 3:
        return float(offs[np.nanargmax(vals)])
    a, b, _ = np.polyfit(offs[top], np.log(vals[top]), 2)
    c = -b / (2 * a) if a < 0 else float(offs[np.nanargmax(vals)])
    return float(np.clip(c, offs[top].min(), offs[top].max()))


def _line_fit(z, v) -> tuple[float, float, float]:
    """Slope of v against z, its standard error (nan with only two points) and the rms residual."""
    z, v = np.asarray(z, float), np.asarray(v, float)
    A = np.vstack([z, np.ones_like(z)]).T
    (m, c), *_ = np.linalg.lstsq(A, v, rcond=None)
    r = v - (m * z + c)
    dof = z.size - 2
    se = math.sqrt(float(r @ r) / dof / float(np.sum((z - z.mean()) ** 2))) if dof > 0 else float("nan")
    return float(m), se, float(np.sqrt(np.mean(r ** 2)))


def check_tilt(step: str, st: dict) -> None:
    """Later steps repeat align's tilt flag, so a bad mount is not missed."""
    if step in ("session", "depth", "align") or st.get("tilt_ok", True):
        return
    t = st.get("tilt") or {}
    logger.error("CHECK: align flagged the array tilt (%+.2f deg in x, %+.2f deg in y); check the array in its "
                 "fixture and run align again", t.get("tilt_x_deg", float("nan")), t.get("tilt_y_deg", float("nan")))


def step_pulse(parts, args, step: Step):
    """Pulse length (Q14-5): the hydrophone sees at most 500 us; the clinical pulse
    is the preset's (50 ms). At the focus-1 peak, for each of --pulse-lengths-us:
    the clean-window body intensity at the end of the pulse, and the pulse
    intensity integral (PII) from the mean of the records. A steady pulse gives
    PII = I_body x (D - shortfall), a straight line in D; its slope and
    intercept give the body intensity and the shortfall, and the mean intensity
    over the clinical pulse is I_body x (1 - shortfall / clinical length). On
    the longest pulse, I_PA through the pulse (emission window, pickup
    subtracted; `pickup` says how many records that needs) shows any drift.
    """
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = session_state(Path(args.session))
    soniq.move_abs(x=0.0, y=0.0, z=float(st.get("focus1_peak_z_mm", fit_foci(preset)[0].z_mm)))
    ctx.set_averages(args.averages)
    summary = []
    for d in args.pulse_lengths_us:
        prepare_record(ctx, duration_us=d, z_max_mm=40.0)
        rows = take(ctx, 1, duration_us=d, repeats=args.pulse_repeats, label=f"pulse_{d:g}us", plot=True)
        # The mean of the records (each already averaged by SONIQ) lowers the pickup further; the
        # records are lined up on the sound first, or the trigger jitter cancels part of it.
        recs = aligned_records(step.records[-args.pulse_repeats:], step.meta[-args.pulse_repeats:])
        mean_wf = replace(ctx.last_wf, volts=np.mean(recs, axis=0), soniq_params={})
        timing = ShotTiming(**step.meta[-1]["timing"])
        mrow, arrays, mres = _analyze(ctx, mean_wf, timing, {"label": f"pulse_{d:g}us_mean"})
        s = {"duration_us": timing.duration_us, "isppa_w_cm2": median_of(rows, "isppa_w_cm2"),
             "isppa_em_w_cm2": median_of(rows, "isppa_em_w_cm2"), "pnp_mpa": median_of(rows, "pnp_mpa"),
             "effective_pulse_us": mrow["effective_pulse_us"], "shortfall_us": mrow["ringup_shortfall_us"],
             "pii_w_cm2_us": mrow["effective_pulse_us"] * mrow["isppa_w_cm2"],
             "records_averaged": args.pulse_repeats * ctx.averages}
        summary.append(s)
        last = (timing, arrays)
    ref = summary[-1]
    for s in summary:
        s["isppa_vs_longest_pct"] = 100 * (s["isppa_w_cm2"] / ref["isppa_w_cm2"] - 1)
        s["em_vs_clean_pct"] = 100 * (s["isppa_em_w_cm2"] / s["isppa_w_cm2"] - 1)
    # Pulses shorter than --pulse-steady-min-us do not reach the steady body (bench 11 Dec: 20 us,
    # 8 cycles, read 37 % low); they are reported, not judged or fitted.
    steady = [s for s in summary if s["duration_us"] >= args.pulse_steady_min_us]
    fit = pulse_length_fit([s["duration_us"] for s in steady], [s["pii_w_cm2_us"] for s in steady],
                           clinical_us=preset.pulse_length_us)
    for s in summary:
        s["pii_residual_pct"] = float("nan")
    for s, res in zip(steady, fit["residual_pct"]):
        s["pii_residual_pct"] = res
    for s in summary:
        logger.info("  %6g us: body ISPPA %.4g W/cm2 (%+.1f %% vs %g us), emission-window %+.1f %%, PII %.4g "
                    "W/cm2 us (%+.2f %% off the line)", s["duration_us"], s["isppa_w_cm2"],
                    s["isppa_vs_longest_pct"], ref["duration_us"], s["em_vs_clean_pct"], s["pii_w_cm2_us"],
                    s["pii_residual_pct"])
    # Drift through the longest pulse, from the mean record's emission window.
    timing, arrays = last
    t_env, i_env = intensity_envelope(arrays["t_us"], arrays["p_filt_mpa"], timing,
                                      frequency_kHz=preset.frequency_khz, rho_c=ctx.rho_c,
                                      start_margin_us=ctx.start_margin_us, end_margin_us=args.clean_end_margin_us)
    drift = drift_fit(t_env, i_env)
    n_avg = ref["records_averaged"]
    need = st.get("pickup_records_needed_wide")
    env_ok = bool(st.get("pickup_ok")) and need is not None and n_avg >= need
    span_ms = drift.get("span_us", 0.0) / 1000.0
    change = drift["drift_pct_per_ms"] * span_ms
    drift_seen = bool(np.isfinite(change) and abs(change) > args.pulse_drift_limit_pct
                      and abs(drift["drift_pct_per_ms"]) > 2 * drift["drift_se_pct_per_ms"])
    if not env_ok:
        logger.warning("CHECK: the drift reading uses the emission window with %d records averaged; `pickup` %s",
                       n_avg, f"needs {need}" if need is not None else "has not shown the emission window can be read")
    # What the hydrophone can say about the clinical pulse: a straight-line drift anywhere in the
    # 95 % range would move the mean over it by up to this much. It cannot see further.
    slope_95 = abs(drift["drift_pct_per_ms"]) + 2 * drift["drift_se_pct_per_ms"]
    drift["clinical_mean_bound_pct"] = slope_95 * preset.pulse_length_us / 2000.0
    (logger.warning if drift_seen else logger.info)(
        "pulse drift through the %g us pulse: %+.2f %% per ms (+- %.2f), %+.2f %% over the %.0f us measured. "
        "Over the clinical %g ms pulse a straight-line drift in that range could move the mean I_PA by up to %.0f %%: "
        "the hydrophone cannot bound drift over the clinical pulse; the balance (clinical pulse) does",
        ref["duration_us"], drift["drift_pct_per_ms"], drift["drift_se_pct_per_ms"], change,
        drift.get("span_us", 0.0), preset.pulse_length_us / 1000.0, drift["clinical_mean_bound_pct"])
    ok_i = all(abs(s["isppa_vs_longest_pct"]) <= 3 for s in steady)
    ok_line = len(steady) >= 3 and all(abs(r) <= 2 for r in fit["residual_pct"])
    logger.info("pulse fit: body I_PA %.4g W/cm2, shortfall %.2f us; over the clinical %g us pulse the mean I_PA "
                "is %.4f x the body (%.4g W/cm2), if the pulse stays steady", fit["body_ipa_w_cm2"],
                fit["shortfall_us"], fit["clinical_us"], fit["clinical_ipa_factor"], fit["clinical_ipa_w_cm2"])
    freq = working_frequency(step)
    ok = ok_i and ok_line and not drift_seen
    (logger.info if ok else logger.error)(
        "pulse-length check %s (lengths from %g us): body intensity within 3 %% across lengths: %s; PII on a straight line within 2 %% "
        "(3+ lengths): %s; no drift over %g %% through the longest pulse: %s", "OK" if ok else "CHECK",
        args.pulse_steady_min_us, ok_i,
        ok_line, args.pulse_drift_limit_pct, not drift_seen)
    f_ok = 360 <= freq["frequency_khz"] <= 440
    (logger.info if f_ok else logger.error)("acoustic working frequency %.2f kHz over %d cycles (360-440 kHz)",
                                            freq["frequency_khz"], freq["cycles"])
    write_csv(step.path / "pulse.csv", summary)
    write_csv(step.path / "envelope.csv", [{"t_us": a, "ipa_w_cm2": b} for a, b in zip(t_env, i_env)])
    update_session(Path(args.session), pulse_check=summary, pulse_check_ok=bool(ok), pulse_fit=fit,
                   pulse_drift=drift, shortfall_us=fit["shortfall_us"], frequency=freq)
    step.json("pulse_check.json", {"summary": summary, "fit": fit, "drift": drift, "envelope_trusted": env_ok,
                                   "frequency": freq})


def working_frequency(step: Step) -> dict:
    """Zero-crossing frequency over the steady body of the longest-pulse records
    (the acoustic working frequency of IEC 61689)."""
    longest = max(m["timing"]["duration_us"] for m in step.meta)
    est, cycles = [], 0
    for v, m in zip(step.records, step.meta):
        if m["timing"]["duration_us"] != longest:
            continue
        t = m["t_first_us"] + np.arange(len(v)) * m["dt_us"]
        tm = m["timing"]
        w = (t >= tm["last_arrival_us"] + 5.0) & (t <= tm["first_arrival_us"] + tm["duration_us"] - 3.0)
        x = bandpass(np.asarray(v, float) - np.nanmean(v), m["dt_us"], (0.2, 0.8))[w]
        tt = t[w]
        s = np.signbit(x)
        idx = np.flatnonzero(s[1:] != s[:-1])
        if idx.size < 41:
            continue
        tz = tt[idx] - x[idx] * (tt[idx + 1] - tt[idx]) / (x[idx + 1] - x[idx])
        cycles = (idx.size - 1) / 2.0
        est.append(cycles / (tz[-1] - tz[0]) * 1000.0)
    if not est:
        return {"frequency_khz": float("nan"), "cycles": 0, "n_records": 0}
    return {"frequency_khz": float(np.median(est)), "spread_khz": float(np.ptp(est)), "cycles": int(cycles),
            "n_records": len(est)}


def aligned_records(recs, meta, max_shift: int = 20) -> list[np.ndarray]:
    """The records shifted onto the first one by the sound's arrival, cut to the shortest.
    The trigger jitters by about 150 ns rms on the bench (11 Dec, 22 deg at 400 kHz), so a
    plain mean of records cancels part of the sound (I_PA about 13 % low with 4 records)."""
    n_s = min(len(v) for v in recs)
    tm = meta[0]["timing"]
    t = meta[0]["t_first_us"] + np.arange(n_s) * meta[0]["dt_us"]
    w = (t >= tm["first_arrival_us"] - 2.0) & (t <= tm["last_arrival_us"] + tm["duration_us"] + 5.0)
    ref = np.asarray(recs[0][:n_s], float)
    out = []
    for r in recs:
        r = np.asarray(r[:n_s], float)
        out.append(shift_trace(r, estimate_lag_samples(r[w], ref[w], max_shift=max_shift)))
    return out


def record_lags_ns(step: Step, n: int) -> np.ndarray:
    """Trigger jitter: lag of each of the last n kept records against the first, over the arrival."""
    recs, meta = step.records[-n:], step.meta[-n:]
    tm = meta[0]["timing"]
    t = meta[0]["t_first_us"] + np.arange(len(recs[0])) * meta[0]["dt_us"]
    w = (t >= tm["first_arrival_us"] - 2.0) & (t <= tm["last_arrival_us"] + tm["duration_us"] + 5.0)
    return np.array([estimate_lag_samples(np.asarray(r)[w], np.asarray(recs[0])[w], max_shift=20)
                     * meta[0]["dt_us"] * 1e3 for r in recs])


def step_acq(parts, args, step: Step):
    """SONIQ's averaging (N triggers per DigitizeWaveform, N pulses per fire) must
    read the same as single records, catch every pulse, and leave the scope at
    full resolution. Also measures the trigger jitter and the time per record."""
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = ctx.state
    d = DEFAULT_PLAN["pulse_us"]
    soniq.move_abs(x=0.0, y=0.0, z=float(st.get("focus1_peak_z_mm", fit_foci(preset)[0].z_mm)))
    prepare_record(ctx, duration_us=d, z_max_mm=40.0)
    ns = args.acq_singles
    singles = take(ctx, 1, duration_us=d, repeats=ns, label="acq_single", plot=True)
    lags = record_lags_ns(step, ns)
    ref = {"ipa": median_of(singles, "ipa_w_cm2"), "pnp": median_of(singles, "pnp_mpa"),
           "record_s": median_of(singles, "record_s"), "fires": median_of(singles, "fires")}
    jitter = float(np.std(lags, ddof=1))
    logger.info("acq: %d single records, %.2f s each; I_PA %.4g W/cm2, PNP %.4g MPa; trigger jitter %.2f ns rms "
                "(%.3f deg at %g kHz)", ns, ref["record_s"], ref["ipa"], ref["pnp"], jitter,
                jitter * 1e-3 * ctx.frequency_khz * 360 / 1000, ctx.frequency_khz)
    table, ok = [], True
    for n in args.acq_averages:
        ctx.set_averages(n, gated=False)
        rows = take(ctx, 1, duration_us=d, repeats=args.acq_records, label=f"acq_avg{n}", plot=True)
        r = {"mode": "focus", "averages": n, "interval_ms": args.shot_interval_ms,
             "record_s": median_of(rows, "record_s"), "fires_per_record": median_of(rows, "fires"),
             "ipa_diff_pct": 100 * (median_of(rows, "ipa_w_cm2") / ref["ipa"] - 1),
             "pnp_diff_pct": 100 * (median_of(rows, "pnp_mpa") / ref["pnp"] - 1)}
        r["ok"] = bool(abs(r["ipa_diff_pct"]) <= 2 and abs(r["pnp_diff_pct"]) <= 2
                       and r["fires_per_record"] <= ref["fires"])
        table.append(r)
    ctx.set_averages(1, gated=False)
    after = take(ctx, 1, duration_us=d, repeats=2, label="acq_single_after", keep=False)
    bits = sd._check_resolution(ctx.last_wf)
    if not args.acq_skip_train:
        prepare_record(ctx, duration_us=d, z_max_mm=40.0, train=True)
        tr1 = take_train(ctx, duration_us=d, repeats=args.acq_records, label="acq_train_single", keep=False)
        ctx.set_averages(args.averages, gated=False)
        trn = take_train(ctx, duration_us=d, repeats=2, label=f"acq_train_avg{args.averages}", keep=False)
        ctx.set_averages(1, gated=False)
        top = max(median_of([q for q in tr1 if q["focus"] == f], "ipa_w_cm2") for f in range(1, preset.n_foci + 1))
        diffs = []
        for f in range(1, preset.n_foci + 1):
            a1 = median_of([q for q in tr1 if q["focus"] == f], "ipa_w_cm2")
            an = median_of([q for q in trn if q["focus"] == f], "ipa_w_cm2")
            if a1 >= 0.25 * top:
                diffs.append(100 * (an / a1 - 1))
        r = {"mode": "train", "averages": args.averages, "interval_ms": args.train_repeat_ms,
             "record_s": median_of(trn, "record_s"), "fires_per_record": median_of(trn, "fires"),
             "ipa_diff_pct": float(max(diffs, key=abs)) if diffs else float("nan"), "pnp_diff_pct": float("nan"),
             "foci_judged": len(diffs)}
        r["ok"] = bool(diffs and abs(r["ipa_diff_pct"]) <= 3 and r["fires_per_record"] <= median_of(tr1, "fires"))
        table.append(r)
    for r in table:
        (logger.info if r["ok"] else logger.error)(
            "acq %s: %s x%d (%g ms apart): %.2f s per record, %.1f fires per record, I_PA %+.2f %%, PNP %+.2f %% "
            "vs single records", "OK" if r["ok"] else "CHECK", r["mode"], r["averages"], r["interval_ms"],
            r["record_s"], r["fires_per_record"], r["ipa_diff_pct"], r["pnp_diff_pct"])
        if r["fires_per_record"] > ref["fires"]:
            logger.error("CHECK: SONIQ needed more fires per averaged record than per single record: it is "
                         "missing pulses at this spacing; raise --shot-interval-ms / --train-repeat-ms and run "
                         "acq again")
    bits_ok = np.isfinite(bits) and bits >= 12
    if not bits_ok:
        logger.error("CHECK: after the averaging settings the scope digitizes at %.1f bits: SONIQ's averaging "
                     "write resets the resolution; set 14 bits by hand and keep --averages 1", bits)
    corr = jitter > args.jitter_limit_ns
    if corr:
        logger.warning("CHECK: trigger jitter %.1f ns rms is above %g ns: pass --soniq-correlation so SONIQ lines "
                       "records up before averaging", jitter, args.jitter_limit_ns)
    focus_ok = all(r["ok"] for r in table if r["mode"] == "focus") and bits_ok
    train_rows = [r for r in table if r["mode"] == "train"]
    write_csv(step.path / "acq.csv", table)
    step.json("acq.json", {"singles": ref, "jitter_ns_rms": jitter, "lags_ns": lags.tolist(), "table": table,
                           "bits_after": bits})
    sec = {r["averages"]: r["record_s"] for r in table if r["mode"] == "focus"}
    update_session(Path(args.session), acq_ok=bool(focus_ok and (not train_rows or train_rows[0]["ok"])),
                   acq_focus_ok=bool(focus_ok), acq_train_ok=bool(train_rows and train_rows[0]["ok"]),
                   jitter_ns_rms=jitter, seconds_per_record=ref["record_s"],
                   seconds_per_train_record=train_rows[0]["record_s"] if train_rows else None,
                   seconds_per_record_by_averages=sec)
    logger.info("acq %s", "OK: --averages may be used" if focus_ok else "FAILED: use --averages 1")


def step_rfcheck(parts, args, step: Step):
    """Transmit pickup without an absorber, in two parts. (Whether averaging lowers the
    pickup is the `pickup` step's job.)

    1. Settle: far from the array with a short pulse there is a long stretch
       after the last switching edge and before the sound arrives. How long
       the pickup takes to die away there sets the clean window's start
       margin (kept in the session for every later step).
    2. Short windows: on axis for foci 1 and 2 from 11 mm to the focus,
       the first and the last whole cycle of the clean window must each read
       the same I_PA and PNP as the whole window, wherever it holds 3 cycles
       or more; so a 1-3 cycle window nearer the array can be trusted. The
       emission-window reading (pickup power subtracted) is listed next to
       it as a comparison.
    """
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    foci = {f.index: f for f in fit_foci(preset)}
    per = 1000.0 / preset.frequency_khz
    far = {"x": foci[1].x_mm, "y": foci[1].y_mm, "z": float(args.rf_far_z)}

    def records(k, d, n, label):
        timing = shot_timing(ctx, k, (soniq.position()["x"], soniq.position()["y"], soniq.position()["z"]), d)
        ctx.load(k, d)
        win = [(timing.first_arrival_us - 2.0, timing.last_arrival_us + timing.duration_us + 5.0)]
        out = []
        for r in range(n):
            wf, cap = capture_ranged(ctx, win)
            row, arrays, res = _analyze(ctx, wf, timing, {"label": label, "focus": k, "repeat": r})
            step.add_shot(wf, {"label": label, "focus": k, "repeat": r, "position": soniq.position(),
                               "timing": timing.__dict__, "capture": cap, "dt_us": wf.dt_us,
                               "t_first_us": float(wf.time_from_trigger_us()[0] - args.transmit_delay_us)})
            out.append((row, arrays, res))
            if r == 0:
                plot_shot(arrays, res, step.path / f"{label}.png", title=label)
        ctx.soniq.idle()
        return timing, out

    # 1. Settle after the last switching edge.
    ctx.set_averages(1, gated=False)
    soniq.move_abs(**far)
    d_short = args.rf_short_us
    d = DEFAULT_PLAN["pulse_us"]
    prepare_record(ctx, duration_us=d_short, z_max_mm=far["z"] + 3.0)
    tm, recs = records(1, d_short, args.rf_records, "rf_settle")
    settles = []
    for row, a, res in recs:
        settles.append(switching_settle_us(a["t_us"], a["p_filt_mpa"], last_switch_us=tm.duration_us + tm.max_delay_us,
                                           until_us=tm.first_arrival_us - 5.0, frequency_kHz=preset.frequency_khz))
    settles = np.array(settles, float)
    settle_ok = bool(np.isfinite(settles).all())
    settle = float(np.nanmax(settles)) if np.isfinite(settles).any() else float("nan")
    margin = max(0.5, math.ceil((settle + 0.25) * 4) / 4) if settle_ok else CLEAN_START_MARGIN_US
    (logger.info if settle_ok else logger.error)(
        "rfcheck settle: the pickup dies away %.2f us (median) to %.2f us (largest) after the last edge; "
        "clean-window start margin %.2f us%s", float(np.nanmedian(settles)) if settle_ok else float("nan"),
        settle, margin, "" if settle_ok else " (NOT measured: some records did not settle before the sound)")
    ctx.state = update_session(Path(args.session), clean_start_margin_us=margin, switching_settle_us=settle)

    # 2. Short clean windows on axis.
    ctx.set_averages(args.averages)
    table = []
    for z in args.rf_depths:
        for k in args.rf_foci:
            soniq.move_abs(x=foci[k].x_mm, y=foci[k].y_mm, z=float(z))
            prepare_record(ctx, duration_us=d, z_max_mm=float(z) + 3.0)
            tm, ((row, a, res),) = records(k, d, 1, f"rf_z{z:g}_f{k:02d}")
            r = {"z_mm": z, "focus": k, "clean_cycles": round(res.window_cycles, 2), "ipa_clean": row["ipa_w_cm2"],
                 "pnp_clean": row["pnp_mpa"], "ipa_emission": row.get("isppa_em_w_cm2"),
                 "noise_inband_kpa_rms": res.noise_inband_kpa_rms}
            if res.window_us and res.window_cycles >= 1:
                lo, hi = res.window_us
                tt, pf = a["t_us"], a["p_filt_mpa"]

                def pnp_f(w, key):  # on the filtered record: this tests the window, not one peak's noise
                    try:
                        return float(windowed_pnp(tt, pf, w, frequency_kHz=preset.frequency_khz)[key])
                    except ValueError:
                        return float("nan")
                pnp_whole = pnp_f((lo, hi), "median")
                for tag, w in (("first", (lo, lo + per)), ("last", (hi - per, hi))):
                    m = (tt >= w[0]) & (tt < w[1])
                    r[f"ipa_{tag}"] = float(np.mean(pf[m] ** 2)) * 1e12 / ctx.rho_c / 1e4
                    r[f"pnp_{tag}"] = pnp_f(w, "pnp")  # one cycle holds one trough
                    if res.window_cycles >= 3:
                        r[f"ipa_{tag}_pct"] = 100 * (r[f"ipa_{tag}"] / r["ipa_clean"] - 1)
                        r[f"pnp_{tag}_pct"] = 100 * (r[f"pnp_{tag}"] / pnp_whole - 1)
            if np.isfinite(r["ipa_clean"]) and r["ipa_emission"] is not None:
                r["emission_vs_clean_pct"] = 100 * (r["ipa_emission"] / r["ipa_clean"] - 1)
            table.append(r)
            logger.info("rfcheck z %5.1f mm focus %2d: %.1f clean cycles, I_PA %.4g W/cm2; one cycle "
                        "first %s / %s, last %s / %s (I_PA / PNP); emission window %s", z, k, r["clean_cycles"],
                        r["ipa_clean"], *(f"{r[c]:+.1f} %" if c in r else "-" for c in
                                          ("ipa_first_pct", "pnp_first_pct", "ipa_last_pct", "pnp_last_pct",
                                           "emission_vs_clean_pct")))
    judged = [r for r in table if "ipa_first_pct" in r]
    within = all(abs(r[c]) <= 2 for r in judged for c in
                 ("ipa_first_pct", "ipa_last_pct", "pnp_first_pct", "pnp_last_pct") if np.isfinite(r[c]))
    short = [r for r in table if r["clean_cycles"] < 1]
    ok = settle_ok and within and len({r["z_mm"] for r in judged}) >= 3
    em = [r["emission_vs_clean_pct"] for r in table if np.isfinite(r.get("emission_vs_clean_pct", np.nan))]
    emission_ok = bool(ok and len(em) >= 3 and max(abs(x) for x in em) <= 3)
    (logger.info if emission_ok else logger.warning)(
        "rfcheck emission window vs clean window: %s; %s", ", ".join(f"{x:+.1f} %" for x in em),
        "within 3 %" if emission_ok else "NOT within 3 % (pickup and hydrophone echo; `pickup` measures it)")
    write_csv(step.path / "rfcheck.csv", table)
    if short:
        logger.warning("rfcheck: under one clean cycle at %s with a %.2f us start margin: the emission-window "
                       "reading stands in there",
                       ", ".join(f"z {r['z_mm']:g} focus {r['focus']}" for r in short), margin)
    (logger.info if ok else logger.error)(
        "rfcheck %s: settle measured %s; one cycle within 2 %% of the whole window at %d point(s) (3+ cycles): %s",
        "OK" if ok else "FAILED", settle_ok, len(judged), within)
    update_session(Path(args.session), rfcheck_ok=bool(ok), emission_ok=emission_ok)


def _parse_band(s: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in s.split("-"))
    return lo, hi


def step_pickup(parts, args, step: Step):
    """Does averaging and band-pass filtering take the switching pickup out of the
    emission window? Deep on axis, where the clean window after switching stops
    is long, the steady body read while elements still switch must match the
    clean window of the same record, in I_PA and in the per-cycle peaks.

    At each depth: ``--pk-records`` single records of focus 1 at the working
    pulse. Offline, records are averaged in disjoint groups of n = 1, 2, 4 ...
    (as SONIQ's averaging would) and each group mean is band-passed with each
    of ``--pk-bands``. Per group: emission-window I_PA raw and with the
    pickup's mean square (measured before the sound arrives) subtracted, the
    same over the last 10 cycles before switching stops, and the median PNP
    and PPP; each against the clean window. The step reports, per band, the
    fewest records averaged for which every group at every depth reads within
    ``--pk-tolerance-pct`` of the clean window.
    """
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    focus1 = fit_foci(preset)[0]
    d = args.pk_pulse_us
    bands = [_parse_band(b) for b in args.pk_bands]
    wide = bands[0]
    ctx.set_averages(1, gated=False)
    R = args.pk_records
    ns = [n for n in (2 ** i for i in range(12)) if n <= R]
    table, noise_rows = [], []
    for z in args.pk_depths:
        soniq.move_abs(x=focus1.x_mm, y=focus1.y_mm, z=float(z))
        prepare_record(ctx, duration_us=d, z_max_mm=float(z) + 3.0)
        take(ctx, 1, duration_us=d, repeats=R, label=f"pk_z{z:g}", plot=True)
        meta = step.meta[-R:]
        recs = aligned_records(step.records[-R:], meta)  # lined up on the sound (trigger jitter)
        timing = ShotTiming(**meta[0]["timing"])
        n_s = min(len(v) for v in recs)
        t = meta[0]["t_first_us"] + np.arange(n_s) * meta[0]["dt_us"]
        pre = t < -PRE_EMISSION_GUARD_US
        p = np.array([(np.asarray(v[:n_s], float) - np.mean(v[:n_s][pre])) / v_per_mpa for v in recs])
        # Noise vs averages: while elements switch and before the sound arrives the record holds only
        # the pickup. Not repeated pulse to pulse, its rms in the mean of n records falls as 1/sqrt(n).
        quiet = (t > timing.max_delay_us + 1.0) & (t < timing.first_arrival_us - 2.0)
        gain = averaging_gain([bandpass(r, meta[0]["dt_us"], wide) for r in p], quiet) if quiet.sum() > 10 else []
        if gain:
            ratio, ideal = gain[-1][1] / gain[0][1], 1.0 / math.sqrt(gain[-1][0])
            noise_rows.append({"z_mm": z, "ratio": ratio, "ideal": ideal, "random": bool(ratio <= 1.5 * ideal),
                               **{f"kpa_rms_{k}": v * 1e3 for k, v in gain}})
            logger.info("pickup z %4.1f mm noise while switching, no sound (%.1f-%.1f us): %s; mean of %d records "
                        "%.2f x one record (%.2f if not repeated pulse to pulse): %s", z, t[quiet][0], t[quiet][-1],
                        ", ".join(f"{k}: {v * 1e3:.2f} kPa" for k, v in gain), gain[-1][0], ratio, ideal,
                        "not repeated, averaging lowers it" if noise_rows[-1]["random"] else
                        "PARTLY REPEATED, averaging leaves a floor")
        for band in bands:
            for n in ns:
                groups = [emission_vs_clean(t, p[g * n:(g + 1) * n].mean(axis=0), timing,
                                            frequency_kHz=preset.frequency_khz, rho_c=ctx.rho_c, band_mhz=band,
                                            start_margin_us=ctx.start_margin_us,
                                            end_margin_us=args.clean_end_margin_us)
                          for g in range(min(R // n, args.pk_max_groups))]
                row = {"z_mm": z, "band_mhz": groups[0]["band_mhz"], "records_averaged": n, "groups": len(groups),
                       "clean_cycles": groups[0]["clean_cycles"], "em_cycles": groups[0]["em_cycles"]}
                for k in ("ipa_clean", "pnp_clean", "ppp_clean", "noise_kpa_rms"):
                    row[k] = float(np.mean([g[k] for g in groups]))
                for k in ("ipa_em_raw_pct", "ipa_em_sub_pct", "ipa_em_late_sub_pct", "pnp_em_pct", "ppp_em_pct"):
                    v = np.array([g.get(k, np.nan) for g in groups], float)
                    row[k] = float(np.mean(v))
                    row[k.replace("_pct", "_worst_pct")] = float(v[np.nanargmax(np.abs(v))]) if np.isfinite(v).any() \
                        else float("nan")
                table.append(row)
        here = [q for q in table if q["z_mm"] == z]
        ref = here[len(ns) - 1]["ipa_clean"]  # the reporting band, most records averaged
        for r in here:  # what a band leaves out of the clean-window intensity (harmonics)
            r["ipa_clean_vs_wide_pct"] = 100 * (r["ipa_clean"] / ref - 1)
        for r in (q for q in table if q["z_mm"] == z):
            logger.info("pickup z %4.1f mm, %-9s band, mean of %2d (%d groups): emission vs clean I_PA raw %+6.1f %%, "
                        "noise subtracted %+6.1f %% (worst %+6.1f), last 10 cycles %+6.1f %%; PNP %+5.1f %% (worst "
                        "%+5.1f), PPP %+5.1f %%; pickup %.1f kPa rms", z, r["band_mhz"], r["records_averaged"],
                        r["groups"], r["ipa_em_raw_pct"], r["ipa_em_sub_pct"], r["ipa_em_sub_worst_pct"],
                        r["ipa_em_late_sub_pct"], r["pnp_em_pct"], r["pnp_em_worst_pct"], r["ppp_em_pct"],
                        r["noise_kpa_rms"])
    tol = args.pk_tolerance_pct
    needed = {}
    for band in {r["band_mhz"] for r in table}:
        for n in ns:
            rows = [r for r in table if r["band_mhz"] == band and r["records_averaged"] == n]
            worst = [abs(r[k]) for r in rows for k in ("ipa_em_sub_worst_pct", "pnp_em_worst_pct", "ppp_em_worst_pct")]
            if rows and all(np.isfinite(worst)) and max(worst) <= tol:
                needed[band] = n
                break
    wide_key = f"{wide[0]:g}-{wide[1]:g}"
    ok = wide_key in needed
    for band in sorted({r["band_mhz"] for r in table}):
        (logger.info if band in needed else logger.warning)(
            "pickup %s band: %s", band, f"emission window within {tol:g} % of the clean window (I_PA noise "
            f"subtracted, PNP, PPP) with {needed[band]} record(s) averaged" if band in needed else
            f"NOT within {tol:g} % with up to {R} records averaged")
    # The emission-window reading's uncertainty: the largest emission vs clean difference in the
    # reporting band with the most records averaged (pickup left after averaging, and the
    # hydrophone-array echo, whose sign changes every ~1.85 mm of depth).
    spread = max((abs(r[k]) for r in table if r["band_mhz"] == wide_key and r["records_averaged"] == ns[-1]
                  for k in ("ipa_em_sub_pct", "pnp_em_pct")), default=float("nan"))
    (logger.info if ok else logger.warning)(
        "pickup %s: %s; points with under one clean cycle (the 11 mm plane) read the emission window, which is "
        "within %.1f %% of the clean window here (I_PA, PNP; %d records averaged)", "OK" if ok else "CHECK",
        f"the reporting band ({wide_key} MHz) needs {needed[wide_key]} record(s) averaged to read the emission "
        "window" if ok else f"averaging does not bring the emission window within {tol:g} % in the reporting band",
        spread, ns[-1])
    noise_random = bool(noise_rows) and all(r["random"] for r in noise_rows)
    if not noise_random:
        logger.warning("pickup: %s", "part of the pickup repeats pulse to pulse; averaging leaves a floor in the "
                       "emission-window readings" if noise_rows else
                       "no stretch before the sound to test averaging on")
    write_csv(step.path / "pickup.csv", table)
    write_csv(step.path / "pickup_noise.csv", noise_rows)
    step.json("pickup.json", {"table": table, "records_needed": needed, "tolerance_pct": tol, "noise": noise_rows})
    _plot_pickup(table, step.path / "pickup.png")
    update_session(Path(args.session), pickup_ok=bool(ok), pickup_records_needed=needed,
                   pickup_records_needed_wide=needed.get(wide_key), noise_random=noise_random,
                   noise_avg_ratio=max((r["ratio"] for r in noise_rows), default=float("nan")),
                   noise_avg_records=R, emission_window_spread_pct=spread)


def _plot_pickup(table: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bands = sorted({r["band_mhz"] for r in table})
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True, sharex=True)
    for ax, key, name in zip(axs, ("ipa_em_raw_pct", "ipa_em_sub_worst_pct", "pnp_em_worst_pct"),
                             ("I_PA raw (mean of groups)", "I_PA pickup subtracted (worst group)",
                              "PNP (worst group)")):
        for i, band in enumerate(bands):
            zs = sorted({r["z_mm"] for r in table})
            for j, z in enumerate(zs):
                rows = sorted((r for r in table if r["band_mhz"] == band and r["z_mm"] == z),
                              key=lambda r: r["records_averaged"])
                ax.plot([r["records_averaged"] for r in rows], [r[key] for r in rows], "o-",
                        color=f"C{i}", alpha=0.35 + 0.65 * (j + 1) / len(zs), label=f"{band} MHz, z {z:g}")
        ax.axhspan(-2, 2, color="0.9")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("records averaged")
        ax.set_ylabel("emission window vs clean window (%)")
        ax.set_title(name)
    axs[0].legend(fontsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def step_train(parts, args, step: Step):
    """Train firing must give the same per-focus values as single-focus firing,
    with each pulse in its expected slot: compare both at two points."""
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = session_state(Path(args.session))
    foci = fit_foci(preset)
    zp = float(st.get("focus1_peak_z_mm", foci[0].z_mm))
    d = DEFAULT_PLAN["pulse_us"]
    # On axis and at two opposite ring foci at the focal depth (each focus strongest somewhere,
    # so a wrong firing order shows), and on axis 15 mm deeper, where the beams of all
    # foci overlap within a few dB and every focus is judged.
    ctx.set_averages(args.averages)
    opp = min(foci[1:], key=lambda f: math.dist((f.x_mm, f.y_mm), (-foci[1].x_mm, -foci[1].y_mm)))
    points = [{"x": 0.0, "y": 0.0, "z": zp}, {"x": foci[1].x_mm, "y": foci[1].y_mm, "z": zp},
              {"x": opp.x_mm, "y": opp.y_mm, "z": zp}, {"x": 0.0, "y": 0.0, "z": zp + 15.0}]
    table, ok = [], True
    for i, p in enumerate(points):
        soniq.move_abs(**p)
        prepare_record(ctx, duration_us=d, z_max_mm=p["z"] + 5, train=True)
        tr = take_train(ctx, duration_us=d, repeats=args.train_repeats, label=f"train_p{i}", plot=True)
        prepare_record(ctx, duration_us=d, z_max_mm=p["z"] + 5)
        for f in foci:
            fo = take(ctx, f.index, duration_us=d, repeats=args.train_repeats, label=f"focus_p{i}_f{f.index:02d}",
                      keep=False)
            trk = [r for r in tr if r["focus"] == f.index]
            row = {"point": i, **p, "focus": f.index, "ipa_focus": median_of(fo, "ipa_w_cm2"),
                   "ipa_train": median_of(trk, "ipa_w_cm2"), "pnp_focus": median_of(fo, "pnp_mpa"),
                   "pnp_train": median_of(trk, "pnp_mpa"), "pickup_slot_error_us": median_of(trk, "pickup_slot_error_us")}
            row["ipa_diff_pct"] = 100 * (row["ipa_train"] / row["ipa_focus"] - 1)
            row["pnp_diff_pct"] = 100 * (row["pnp_train"] / row["pnp_focus"] - 1)
            table.append(row)
        here = [r for r in table if r["point"] == i]
        a_f = max(here, key=lambda r: r["ipa_focus"])["focus"]
        a_t = max(here, key=lambda r: r["ipa_train"])["focus"]
        if a_f != a_t:
            ok = False
            logger.error("CHECK: at point %d the strongest focus is %d single-fired but %d in the train: "
                         "the train is not firing the foci in preset order", i, a_f, a_t)
    # Foci far from a point give small, noisy values: judge on those within 6 dB of the strongest there.
    for r in table:
        top = max(q["ipa_focus"] for q in table if q["point"] == r["point"])
        r["judged"] = bool(r["ipa_focus"] >= 0.25 * top)
        if r["judged"] and (abs(r["ipa_diff_pct"]) > 3 or abs(r["pnp_diff_pct"]) > 3):
            ok = False
            logger.error("CHECK: point %d focus %d: train differs from single-focus by %+.1f %% (I_PA), %+.1f %% (PNP)",
                         r["point"], r["focus"], r["ipa_diff_pct"], r["pnp_diff_pct"])
    on = np.array([r["pickup_slot_error_us"] for r in table if np.isfinite(r["pickup_slot_error_us"])])
    if on.size and abs(float(np.median(on))) > sd.PICKUP_TOL_US:
        logger.warning("CHECK: in the train each pulse's pickup starts %+.2f us from its expected time (median)",
                       float(np.median(on)))
    write_csv(step.path / "train_check.csv", table)
    judged = [r for r in table if r["judged"]]
    logger.info("train check %s: %d foci-points judged; I_PA difference %+.1f..%+.1f %%, PNP %+.1f..%+.1f %%",
                "OK" if ok else "FAILED", len(judged), min(r["ipa_diff_pct"] for r in judged),
                max(r["ipa_diff_pct"] for r in judged), min(r["pnp_diff_pct"] for r in judged),
                max(r["pnp_diff_pct"] for r in judged))
    update_session(Path(args.session), train_check_ok=ok, train_interval_ms=args.train_interval_ms)


def step_peaks(parts, args, step: Step):
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    d = DEFAULT_PLAN["pulse_us"]
    prepare_record(ctx, duration_us=d, z_max_mm=55.0)
    out = step.path / "peaks.json"
    table = json.loads(out.read_text()) if out.exists() and not args.redo else []
    done = {r["focus"] for r in table}
    n_foci = len(args.foci_list)
    for f in fit_foci(preset):
        if f.index not in args.foci_list or f.index in done:
            continue
        check_abort()
        logger.info("peaks: focus %d/%d (preset focus %d)", args.foci_list.index(f.index) + 1, n_foci, f.index)
        ctx.set_averages(args.search_averages)
        pk = find_peak(ctx, f.index, {"x": f.x_mm, "y": f.y_mm, "z": f.z_mm}, lateral_half=3.0, lateral_step=0.25,
                       z_half=15.0, z_step=1.0, label=f"peak_f{f.index:02d}", duration_us=d)
        soniq.move_abs(**pk)
        ctx.set_averages(args.averages)
        rows = take(ctx, f.index, duration_us=d, repeats=args.peak_repeats, label=f"peak_f{f.index:02d}_point",
                    plot=True)
        rec = per_focus_record(rows, f, pk, preset)
        table.append(rec)
        logger.info("focus %2d peak at (%.2f, %.2f, %.2f) mm [preset (%.2f, %.2f, %.2f)]: PNP %.4g MPa (sd %.1f %%), "
                    "ISPPA %.4g W/cm2, MI %.3f water, %.3f derated", f.index, pk["x"], pk["y"], pk["z"], f.x_mm,
                    f.y_mm, f.z_mm, rec["pnp_mpa"], rec["pnp_sd_pct"], rec["isppa_w_cm2"], rec["mi_water"],
                    rec["mi_derated"])
        step.json("peaks.json", table)  # after every focus, so a stop loses at most one
        write_csv(step.path / "peaks.csv", table)
    if step.records:  # the acoustic working frequency of this unit, from the peak records
        freq = working_frequency(step)
        if np.isfinite(freq["frequency_khz"]):
            update_session(Path(args.session), frequency=freq)
            logger.info("acoustic working frequency %.2f kHz (%d records)", freq["frequency_khz"], freq["n_records"])


def free_slot_order(wf: Waveform, n: int, interval_us: float, transmit_delay_us: float,
                    drive_us: float) -> tuple[dict | None, np.ndarray]:
    """{focus: slot} in a free-running train record of n pulses and one empty slot, or None when
    the record does not show exactly one empty slot (one slot under half the next quietest).
    A slot's level is the RMS over its first ``drive_us``: the drive pickup, which every pulse
    has wherever the hydrophone is, plus any sound. Focus 1 is the slot after the empty one."""
    t = wf.time_from_trigger_us() - transmit_delay_us
    v = wf.volts - np.median(wf.volts)
    lev = np.full(n + 1, np.nan)
    for s_ in range(n + 1):
        m = (t >= s_ * interval_us) & (t < s_ * interval_us + drive_us)
        if m.sum() > 10:
            lev[s_] = float(np.sqrt(np.mean(v[m] ** 2)))
    if not np.isfinite(lev).all():
        return None, lev
    g = int(np.argmin(lev))
    if lev[g] > 0.5 * float(np.min(np.delete(lev, g))):
        return None, lev
    return {k: (g + k) % (n + 1) for k in range(1, n + 1)}, lev


def compare_grid(centre: dict, half: float, step: float) -> list[dict]:
    """The comparison grid, serpentine in y within x (the order SONIQ's 2D scan uses)."""
    offs = np.arange(-half, half + 1e-9, step)
    pts = []
    for i, dx in enumerate(offs):
        for dy in (offs if i % 2 == 0 else offs[::-1]):
            pts.append({"x": centre["x"] + float(dx), "y": centre["y"] + float(dy), "z": centre["z"]})
    return pts


def take_free_point(ctx: Ctx, p: dict, d: float, foci: list[int], *, interval_ms: float, base: dict,
                    keep: bool) -> tuple[list[dict], int]:
    """One record at p (already moved there) while the train free-runs (16 pulses and an empty
    slot), cut into one row per focus in ``foci``. Returns the rows and the retakes needed."""
    n = ctx.preset.n_foci
    T = interval_ms * 1e3
    hv = ctx.tx.hv_reading()
    h = (p["x"], p["y"], p["z"])
    timings = {k: shot_timing(ctx, k, h, d) for k in range(1, n + 1)}
    lo = min(tm.first_arrival_us for tm in timings.values()) - 2.0
    hi = max(tm.last_arrival_us + tm.duration_us for tm in timings.values()) + 5.0
    win = [(s_ * T + lo, s_ * T + hi) for s_ in range(n + 1)]
    retakes, order = 0, None
    for attempt in range(3):
        wf, cap = capture_ranged(ctx, win)
        order, lev = free_slot_order(wf, n, T, ctx.args.transmit_delay_us, d)
        if order:
            break
        retakes += 1
        logger.warning("free train at (%.2f, %.2f, %.2f): no single empty slot in the record (slot levels %s mV); "
                       "retaking", *h, np.round(1e3 * lev, 2).tolist())
    if not order:
        logger.error("free train at (%.2f, %.2f, %.2f): 3 records without a single empty slot; point skipped", *h)
        return [], retakes
    rows = []
    for k in foci:
        seg = segment(wf, order[k] + 1, T, ctx.args.transmit_delay_us)
        row, _, _ = _analyze(ctx, seg, timings[k], {**base, "mode": "free_train", "focus": k, "slot": order[k],
                                                    "x_mm": h[0], "y_mm": h[1], "z_mm": h[2],
                                                    "record_s": round(cap["record_s"], 3), "hv_v": hv,
                                                    "interval_ms": interval_ms})
        rows.append(row)
    if keep:
        ctx.step.add_shot(wf, {**base, "position": h, "interval_us": T, "slots": order, "capture": cap,
                               "dt_us": wf.dt_us,
                               "t_first_us": float(wf.time_from_trigger_us()[0] - ctx.args.transmit_delay_us)})
    return rows, retakes


def step_compare(parts, args, step: Step):
    """Ways to take the same small x-y grid, for the map method:
    A, the current maps: at each point, each focus armed, fired and recorded in turn;
    B, the train free-running (16 pulses and an empty slot): one record per point;
    C, each focus free-running in turn while SONIQ runs its own 2D scan, waveforms recorded.
    D, the train free-running while SONIQ runs its own 2D scan over a record one train long.
    Writes compare.csv (one row per method, focus and point) and the time each took."""
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    d = DEFAULT_PLAN["pulse_us"]
    st = session_state(Path(args.session))
    foci = [f for f in fit_foci(preset) if f.index in args.foci_list]
    z = args.cmp_z if args.cmp_z is not None else fit_foci(preset)[0].z_mm
    centre = {"x": args.cmp_centre[0], "y": args.cmp_centre[1], "z": z}
    pts = compare_grid(centre, args.cmp_half_mm, args.cmp_step_mm)
    n_side = int(round(2 * args.cmp_half_mm / args.cmp_step_mm)) + 1
    logger.info("compare: %d x %d grid, %g mm steps, at z %.2f mm around (%.2f, %.2f); foci %s; methods %s", n_side,
                n_side, args.cmp_step_mm, z, centre["x"], centre["y"], [f.index for f in foci], args.cmp_methods)
    times: dict = {}
    vdiv_by_focus: dict = {}
    rows: list[dict] = []

    if "A" in args.cmp_methods:
        prepare_record(ctx, duration_us=d, z_max_mm=z + 5.0)
        t0 = time.perf_counter()
        for i, p in enumerate(pts):
            soniq.move_abs(**p)
            tp = time.perf_counter()
            for f in foci:
                r = take(ctx, f.index, duration_us=d, repeats=1, label="cmp_A", keep=i % args.keep_every_cmp == 0,
                         extra={"method": "A", "point": i})
                vdiv_by_focus[f.index] = max(vdiv_by_focus.get(f.index, 0.0), r[0]["vdiv"])
                rows += r
            logger.debug("A point %d: %.1f s", i, time.perf_counter() - tp)
        times["A"] = time.perf_counter() - t0
        logger.info("A: %d points x %d foci in %.0f s (%.2f s per point)", len(pts), len(foci), times["A"],
                    times["A"] / len(pts))

    if "B" in args.cmp_methods:
        n = preset.n_foci
        ctx.set_averages(1, gated=False)
        prepare_record(ctx, duration_us=d, z_max_mm=z + 5.0, slots=n + 1, interval_ms=args.free_train_interval_ms)
        hv_idle = tx.hv_reading()
        tx.run_free_train(preset, voltage=ctx.voltage, duration_us=d, interval_ms=args.free_train_interval_ms,
                          duty_ok=args.free_train_duty_ok)
        ctx.free_running = True
        retakes = 0
        logger.info("B: HV %.2f V before the train started (set %.2f V)", hv_idle, ctx.voltage)
        try:
            t0 = time.perf_counter()
            for i, p in enumerate(pts):
                soniq.move_abs(**p)
                r, n_re = take_free_point(ctx, p, d, [f.index for f in foci],
                                          interval_ms=args.free_train_interval_ms,
                                          base={"label": "cmp_B", "method": "B", "point": i},
                                          keep=i % args.keep_every_cmp == 0)
                logger.info("B point %d: HV %.2f V while free-running", i, r[0]["hv_v"] if r else float("nan"))
                rows += r
                retakes += n_re
            times["B"] = time.perf_counter() - t0
        finally:
            tx.stop()
            ctx.free_running = False
            ctx.loaded = None
        logger.info("B: HV %.2f V after the train stopped", tx.hv_reading())
        logger.info("B: %d points in %.0f s (%.2f s per point), %d retakes for a missing empty slot", len(pts),
                    times["B"], times["B"] / len(pts), retakes)

    if "C" in args.cmp_methods:
        prepare_record(ctx, duration_us=d, z_max_mm=z + 5.0)
        offs = (centre["x"] - args.cmp_half_mm, centre["x"] + args.cmp_half_mm)
        offs_y = (centre["y"] - args.cmp_half_mm, centre["y"] + args.cmp_half_mm)
        times["C_by_focus"] = {}
        t0 = time.perf_counter()
        for f in foci:
            tx.run_free_focus(preset, f.index, voltage=ctx.voltage, duration_us=d,
                              interval_ms=args.free_focus_interval_ms)
            ctx.free_running = True
            try:
                tf = time.perf_counter()
                # Range the scope on the grid point nearest this focus; A's largest range if A ran.
                near = min(pts, key=lambda q: (q["x"] - f.x_mm) ** 2 + (q["y"] - f.y_mm) ** 2)
                soniq.move_abs(**near)
                h = (near["x"], near["y"], near["z"])
                tm = shot_timing(ctx, f.index, h, d)
                capture_ranged(ctx, [(tm.first_arrival_us - 2.0, tm.last_arrival_us + tm.duration_us + 5.0)])
                if vdiv_by_focus.get(f.index, 0.0) > ctx.vdiv:
                    ctx.set_vdiv(vdiv_by_focus[f.index])
                hv = tx.hv_reading()
                logger.info("C focus %d: HV %.2f V while free-running", f.index, hv)
                scan = soniq.scan_2d(first_axis="x", first_mm=offs, first_points=n_side, second_axis="y",
                                     second_mm=offs_y, second_points=n_side,
                                     params=(PARAM_PNP, PARAM_PPP, PARAM_PII), record_waveforms=True)
                path = (step.path / f"C_f{f.index:02d}.snq").resolve()
                try:
                    soniq.save_as(str(path))
                    flags = soniq_scan_flags(read_soniq_file(path))
                    if flags.get("Save Waveforms") != "TRUE":
                        logger.warning("C focus %d: SONIQ's file has %s: the per-point waveforms are not in it. "
                                       "Tick Save Waveforms in SONIQ's 2D scan dialog", f.index, flags)
                except SoniqError as e:
                    logger.error("SONIQ could not save the focus %d scan (%s): its waveforms are lost", f.index, e)
                times["C_by_focus"][f.index] = time.perf_counter() - tf
                for a, xa in enumerate(scan["first_mm"]):
                    for b, yb in enumerate(scan["second_mm"]):
                        g = scan["grids"]
                        rows.append({"label": "cmp_C", "mode": "free_focus", "method": "C", "focus": f.index,
                                     "x_mm": float(xa), "y_mm": float(yb), "z_mm": z, "vdiv": ctx.vdiv,
                                     "soniq_pnp_mpa": float(g[PARAM_PNP][a, b]),
                                     "soniq_ppp_mpa": float(g[PARAM_PPP][a, b]),
                                     "soniq_pii": float(g[PARAM_PII][a, b]), "soniq_file": path.name,
                                     "hv_v": hv})
            finally:
                tx.stop()
                ctx.free_running = False
                ctx.loaded = None
            logger.info("C focus %d: %d points in %.0f s", f.index, n_side ** 2, times["C_by_focus"][f.index])
        times["C"] = time.perf_counter() - t0
        logger.info("C: %d foci x %d points in %.0f s (%.2f s per point and focus)", len(foci), n_side ** 2,
                    times["C"], times["C"] / (len(foci) * n_side ** 2))

    if "D" in args.cmp_methods:
        compare_d(ctx, args, step, pts, centre, n_side, d, rows, times)

    soniq.move_abs(**centre)
    write_csv(step.path / "compare.csv", rows)
    summary = compare_summary(rows)
    step.json("compare.json", {"grid": {"centre": centre, "half_mm": args.cmp_half_mm, "step_mm": args.cmp_step_mm,
                                        "points": len(pts)},
                               "foci": [f.index for f in foci], "times_s": times, "summary": summary})
    for line in summary["lines"]:
        logger.info("compare: %s", line)
    if "C" in args.cmp_methods:
        logger.info("C's waveforms are in the C_fNN.snq files; they are read once the SONIQ file layout for recorded "
                    "waveforms is known (needs a sample file)")


def compare_d(ctx: Ctx, args, step: Step, pts: list[dict], centre: dict, n_side: int, d: float,
              rows: list[dict], times: dict) -> None:
    """D: the whole train free-running (16 pulses and an empty slot) while SONIQ runs its own 2D
    scan, with a record exactly one train cycle long. SONIQ's pulse intensity integral over that record
    is the sum over the 16 foci, which is what the time-averaged map needs, so nothing has to come
    back through the DLL per point. One scan per (points, record-waveforms) setting asked for."""
    soniq, tx, preset = ctx.soniq, ctx.tx, ctx.preset
    n = preset.n_foci
    iv = args.d_interval_ms
    # SONIQ closed itself twice (18 Dec) on the first 5 ms/div record (200,000 points); B's 2 ms/div
    # records never trouble it. So one train must fit SONIQ's 20 ms record: 17 slots at 20/17 ms, and
    # 39 cycles instead of 40 to stay inside the agreed 7.8 % duty.
    d = args.d_cycles * 1000.0 / preset.frequency_khz
    ctx.set_averages(1, gated=False)
    prepare_record(ctx, duration_us=d, z_max_mm=centre["z"] + 5.0, slots=n + 1, interval_ms=iv)
    tb = float(soniq.call("GetScopeTimebase"))
    if tb > D_MAX_TIMEBASE_US:
        raise SystemExit(f"D: one train at {iv:g} ms needs SONIQ's {tb:g} us/div record, and SONIQ crashes on "
                         f"records past {D_MAX_TIMEBASE_US:g} us/div. Use a shorter --cmp-d-interval-ms "
                         f"(17 x interval at most 20 ms)")
    tx.run_free_train(preset, voltage=ctx.voltage, duration_us=d, interval_ms=iv, duty_ok=args.free_train_duty_ok)
    ctx.free_running = True
    half = args.cmp_half_mm
    try:
        # Range the scope (and check its resolution) on one record at the centre, the strongest point.
        soniq.move_abs(**centre)
        ref, _ = take_free_point(ctx, centre, d, list(range(1, n + 1)), interval_ms=iv,
                                 base={"label": "cmp_D_range", "method": "D_range"}, keep=True)
        rows += ref
        # The record must hold whole trains, whichever pulse it triggers on: at 20/17 ms, 17 slots
        # fill the 20 ms record and the 18th starts after it ends. The scope range found above is kept.
        end_us = float(soniq.call("GetScopeDelay")) + 9 * tb - args.transmit_delay_us
        slots_in = sum(1 for k in range(2 * (n + 1)) if k * iv * 1e3 + d <= end_us)
        trains = slots_in / (n + 1)
        logger.info("D: record %.1f ms holds %d slots at %.3f ms (%.2f trains)", 10 * tb / 1e3, slots_in, iv, trains)
        if abs(trains - round(trains)) > 1e-6:
            logger.warning("D: the record does not hold a whole number of trains; SONIQ's PII is biased. "
                           "Pick --cmp-d-interval-ms so that whole trains fill it")
        # SONIQ's time-averaged results (its scan Power is the sum of PII x cell area x PRF; bench files,
        # 15 Dec) use the transducer PRF. The clinical sequence sends each focus a pulse_length_us pulse
        # once per n_foci x pulse_interval; this record holds `trains` d-us pulses per focus. At this PRF
        # SONIQ's Power is the clinical time-averaged power through the scanned area (before the ring-up
        # correction and derating).
        prf = (preset.pulse_length_us / d) / (trains * n * preset.pulse_interval_ms * 1e-3)
        soniq.call("SetXdcrPRFHz", prf)
        logger.info("D: SONIQ transducer PRF set to %.2f Hz, so its Power reads as the clinical time-averaged power",
                    prf)
        for pts_n in args.d_points or [None]:
            if pts_n:
                soniq.call("SetScopePoints", int(pts_n))
            got = int(soniq.call("GetScopePoints"))
            for rec in args.cmp_d_record:
                hv = tx.hv_reading()
                tag = f"D_{got}pts_wf{int(rec)}"
                t0 = time.perf_counter()
                scan = soniq.scan_2d(first_axis="x", first_mm=(centre["x"] - half, centre["x"] + half),
                                     first_points=n_side, second_axis="y",
                                     second_mm=(centre["y"] - half, centre["y"] + half), second_points=n_side,
                                     params=(PARAM_PNP, PARAM_PPP, PARAM_PII), record_waveforms=bool(rec))
                dt = time.perf_counter() - t0
                times[tag] = dt
                path = (step.path / f"{tag}.snq").resolve()
                flags, power_mw = {}, float("nan")
                try:
                    soniq.save_as(str(path))
                    sections = read_soniq_file(path)
                    flags = soniq_scan_flags(sections)
                    power_mw = next((float(r[1]) for r in sections.get("Calculations", [])
                                     if len(r) > 1 and r[0] == "Power"), float("nan"))
                except SoniqError as e:
                    logger.error("SONIQ could not save scan %s (%s)", tag, e)
                logger.info("%s: %d points in %.1f s (%.2f s per point), record %d points, HV %.2f V; SONIQ Power "
                            "%.1f mW (clinical-equivalent, scanned area only); file flags %s",
                            tag, n_side ** 2, dt, dt / n_side ** 2, got, hv, power_mw, flags)
                g = scan["grids"]
                for a, xa in enumerate(scan["first_mm"]):
                    for b, yb in enumerate(scan["second_mm"]):
                        rows.append({"label": "cmp_D", "mode": "free_train", "method": "D", "focus": 0,
                                     "scan": tag, "record_points": got, "record_waveforms": bool(rec),
                                     "interval_ms": iv, "trains_in_record": trains, "soniq_prf_hz": prf,
                                     "soniq_power_mw": power_mw, "pulse_us": d,
                                     "x_mm": float(xa), "y_mm": float(yb), "z_mm": centre["z"], "vdiv": ctx.vdiv,
                                     "soniq_pnp_mpa": float(g[PARAM_PNP][a, b]),
                                     "soniq_ppp_mpa": float(g[PARAM_PPP][a, b]),
                                     "soniq_pii": float(g[PARAM_PII][a, b]), "soniq_file": path.name,
                                     "scan_s_per_point": dt / n_side ** 2, "hv_v": hv})
    finally:
        tx.stop()
        ctx.free_running = False
        ctx.loaded = None


def compare_summary(rows: list[dict]) -> dict:
    """Per focus, B and C against A at the same points: median and worst difference in PNP."""
    def key(r):
        return (r["focus"], round(r["x_mm"], 2), round(r["y_mm"], 2))
    by = {m: {key(r): r for r in rows if r.get("method") == m} for m in "ABC"}
    out, lines = {}, []
    for m, field, ref in (("B", "pnp_mpa", "pnp_mpa"), ("C", "soniq_pnp_mpa", "soniq_pnp_mpa")):
        diffs = []
        for k, r in by[m].items():
            a = by["A"].get(k)
            if a is None:
                continue
            x, y = r.get(field), a.get(ref)
            if isinstance(x, float) and isinstance(y, float) and np.isfinite(x) and np.isfinite(y) and y > 0:
                diffs.append((k, 100.0 * (x / y - 1.0), y))
        if not diffs:
            continue
        top = max(d[2] for d in diffs)
        strong = [d for d in diffs if d[2] >= 0.25 * top]  # points with real signal
        pct = np.array([d[1] for d in strong])
        out[m] = {"compared_on": f"{field} vs A {ref}", "points": len(diffs), "strong_points": len(strong),
                  "median_pct": float(np.median(pct)), "worst_pct": float(pct[np.argmax(np.abs(pct))])}
        lines.append(f"{m} vs A ({field}): median {out[m]['median_pct']:+.2f} %, worst {out[m]['worst_pct']:+.2f} % "
                     f"over {len(strong)} points above a quarter of the peak")
    out["D"], more = compare_d_summary(rows)
    return {**out, "lines": lines + more}


def compare_d_summary(rows: list[dict]) -> tuple[dict, list[str]]:
    """Each D scan against B at the same points (or, without B, the one D_range record at the
    centre): SONIQ's PII over a train cycle against the sum over the foci of B's pulse-average
    intensity times the pulse length; and the two maps' shapes, each scaled to its own peak."""
    def xy(r):
        return (round(r["x_mm"], 2), round(r["y_mm"], 2))
    ref_rows = [r for r in rows if r.get("method") == "B"] or [r for r in rows if r.get("method") == "D_range"]
    ref: dict = {}
    for r in ref_rows:
        v = r.get("ipa_w_cm2")
        if isinstance(v, float) and np.isfinite(v):
            ref[xy(r)] = ref.get(xy(r), 0.0) + v  # summed over the foci, W/cm2
    ipa_sum = dict(ref)
    out, lines = {}, []
    for tag in sorted({r["scan"] for r in rows if r.get("method") == "D"}):
        dr = {xy(r): r for r in rows if r.get("scan") == tag}
        d_us = float(next(iter(dr.values())).get("pulse_us", DEFAULT_PLAN["pulse_us"]))
        ref = {k: v * d_us * 1e-3 for k, v in ipa_sum.items()}  # x D's pulse length: mJ/cm2
        common = [k for k in dr if k in ref and np.isfinite(dr[k]["soniq_pii"]) and ref[k] > 0]
        s_pt = float(np.median([r["scan_s_per_point"] for r in dr.values()]))
        if not common:
            out[tag] = {"s_per_point": s_pt}
            lines.append(f"{tag}: {s_pt:.2f} s per point; no reference points to compare with")
            continue
        top = max(ref[k] for k in common)
        strong = [k for k in common if ref[k] >= 0.25 * top]
        ratio = np.array([dr[k]["soniq_pii"] / dr[k]["trains_in_record"] / ref[k] for k in strong])
        dmax = max(dr[k]["soniq_pii"] for k in common)
        shape = np.array([100.0 * (dr[k]["soniq_pii"] / dmax - ref[k] / top) for k in common])
        # SONIQ integrates the whole record, so noise and the array's switching pickup add a floor that
        # B's analysis removes: fit D per train = slope x B + offset over all the points.
        xb = np.array([ref[k] for k in common])
        yd = np.array([dr[k]["soniq_pii"] / dr[k]["trains_in_record"] for k in common])
        slope, offset = (np.polyfit(xb, yd, 1) if len(common) >= 3 and np.ptp(xb) > 0 else (float("nan"),) * 2)
        out[tag] = {"s_per_point": s_pt, "points": len(common), "strong_points": len(strong),
                    "pii_ratio_median": float(np.median(ratio)), "pii_ratio_min": float(ratio.min()),
                    "pii_ratio_max": float(ratio.max()),
                    "shape_worst_pct_of_peak": float(shape[np.argmax(np.abs(shape))]),
                    "fit_slope": float(slope), "fit_offset_mj_cm2": float(offset),
                    "fit_offset_pct_of_peak": float(100.0 * offset / top)}
        o = out[tag]
        lines.append(f"{tag}: {s_pt:.2f} s per point; SONIQ PII per train / sum of the foci {o['pii_ratio_median']:.3f} "
                     f"({o['pii_ratio_min']:.3f}-{o['pii_ratio_max']:.3f}) over {len(strong)} strong points; "
                     f"fit D = {o['fit_slope']:.3f} x B {o['fit_offset_mj_cm2']:+.4f} mJ/cm2 (offset "
                     f"{o['fit_offset_pct_of_peak']:+.1f} % of peak); map shape worst "
                     f"{o['shape_worst_pct_of_peak']:+.1f} % of peak over {len(common)} points")
    return out, lines


def burst_edges(t_us: np.ndarray, x: np.ndarray, bin_us: float) -> list[tuple[float, float]]:
    """(on, off) times of each whole burst in a long, coarsely sampled record. The record may
    alias the 400 kHz carrier; only where sound is present matters. Bins find the bursts, and
    each edge is refined to the first (last) sample above half the burst level."""
    dt = float(t_us[1] - t_us[0])
    a = np.abs(np.asarray(x, float) - np.median(x))
    nb = max(1, int(round(bin_us / dt)))
    m = a.size // nb
    env = a[:m * nb].reshape(m, nb).max(axis=1)
    # The foci away from the hydrophone are weaker: find bursts well above the noise, then
    # time each edge at half that burst's own level.
    noise = float(np.percentile(env, 10))
    thr = max(4.0 * noise, 0.1 * float(np.percentile(env, 99.5)))
    on = env > thr
    d = np.diff(on.astype(int))
    rises, falls = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    out = []
    for r in rises:
        f = falls[falls > r]
        if f.size == 0:
            break
        f = int(f[0])
        lo, hi = max(0, (r - 1) * nb), min(a.size, (f + 1) * nb)
        level = float(np.median(env[r:f])) if f > r else thr
        above = np.flatnonzero(a[lo:hi] > max(thr, 0.5 * level))
        out.append((float(t_us[lo + above[0]]), float(t_us[lo + above[-1]])))
    return out


def step_timing(parts, args, step: Step):
    """Pulse timing of the clinical sequence (PRODREQ-1, 11; SPEC-2 item 3): the released
    preset's own sequence, whole 50 ms pulses, fired at 15 V from the research `lowv` preset
    (identical timing), with the hydrophone at the centre focus. Two long records: one over
    a few pulses (pulse length and interval), one over the whole train (pulse count, train
    length). Replaces the timing oscilloscope."""
    soniq, tx, preset, v_per_mpa, info = parts
    tpath = Path(args.timing_preset) if args.timing_preset else \
        timing_preset_path(session_state(Path(args.session))["preset_path"])
    if not tpath.exists():
        if not args.fake:
            raise SystemExit(f"timing: no lowv preset at {tpath}. Copy diathermy_soft_tissue_lowv_settings.json from "
                             "the release (preset_settings\\research\\diathermy_soft_tissue_lowv) next to the clinical "
                             "preset, or pass --timing-preset <file>")
        tpath = Path(session_state(Path(args.session))["preset_path"])  # the simulator: the clinical file
    tp = load_preset(tpath)
    for k in ("pulse_length_us", "pulse_interval_ms"):
        if getattr(tp, k) != getattr(preset, k) or tp.n_foci != preset.n_foci:
            raise SystemExit(f"timing preset {k} differs from the clinical preset; it must be the same sequence")
    ctx = Ctx(soniq, tx, args, tp, v_per_mpa, step)
    st = session_state(Path(args.session))
    soniq.move_abs(x=0.0, y=0.0, z=float(st.get("focus1_peak_z_mm", fit_foci(preset)[0].z_mm)))
    ctx.set_averages(1)
    soniq.configure(sd.scope_config_from_args(args), freq_MHz=tp.frequency_khz / 1000.0, prf_Hz=1.0)
    ctx.write_averages()
    # Range: generous; clipping does not move an edge, a small signal would.
    peaks = json.loads((Path(args.session) / "peaks" / "peaks.json").read_text()) \
        if (Path(args.session) / "peaks" / "peaks.json").exists() else []
    pnp = max((r["pnp_mpa"] for r in peaks), default=0.4) * tp.voltage / float(st.get("drive_voltage") or 30.0)
    amp_v = pnp * v_per_mpa
    ctx.set_vdiv(min((v for v in VDIV_STEPS if 4 * v >= amp_v), default=VDIV_STEPS[-1]))
    tx.load_sequence(tp, voltage=tp.voltage)
    T, D = tp.pulse_interval_ms * 1e3, tp.pulse_length_us
    train_us = (tp.n_foci - 1) * T + D
    out = {"preset": str(tpath), "preset_sha256": tp.sha256, "voltage_v": tp.voltage,
           "nominal_pulse_length_ms": D / 1e3, "nominal_interval_ms": T / 1e3,
           "nominal_train_length_ms": train_us / 1e3, "nominal_pulses": tp.n_foci}
    recs = {}
    # The console's trigger output marks every pulse, so a record armed in mid-train starts at a
    # later pulse (bench, 14 Dec: at pulse 5, holding 12). The whole-train record runs one
    # interval past the train's end (a 17th pulse would show) and is taken again until it holds
    # the full count. A record that starts before the trigger came back as NaN (14 Dec): not used.
    # SONIQ arms late only after its settings change (6.5 s seen), and gives up about 5 s after
    # arming, record included; its scope then stays stopped and it answers with the old record
    # blanked to NaN (14 and 23 Dec, after an 8 s wait before firing). So the first capture after
    # a change fires early and again until SONIQ takes a record. The scope is then settled, and
    # the retakes wait a little longer each time, never near 5 s, so the first pulse is caught.
    first, step_s = args.arm_delay_s, args.timing_arm_delay_s
    for name, start_us, stop_us, spc, bin_us, want in (
            ("pulses", -5000.0, 4 * T + D + 5000.0, args.timing_spc_pulses, 250.0, min(5, tp.n_foci)),
            ("train", -5000.0, train_us + T + 20000.0, args.timing_spc_train, 2000.0, tp.n_foci)):
        sd.set_record(soniq, start_em_us=start_us, stop_em_us=stop_us, transmit_delay_us=args.transmit_delay_us,
                      freq_kHz=tp.frequency_khz, samples_per_cycle=spc)
        for attempt, delay_s in enumerate((first, step_s, 1.5 * step_s, 2 * step_s, 2.5 * step_s), 1):
            if attempt > 1:
                time.sleep(train_us / 1e6 + 1.0)  # let the train in progress end
            wf, cap = capture_shot(soniq, tx.fire, arm_delay_s=delay_s, refire_after_s=train_us / 1e6 + 1.2,
                                   max_fires=4, timeout_s=delay_s + 4 * (train_us / 1e6 + 1.2) + 5.0)
            t = wf.time_from_trigger_us() - args.transmit_delay_us
            finite = bool(np.isfinite(wf.volts).all())
            bursts = burst_edges(t, wf.volts, bin_us) if finite else []
            step.add_shot(wf, {"label": f"timing_{name}", "dt_us": wf.dt_us, "capture": cap,
                               "t_first_us": float(t[0]), "bursts": bursts, "attempt": attempt})
            if not finite:
                raise SystemExit(f"timing: SONIQ gave up waiting on the {name} record and its scope has stopped. "
                                 "Close any 'oscilloscope timed out' message, close and reopen SONIQ, set 14 bits in "
                                 "its oscilloscope dialog, check the position still reads right, then run timing again")
            if len(bursts) >= want:
                break
            logger.info("timing %s record %d: %d of %d pulses, so it started at a later pulse; taking it again",
                        name, attempt, len(bursts), want)
        else:
            logger.warning("timing %s: no record out of %d held all %d pulses", name, attempt, want)
        recs[name] = bursts
        logger.info("timing %s record: %d whole bursts, %.1f us per sample", name, len(recs[name]), wf.dt_us)
    soniq.idle()
    b = recs["pulses"]
    if len(b) >= 2:
        out["pulse_length_ms"] = float(np.median([off - on for on, off in b])) / 1e3
        out["pulse_interval_ms"] = float(np.median(np.diff([on for on, _ in b]))) / 1e3
    b = recs["train"]
    out["pulses_per_train"] = len(b)
    if b:
        out["train_length_ms"] = (b[-1][1] - b[0][0]) / 1e3
    for k in ("pulse_length", "interval", "train_length"):
        v = out.get(f"{k}_ms" if k != "interval" else "pulse_interval_ms")
        nom = out[f"nominal_{k}_ms"]
        out[f"{k}_err_pct"] = 100 * (v / nom - 1) if v else float("nan")
    ok = all(abs(out[f"{k}_err_pct"]) <= 1 for k in ("pulse_length", "interval", "train_length")) \
        and out["pulses_per_train"] == tp.n_foci
    out["ok"] = bool(ok)
    (logger.info if ok else logger.error)(
        "timing %s: pulse %.3f ms (%+.2f %%), interval %.3f ms (%+.2f %%), train %.1f ms (%+.2f %%), %d pulses per train",
        "OK" if ok else "CHECK", out.get("pulse_length_ms", float("nan")), out["pulse_length_err_pct"],
        out.get("pulse_interval_ms", float("nan")), out["interval_err_pct"], out.get("train_length_ms", float("nan")),
        out["train_length_err_pct"], out["pulses_per_train"])
    update_session(Path(args.session), timing=out)
    step.json("timing.json", out)


def derate(z_mm: float, f_mhz: float, alpha_db_cm_mhz: float = 0.3) -> float:
    """Pressure derating factor over z_mm (IEC 62359: 0.3 dB/cm/MHz)."""
    return 10 ** (-alpha_db_cm_mhz * f_mhz * (z_mm / 10.0) / 20.0)


def per_focus_record(rows, f, pk, preset) -> dict:
    fm = preset.frequency_khz / 1000.0
    pnp = median_of(rows, "pnp_mpa")
    isppa = median_of(rows, "isppa_w_cm2")
    z_tissue = max(pk["z"] - PAD_MM, 0.0)
    dfac, dfac_z = derate(z_tissue, fm), derate(pk["z"], fm)
    v = np.array([r["pnp_mpa"] for r in rows if np.isfinite(r["pnp_mpa"])])
    return {"focus": f.index, "x_mm": pk["x"], "y_mm": pk["y"], "z_mm": pk["z"],
            "preset_x_mm": f.x_mm, "preset_y_mm": f.y_mm, "preset_z_mm": f.z_mm,
            "pnp_mpa": pnp, "pnp_sd_pct": float(100 * v.std(ddof=1) / v.mean()) if v.size > 1 else float("nan"),
            "ppp_mpa": median_of(rows, "ppp_mpa"), "isppa_w_cm2": isppa,
            "isppa_from_pnp_w_cm2": median_of(rows, "isppa_from_pnp_w_cm2"),
            "soniq_pnp_mpa": median_of(rows, "soniq_pnp_mpa"),
            "effective_pulse_us": median_of(rows, "effective_pulse_us"),
            "shortfall_us": median_of(rows, "ringup_shortfall_us"),
            "derating_path_mm": z_tissue, "pnp_derated_mpa": pnp * dfac, "isppa_derated_w_cm2": isppa * dfac ** 2,
            "mi_water": pnp / math.sqrt(fm), "mi_derated": pnp * dfac / math.sqrt(fm),
            "mi_derated_full_z": pnp * dfac_z / math.sqrt(fm), "n": len(rows)}


# ---------------------------------------------------------------- maps
def grid_points(name: str, plan: dict, z_peak: float | None) -> list[dict]:
    """Snake-ordered SONIQ targets for one grid."""
    def axis(h, s):
        return np.round(np.arange(-h, h + 1e-9, s), 4)

    def plane(g, z):
        inner = {(float(x), float(y)) for x in axis(g["inner_half_mm"], g["inner_step_mm"])
                 for y in axis(g["inner_half_mm"], g["inner_step_mm"])}
        hi = g["inner_half_mm"] + 1e-9
        outer = {(float(x), float(y)) for x in axis(g["outer_half_mm"], g["outer_step_mm"])
                 for y in axis(g["outer_half_mm"], g["outer_step_mm"]) if max(abs(x), abs(y)) > hi}
        pts = inner | outer
        out = []
        for i, x in enumerate(sorted({p[0] for p in pts})):
            col = sorted((p for p in pts if p[0] == x), key=lambda p: p[1], reverse=bool(i % 2))
            out += [{"x": px, "y": py, "z": float(z)} for px, py in col]
        return out

    if name in ("axial_xz", "axial_yz"):
        g = plan["axial"]
        lat = axis(g["lateral_half_mm"], g["lateral_step_mm"])
        zs = np.round(np.arange(g["z_from_mm"], g["z_to_mm"] + 1e-9, g["z_step_mm"]), 4)
        out = []
        for i, z in enumerate(zs):
            for a in (lat if i % 2 == 0 else lat[::-1]):
                out.append({"x": float(a), "y": 0.0, "z": float(z)} if name == "axial_xz"
                           else {"x": 0.0, "y": float(a), "z": float(z)})
        return out
    if name == "zpeak":
        if z_peak is None:
            raise ValueError("the z_peak plane needs the axial grids first")
        return plane(plan["zpeak"], round(float(z_peak), 1))
    if name in ("plane11", "post"):
        return plane(plan[name], plan[name]["z_mm"])
    raise ValueError(name)


def step_maps(parts, args, step: Step):
    soniq, tx, preset, v_per_mpa, info = parts
    ctx = Ctx(soniq, tx, args, preset, v_per_mpa, step)
    st = session_state(Path(args.session))
    plan = load_plan(args)
    if args.mode == "soniq":
        return _maps_soniq(ctx, args, step, plan, st)
    d = plan["pulse_us"]
    train = args.mode == "train"
    free = args.mode == "free"  # the train free-running, one record per point (compare B, 15-16 Dec)
    if train and not st.get("train_check_ok") and not args.fake:
        raise SystemExit("maps --mode train needs a passed `train` step in this session (or use --mode free)")
    if free:
        if args.map_averages > 1:
            raise SystemExit("maps --mode free takes one record per point; --map-averages must be 1")
        check_free_train(preset, ctx.voltage, d, args.free_train_interval_ms, args.free_train_duty_ok)
        ctx.set_averages(1, gated=False)
    else:
        ctx.set_averages(args.map_averages)
    peaks_path = Path(args.session) / "peaks" / "peaks.json"
    peaks = [r for r in json.loads(peaks_path.read_text()) if r["focus"] in args.foci_list] \
        if free and peaks_path.exists() else []
    if free and not peaks:
        logger.warning("CHECK: no `peaks` results in this session, so the free-running train's level cannot be "
                       "checked before each grid")
    grids = [g for g in GRID_ORDER if g in args.grids]
    foci = args.foci_list
    zp = st.get("z_peak_mm")
    k0 = None if train or free else foci[0]
    n_pts = n_short = n_none = 0
    for g in grids:
        for p in grid_points(g, plan, zp if zp is not None else 35.0):
            n_pts += 1
            c = point_clean_cycles(ctx, k0, p, d)
            n_short += MIN_WINDOW_CYCLES <= c < 3
            n_none += c < MIN_WINDOW_CYCLES
    if n_short and "rfcheck_ok" not in st and not args.fake:
        raise SystemExit(f"maps: {n_short} point(s) have a clean window under 3 cycles; run `rfcheck` first")
    if n_short and not st.get("rfcheck_ok"):
        logger.error("CHECK: rfcheck did not pass; %d point(s) read from a 1-3 cycle clean window anyway", n_short)
    if n_none:
        logger.warning("maps: %d point(s) have under one clean cycle with a %.2f us start margin; the emission-"
                       "window reading stands in (marked 'emission'; pickup and echo uncertainty: see `pickup`, "
                       "emission vs clean %s)", n_none, ctx.start_margin_us,
                       "within limits" if st.get("pickup_ok") else "NOT within 2 %")
    n_rec = n_pts * (1 if train or free else len(foci))
    by_n = {int(k): v for k, v in (st.get("seconds_per_record_by_averages") or {}).items()}
    sps = (st.get("seconds_per_train_record") if train else by_n.get(ctx.averages)) or \
        (float(st.get("seconds_per_record") or SECONDS_PER_RECORD) + ctx.fire_period_s())
    sps = float(sps) + 2.5  # + the move and analysis (bench, 14 Dec: 7.6 s a point against 4.7 s a record)
    if free:
        sps = FREE_POINT_S
    logger.info("maps (%s mode, %d averages): %s, %s; %d points (%d with a 1-3 cycle clean window), about %d "
                "records, about %.1f h", args.mode, ctx.averages, ", ".join(grids),
                "all foci per record" if train or free else f"{len(foci)} foci", n_pts, n_short, n_rec, n_rec * sps / 3600)
    if args.estimate_only:
        return
    step.json("plan.json", plan)
    keep_every = args.keep_every if args.keep_every is not None else (20 if train or free else 1)
    for g in grids:
        if g == "zpeak":
            if zp is None:
                from openlifu_verification import ver14_analysis as va
                zp = va.z_peak_from_axial(step.path, preset, st)
                update_session(Path(args.session), z_peak_mm=zp)
            logger.info("maps: z_peak plane at z = %.1f mm", zp)
        pts = grid_points(g, plan, zp)
        z_max = max([p["z"] for p in pts] + [r["z_mm"] for r in peaks])
        if free:
            prepare_record(ctx, duration_us=d, z_max_mm=z_max, slots=preset.n_foci + 1,
                           interval_ms=args.free_train_interval_ms)
            hv_idle = tx.hv_reading()
            tx.run_free_train(preset, voltage=ctx.voltage, duration_us=d, interval_ms=args.free_train_interval_ms,
                              duty_ok=args.free_train_duty_ok)
            ctx.free_running = True
            logger.info("maps: %s: the train free-running; HV %.2f V before it started (set %.2f V)", g, hv_idle,
                        ctx.voltage)
        else:
            prepare_record(ctx, duration_us=d, z_max_mm=z_max, train=train)
        try:
            if free and peaks:
                # 15 Dec: one free-running map read a quarter of the level everywhere, for no reason
                # found since. Before each grid, read each focus at its own peak and compare with `peaks`.
                chk = []
                for r in peaks:
                    pos = {"x": r["x_mm"], "y": r["y_mm"], "z": r["z_mm"]}
                    soniq.move_abs(**pos)
                    got, _ = take_free_point(ctx, pos, d, [r["focus"]], interval_ms=args.free_train_interval_ms,
                                             base={"label": f"{g}_check", "grid": g}, keep=False)
                    ratio = got[0]["pnp_mpa"] / r["pnp_mpa"] if got else float("nan")
                    chk.append({"grid": g, "focus": r["focus"], "peaks_pnp_mpa": r["pnp_mpa"],
                                "free_pnp_mpa": got[0]["pnp_mpa"] if got else float("nan"), "ratio": ratio,
                                "hv_v": got[0]["hv_v"] if got else float("nan")})
                write_csv(step.path / "free_check.csv", chk, append=True)
                ratios = np.array([c["ratio"] for c in chk], float)
                med = float(np.nanmedian(ratios)) if np.isfinite(ratios).any() else float("nan")
                off = [c["focus"] for c in chk if not abs(c["ratio"] - 1) <= FREE_CHECK_TOL]
                logger.info("maps: %s: free-running train against `peaks` at each focus's peak: median ratio %.3f "
                            "(range %.3f-%.3f)", g, med, np.nanmin(ratios), np.nanmax(ratios))
                if not abs(med - 1) <= FREE_CHECK_TOL:
                    raise SystemExit(f"STOPPED: the free-running train reads {med:.2f} x the `peaks` level at the "
                                     f"foci's peaks (limit +/-{100 * FREE_CHECK_TOL:.0f} %); see "
                                     "maps/free_check.csv and the HV in the log. Rerun maps to resume.")
                if off:
                    logger.warning("CHECK: maps: %s: foci %s read more than %.0f %% off their `peaks` level", g,
                                   off, 100 * FREE_CHECK_TOL)
            for k in ([None] if train or free else foci):
                _map_grid(ctx, step, args, g, k, pts, d, free, keep_every)
        finally:
            if free:
                tx.stop()
                ctx.free_running = False
                ctx.loaded = None
                logger.info("maps: %s: HV %.2f V after the train stopped", g, tx.hv_reading())


def soniq_scans(name: str, plan: dict, z_peak: float | None, reach: dict | None = None) -> list[dict]:
    """SONIQ 2D scans covering one grid of the plan: axial grids are one z by lateral scan; planes a
    coarse scan of the whole square (its points inside the fine square dropped) and a fine one. The
    coarse scan stops at the last step inside the stage's reach on each side (``reach``)."""
    reach = reach or STAGE_REACH_MM

    def n(lo, hi, step):
        return int(round((hi - lo) / step)) + 1

    def side(ax, half, step):  # -half..half on the step grid, cut back to the stage's reach
        lo = -half + step * math.ceil((max(-half, reach[ax][0]) + half) / step - 1e-9)
        hi = half - step * math.ceil((half - min(half, reach[ax][1])) / step - 1e-9)
        return (round(lo, 4), round(hi, 4))

    if name in ("axial_xz", "axial_yz"):
        g = plan["axial"]
        lat, (z0, z1) = g["lateral_half_mm"], (max(g["z_from_mm"], MIN_Z_MM), g["z_to_mm"])
        z1 = z0 + (n(z0, z1, g["z_step_mm"]) - 1) * g["z_step_mm"]
        a2, fixed = ("x", {"y": 0.0}) if name == "axial_xz" else ("y", {"x": 0.0})
        return [{"tag": "scan", "a1": "z", "r1": (z0, z1), "n1": n(z0, z1, g["z_step_mm"]), "a2": a2,
                 "r2": (-lat, lat), "n2": n(-lat, lat, g["lateral_step_mm"]), "fixed": fixed, "keep": None}]
    if name == "zpeak":
        if z_peak is None:
            raise ValueError("the z_peak plane needs the axial grids first")
        g, z = plan["zpeak"], round(float(z_peak), 1)
    elif name in ("plane11", "post"):
        g, z = plan[name], plan[name]["z_mm"]
    else:
        raise ValueError(name)
    o, i, st = g["outer_half_mm"], g["inner_half_mm"], g["outer_step_mm"]
    rx, ry = side("x", o, st), side("y", o, st)
    return [{"tag": "coarse", "a1": "x", "r1": rx, "n1": n(*rx, st), "a2": "y",
             "r2": ry, "n2": n(*ry, st), "fixed": {"z": float(z)}, "keep": i + 1e-6},
            {"tag": "fine", "a1": "x", "r1": (-i, i), "n1": n(-i, i, g["inner_step_mm"]), "a2": "y",
             "r2": (-i, i), "n2": n(-i, i, g["inner_step_mm"]), "fixed": {"z": float(z)}, "keep": None}]


def _maps_soniq(ctx: Ctx, args, step: Step, plan: dict, st: dict) -> None:
    """maps --mode soniq: per grid, the whole train free-running with one train per 20 ms record
    (compare D), the scope ranged once at the foci's peaks and held, then SONIQ's own 2D scans,
    which integrate each point's record (PII per train = the sum over the foci of I_PA x the pulse).
    A few points per grid are read one record at a time (compare B) as a check on the scan.
    Writes <grid>_soniq.csv (one row per point) and the .snq files; a grid with its csv is done."""
    soniq, tx, preset = ctx.soniq, ctx.tx, ctx.preset
    n = preset.n_foci
    iv = args.d_interval_ms
    d = args.d_cycles * 1000.0 / preset.frequency_khz
    check_free_train(preset, ctx.voltage, d, iv, args.free_train_duty_ok)
    ctx.set_averages(1, gated=False)
    peaks_path = Path(args.session) / "peaks" / "peaks.json"
    peaks = [r for r in json.loads(peaks_path.read_text()) if r["focus"] in args.foci_list] \
        if peaks_path.exists() else []
    if not peaks:
        logger.warning("CHECK: no `peaks` results in this session: each grid is ranged at its centre only, and the "
                       "train's level is not checked against them")
    grids = [g for g in GRID_ORDER if g in args.grids]
    zp = st.get("z_peak_mm")
    n_pts = sum(sc["n1"] * sc["n2"] for g in grids for sc in soniq_scans(g, plan, zp if zp is not None else 35.0))
    logger.info("maps (soniq mode: the train free-running at %.3f ms, %d cycles; SONIQ's own 2D scans): %s; about "
                "%d points, about %.1f h", iv, args.d_cycles, ", ".join(grids), n_pts,
                (n_pts * SONIQ_POINT_S + len(grids) * (len(peaks) + 2) * FREE_POINT_S) / 3600)
    if args.estimate_only:
        return
    step.json("plan.json", plan)
    for g in grids:
        check_abort()
        out_csv = step.path / f"{g}_soniq.csv"
        if out_csv.exists() and not args.redo:
            done_pts = sum(sc["n1"] * sc["n2"] for sc in soniq_scans(g, plan, zp if zp is not None else 35.0))
            logger.info("maps: %s already complete (%d points)", g, done_pts)
            continue
        if g == "zpeak" and zp is None:
            from openlifu_verification import ver14_analysis as va
            zp = va.z_peak_from_axial(step.path, preset, st)
            update_session(Path(args.session), z_peak_mm=zp)
            logger.info("maps: z_peak plane at z = %.1f mm", zp)
        scans = soniq_scans(g, plan, zp)
        for sc in scans:
            for ax, r in ((sc["a1"], sc["r1"]), (sc["a2"], sc["r2"])):
                if ax in STAGE_REACH_MM and (min(r) < STAGE_REACH_MM[ax][0] - 1e-6 or max(r) > STAGE_REACH_MM[ax][1] + 1e-6):
                    raise SystemExit(f"maps: {g} {sc['tag']} scan would take {ax} to {min(r):g}..{max(r):g} mm, past the "
                                     f"stage's reach {STAGE_REACH_MM[ax]}; shrink the plan (--plan)")
            if sc["tag"] == "coarse":
                logger.info("maps: %s: coarse plane covers x %g..%g, y %g..%g mm (the plan asks +/-%g; the stage "
                            "reaches x %g..%g, y %g..%g)", g, *sc["r1"], *sc["r2"], plan[g]["outer_half_mm"],
                            *STAGE_REACH_MM["x"], *STAGE_REACH_MM["y"])
        zs = [z for sc in scans for z in ((sc["r1"] if sc["a1"] == "z" else ()) + (sc["fixed"].get("z"),)) if z]
        centre = {"x": 0.0, "y": 0.0, "z": float(np.mean(zs))}
        prepare_record(ctx, duration_us=d, z_max_mm=max(zs + [r["z_mm"] for r in peaks]), slots=n + 1, interval_ms=iv)
        tb = float(soniq.call("GetScopeTimebase"))
        end_us = float(soniq.call("GetScopeDelay")) + 9 * tb - args.transmit_delay_us
        trains = sum(1 for k in range(2 * (n + 1)) if k * iv * 1e3 + d <= end_us) / (n + 1)
        if tb > D_MAX_TIMEBASE_US or abs(trains - round(trains)) > 1e-6:
            raise SystemExit(f"maps: the record ({tb:g} us/div) holds {trains:.2f} trains at {iv:g} ms; it must hold "
                             f"whole trains at {D_MAX_TIMEBASE_US:g} us/div or less (--d-interval-ms 20/17)")
        prf = (preset.pulse_length_us / d) / (trains * n * preset.pulse_interval_ms * 1e-3)
        soniq.call("SetXdcrPRFHz", prf)
        hv_idle = tx.hv_reading()
        tx.run_free_train(preset, voltage=ctx.voltage, duration_us=d, interval_ms=iv, duty_ok=args.free_train_duty_ok)
        ctx.free_running = True
        logger.info("maps: %s: the train free-running; HV %.2f V before it started (set %.2f V)", g, hv_idle,
                    ctx.voltage)
        step.records, step.meta = [], []
        t_grid = time.perf_counter()
        try:
            # Range once: at each focus's peak (and the grid's centre), the range the strongest record needs,
            # held through the scans (SONIQ's own autoscale stays off). The same records check the level.
            ctx.vdiv = args.vdiv
            ctx.set_vdiv(ctx.vdiv)
            vd, chk, ref_before = [], [], {}
            for r in peaks + [None]:
                pos = centre if r is None else {"x": r["x_mm"], "y": r["y_mm"], "z": r["z_mm"]}
                soniq.move_abs(**pos)
                got, _ = take_free_point(ctx, pos, d, list(range(1, n + 1)), interval_ms=iv,
                                         base={"label": f"{g}_range", "grid": g}, keep=True)
                vd += [x["vdiv"] for x in got]
                if r is None:  # the grid's centre: the reference point, read again after the scans
                    ref_before = {x["focus"]: x["pnp_mpa"] for x in got}
                if r is not None:
                    x = next((x for x in got if x["focus"] == r["focus"]), None)
                    ratio = x["pnp_mpa"] / r["pnp_mpa"] if x else float("nan")
                    chk.append({"grid": g, "focus": r["focus"], "peaks_pnp_mpa": r["pnp_mpa"],
                                "free_pnp_mpa": x["pnp_mpa"] if x else float("nan"), "ratio": ratio,
                                "hv_v": x["hv_v"] if x else float("nan")})
            if chk:
                write_csv(step.path / "free_check.csv", chk, append=True)
                ratios = np.array([c["ratio"] for c in chk], float)
                med = float(np.nanmedian(ratios)) if np.isfinite(ratios).any() else float("nan")
                logger.info("maps: %s: free-running train against `peaks` at each focus's peak: median ratio %.3f "
                            "(range %.3f-%.3f)", g, med, np.nanmin(ratios), np.nanmax(ratios))
                if not abs(med - 1) <= FREE_CHECK_TOL:
                    raise SystemExit(f"STOPPED: the free-running train reads {med:.2f} x the `peaks` level at the "
                                     f"foci's peaks (limit +/-{100 * FREE_CHECK_TOL:.0f} %); see "
                                     "maps/free_check.csv and the HV in the log. Rerun maps to resume.")
            ctx.vdiv = max(vd) if vd else ctx.vdiv
            ctx.set_vdiv(ctx.vdiv)
            fetch_points = int(soniq.call("GetScopePoints"))
            if args.d_points:  # SONIQ's own scans read larger records safely; the spot checks below may not
                soniq.call("SetScopePoints", int(args.d_points[0]))
            logger.info("maps: %s: scope held at %.3g V/div (the strongest record above), %d points per record; "
                        "SONIQ PRF %.2f Hz", g, ctx.vdiv, int(soniq.call("GetScopePoints")), prf)
            rows = []
            for sc in scans:
                check_abort()  # a SONIQ scan runs for minutes and is not interrupted
                start = {sc["a1"]: sc["r1"][0], sc["a2"]: sc["r2"][0], **sc["fixed"]}
                soniq.move_abs(**start)
                hv = tx.hv_reading()
                t0 = time.perf_counter()
                scan = soniq.scan_2d(first_axis=sc["a1"], first_mm=sc["r1"], first_points=sc["n1"],
                                     second_axis=sc["a2"], second_mm=sc["r2"], second_points=sc["n2"],
                                     params=(PARAM_PNP, PARAM_PPP, PARAM_PII), record_waveforms=False)
                dt = time.perf_counter() - t0
                logger.info("maps: %s %s scan: %d points in %.1f min", g, sc["tag"], sc["n1"] * sc["n2"], dt / 60)
                path = (step.path / f"{g}_{sc['tag']}.snq").resolve()
                try:
                    soniq.save_as(str(path))
                except SoniqError as e:
                    logger.error("SONIQ could not save scan %s %s (%s)", g, sc["tag"], e)
                gr = scan["grids"]
                for a, u in enumerate(scan["first_mm"]):
                    for b, w in enumerate(scan["second_mm"]):
                        pos = {sc["a1"]: round(float(u), 4), sc["a2"]: round(float(w), 4), **sc["fixed"]}
                        if sc["keep"] is not None and max(abs(pos["x"]), abs(pos["y"])) <= sc["keep"]:
                            continue  # inside the fine scan
                        pii = float(gr[PARAM_PII][a, b])
                        rows.append({"grid": g, "scan": sc["tag"], "x_mm": pos["x"], "y_mm": pos["y"],
                                     "z_mm": pos["z"], "pii_mj_cm2": pii, "trains_in_record": trains, "pulse_us": d,
                                     "ipa_sum_w_cm2": pii / trains / (d * 1e-3),
                                     "soniq_pnp_mpa": float(gr[PARAM_PNP][a, b]),
                                     "soniq_ppp_mpa": float(gr[PARAM_PPP][a, b]), "vdiv": ctx.vdiv,
                                     "interval_ms": iv, "hv_v": hv, "soniq_file": path.name})
                logger.info("maps: %s %s: %d x %d points in %.1f s (%.2f s per point)", g, sc["tag"], sc["n1"],
                            sc["n2"], dt, dt / (sc["n1"] * sc["n2"]))
            soniq.call("SetScopePoints", fetch_points)
            # Reference point: the grid's centre again, against its reading before the scans. A level
            # change between the two (a bubble on the hydrophone, a drive or scaling change: 14 Dec lost
            # 13.8 dB partway through a map) stops the grid before its results are saved.
            soniq.move_abs(**centre)
            got, _ = take_free_point(ctx, centre, d, list(range(1, n + 1)), interval_ms=iv,
                                     base={"label": f"{g}_ref", "grid": g}, keep=True)
            ref = [{"grid": g, "focus": x["focus"], "before_pnp_mpa": ref_before.get(x["focus"], float("nan")),
                    "after_pnp_mpa": x["pnp_mpa"], "hv_v": x["hv_v"]} for x in got]
            for x in ref:
                x["change_db"] = 20 * np.log10(x["after_pnp_mpa"] / x["before_pnp_mpa"]) \
                    if x["before_pnp_mpa"] > 0 and x["after_pnp_mpa"] > 0 else float("nan")
            write_csv(step.path / "ref_check.csv", ref, append=True)
            ch = np.array([x["change_db"] for x in ref], float)
            ref_db = float(np.nanmedian(ch)) if np.isfinite(ch).any() else float("nan")
            logger.info("maps: %s: reference point (grid centre) after the scans against before: median %+.2f dB "
                        "(range %+.2f to %+.2f)", g, ref_db, np.nanmin(ch), np.nanmax(ch))
            if not abs(ref_db) <= REF_TOL_DB:
                write_csv(step.path / f"{g}_soniq_rejected.csv", rows)
                raise SystemExit(f"STOPPED: maps: {g}: the reference point reads {ref_db:+.2f} dB after the scans against "
                                 f"before them (limit +/-{REF_TOL_DB:g} dB): the measuring chain changed during the "
                                 f"map. Check the hydrophone for bubbles and the drive, then rerun maps to retake "
                                 f"{g} (its points are in {g}_soniq_rejected.csv).")
            # Spot checks: the scan's peak and points spread down to a quarter of it, each read as one
            # record and split per focus (compare B), summed over the foci against the scan.
            strong = sorted((r for r in rows if np.isfinite(r["ipa_sum_w_cm2"])), key=lambda r: -r["ipa_sum_w_cm2"])
            strong = [r for r in strong if r["ipa_sum_w_cm2"] >= 0.25 * strong[0]["ipa_sum_w_cm2"]] if strong else []
            idx = sorted({int(round(v)) for v in np.linspace(0, len(strong) - 1, min(args.d_spot_points, len(strong)))})
            spots = []
            for r in (strong[i] for i in idx):
                pos = {"x": r["x_mm"], "y": r["y_mm"], "z": r["z_mm"]}
                soniq.move_abs(**pos)
                got, _ = take_free_point(ctx, pos, d, list(range(1, n + 1)), interval_ms=iv,
                                         base={"label": f"{g}_spot", "grid": g}, keep=True)
                ipa = [x["ipa_w_cm2"] for x in got if np.isfinite(x["ipa_w_cm2"])]
                one = float(np.sum(ipa)) if len(ipa) == n else float("nan")
                spots.append({"grid": g, "x_mm": pos["x"], "y_mm": pos["y"], "z_mm": pos["z"],
                              "scan_ipa_sum_w_cm2": r["ipa_sum_w_cm2"], "record_ipa_sum_w_cm2": one,
                              "ratio": r["ipa_sum_w_cm2"] / one if one > 0 else float("nan")})
            if spots:
                write_csv(step.path / "spot_check.csv", spots, append=True)
                ratios = np.array([sp["ratio"] for sp in spots], float)
                med = float(np.nanmedian(ratios)) if np.isfinite(ratios).any() else float("nan")
                logger.info("maps: %s: scan against single records at %d points: median %.3f (range %.3f-%.3f)", g,
                            len(spots), med, np.nanmin(ratios), np.nanmax(ratios))
                if not abs(med - 1) <= D_SPOT_TOL:
                    logger.error("CHECK: maps: %s: the scan reads %.3f x the single records (limit +/-%.0f %%); see "
                                 "maps/spot_check.csv", g, med, 100 * D_SPOT_TOL)
            write_csv(out_csv, rows)
            logger.info("maps: %s: %d points in %.1f min", g, len(rows), (time.perf_counter() - t_grid) / 60)
        finally:
            tx.stop()
            ctx.free_running = False
            ctx.loaded = None
            logger.info("maps: %s: HV %.2f V after the train stopped", g, tx.hv_reading())
            if step.records:
                save_records(step.path / f"{g}_soniq_records.npz", step.records, step.meta)
            step.records, step.meta, step.rows = [], [], []


def _map_grid(ctx: Ctx, step: Step, args, g: str, k, pts: list, d: float, free: bool, keep_every: int) -> None:
    """Take one grid's remaining points for focus k (None: every focus per record), appending to its csv."""
    soniq, preset = ctx.soniq, ctx.preset
    stem = f"{g}_train" if k is None else f"{g}_f{k:02d}"
    csv_path = step.path / f"{stem}.csv"
    if args.redo and csv_path.exists():
        csv_path.unlink()
    done = {int(r["point"]) for r in read_csv(csv_path)} if csv_path.exists() else set()
    todo = [(i, p) for i, p in enumerate(pts) if i not in done and p["z"] >= MIN_Z_MM]
    if not todo:
        logger.info("maps: %s already complete", stem)
        return
    logger.info("maps: %s: %d of %d points to take", stem, len(todo), len(pts))
    ctx.vdiv = args.vdiv
    ctx.set_vdiv(ctx.vdiv)
    t0, buf, n_done = time.perf_counter(), [], 0
    t_move = t_rec = 0.0
    step.records, step.meta = [], []
    for i, p in todo:
        if ABORT.is_set() or (_stop_file is not None and _stop_file.exists()):
            write_csv(csv_path, buf, append=True)  # keep the points taken; a rerun resumes after them
            buf = []
            check_abort()
        tm = time.perf_counter()
        soniq.move_abs(**p)
        t_move += time.perf_counter() - tm
        keep = keep_every > 0 and i % keep_every == 0
        extra = {"grid": g, "point": i}
        if free:
            rows, _ = take_free_point(ctx, p, d, list(range(1, preset.n_foci + 1)),
                                      interval_ms=args.free_train_interval_ms,
                                      base={"label": g, **extra}, keep=keep)
        else:
            rows = take_point(ctx, k, p, duration_us=d, label=g, keep=keep, extra=extra)
        t_rec += float(rows[0]["record_s"]) if rows else 0.0
        buf += rows
        n_done += 1
        if len(buf) >= 50 * (preset.n_foci if k is None else 1):
            write_csv(csv_path, buf, append=True)
            buf = []
        if n_done % 100 == 0:
            el = time.perf_counter() - t0
            logger.info("maps: %s: %d/%d points, %.1f min left; per point %.2f s: move %.2f, arm to record and "
                        "fetch %.2f, analysis %.2f", stem, n_done, len(todo),
                        el / n_done * (len(todo) - n_done) / 60, el / n_done, t_move / n_done,
                        t_rec / n_done, (el - t_move - t_rec) / n_done)
    write_csv(csv_path, buf, append=True)
    if step.records:
        n = len(list(step.path.glob(f"{stem}_records*.npz")))
        save_records(step.path / f"{stem}_records{n:02d}.npz", step.records, step.meta)
    step.records, step.meta, step.rows = [], [], []
    logger.info("maps: %s: %d points in %.1f min", stem, n_done, (time.perf_counter() - t0) / 60)


def load_plan(args) -> dict:
    plan = json.loads(json.dumps(DEFAULT_PLAN))
    if args.plan:
        for k, v in json.loads(Path(args.plan).read_text(encoding="utf-8")).items():
            if isinstance(v, dict):
                plan[k].update(v)
            else:
                plan[k] = v
    return plan


# ---------------------------------------------------------------- main
def parse_foci(text: str) -> list[int]:
    out = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


STEPS = ["run", "session", "depth", "align", "acq", "rfcheck", "pickup", "pulse", "train", "peaks", "maps", "timing",
         "compare", "analyze"]
RUN_STEPS = ["session", "depth", "align", "peaks", "maps", "timing", "analyze"]
# What the per-unit run takes from the method-validation session.
METHOD_KEYS = ("acq_ok", "seconds_per_record", "seconds_per_record_by_averages", "seconds_per_train_record",
               "clean_start_margin_us", "switching_settle_us", "rfcheck_ok", "emission_ok",
               "pickup_ok", "pickup_records_needed", "pickup_records_needed_wide", "emission_window_spread_pct",
               "pulse_check_ok", "pulse_fit", "shortfall_us", "train_check_ok", "train_interval_ms")


#: The method-validation results `run` uses unless --method-session names a newer session.
METHOD_FILE = Path(__file__).resolve().parents[1] / "openlifu_verification" / "ver14_method.json"


def import_method(session: Path, method_dir: Path | None = None) -> None:
    """Copy the method-validation results the run relies on into this session: those kept with the
    code, or those of the session folder ``method_dir``."""
    if method_dir is None:
        m = json.loads(METHOD_FILE.read_text(encoding="utf-8"))
        update_session(session, **{k: m[k] for k in METHOD_KEYS if k in m},
                       method_session={"path": f"{METHOD_FILE.name}, from {m['source']}",
                                       **{k: m[k] for k in ("rfcheck_ok", "pickup_ok", "pulse_check_ok",
                                                            "train_check_ok")}})
        logger.info("method results taken from %s, from %s (start margin %.2f us, emission-window spread %.2f %%, "
                    "shortfall %.2f us)", METHOD_FILE.name, m["source"], m["clean_start_margin_us"],
                    m["emission_window_spread_pct"], m["shortfall_us"])
        return
    if not (method_dir / "session.json").exists():
        raise SystemExit(f"--method-session {method_dir}: no session.json there. Give the folder of the session "
                         "where rfcheck, pickup, pulse and train were run (on this PC, e.g. runs\\ver14\\<name>)")
    m = session_state(method_dir)
    missing = [k for k in ("clean_start_margin_us", "rfcheck_ok", "emission_window_spread_pct", "shortfall_us",
                           "train_check_ok") if k not in m]
    if missing:
        raise SystemExit(f"--method-session {method_dir}: no {', '.join(missing)}; run rfcheck, pickup, pulse and "
                         "train there first")
    if not m.get("train_check_ok"):
        raise SystemExit(f"--method-session {method_dir}: its `train` check did not pass, so the maps cannot use "
                         "train mode")
    runs = m.get("steps_run", [])
    update_session(session, **{k: m[k] for k in METHOD_KEYS if k in m},
                   method_session={"path": str(method_dir.resolve()),
                                   "last_step_at": runs[-1]["at"] if runs else None,
                                   "rfcheck_ok": m.get("rfcheck_ok"), "pickup_ok": m.get("pickup_ok"),
                                   "pulse_check_ok": m.get("pulse_check_ok"), "train_check_ok": True})
    logger.info("method results taken from %s (start margin %.2f us, emission-window spread %s %%, shortfall %.2f us)",
                method_dir, m["clean_start_margin_us"], m.get("emission_window_spread_pct"), m["shortfall_us"])


CONNECTION_LOST_EXIT = 75  # a step's exit code when SONIQ's connection was lost: `run` tries it again
RUN_RETRIES = 2            # times `run` repeats a step that lost the connection
RUN_RETRY_WAIT_S = 10.0
RUN_STOPPED = ("If SONIQ is still open, run the same command again: finished steps and maps are kept. If SONIQ closed or "
               "was restarted, its position zero may be lost: set 14 bits in its oscilloscope dialog, check the "
               "position it shows, and run with a new --session name")


def _step_process(name: str, rest: list[str]) -> int:
    """One step as its own program, so it gets a fresh SONIQ DLL. Returns its exit code. Ctrl+C reaches
    the step too; wait for it to switch the transmitter off instead of killing it."""
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), name, *rest])
    stopped = False
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            stopped = True
    if stopped:
        raise KeyboardInterrupt
    return code


def _run_step(name: str, rest: list[str], own_process: bool) -> None:
    """One step of `run`, repeated if SONIQ's connection was lost."""
    for left in range(RUN_RETRIES, -1, -1):
        if own_process:
            code = _step_process(name, rest)
            if code == 0:
                return
            if code == STOPPED_EXIT:
                raise RunAborted(f"stopped by the operator in `{name}`")
            if code != CONNECTION_LOST_EXIT:
                raise SystemExit(f"run stopped in `{name}` (see the message above). {RUN_STOPPED}")
        else:
            try:
                main([name, *rest])
                return
            except SoniqConnectionLost as e:
                logger.error("%s", e)
        if left:
            logger.warning("run: SONIQ's connection was lost in `%s`; trying the step again in %g s (%d more after "
                           "that)", name, RUN_RETRY_WAIT_S, left - 1)
            time.sleep(RUN_RETRY_WAIT_S)
    raise SystemExit(f"run stopped in `{name}`: SONIQ's connection was lost {RUN_RETRIES + 1} times. {RUN_STOPPED}")


def run_all(argv: list[str], args, *, own_process: bool = False) -> None:
    """The VER-14 test on one unit: every per-unit step in order, stopping on a failed set-up check.
    From the command line each step is its own program (``own_process``); the GUI and the tests run them
    in this one."""
    session = Path(args.session)
    (session / STOP_FILE_NAME).unlink(missing_ok=True)  # an old request does not stop a new run
    if args.mode in ("free", "soniq") and not args.free_train_duty_ok:
        n = 16
        d, iv = ((load_plan(args)["pulse_us"], args.free_train_interval_ms) if args.mode == "free" else
                 (args.d_cycles * 1000.0 / 400.0, args.d_interval_ms))
        duty = n * d / ((n + 1) * iv * 1e3)
        if duty > FREE_TRAIN_DUTY + 1e-9:
            raise SystemExit(f"run: maps --mode {args.mode} runs the train at {100 * duty:.1f} % duty, above "
                             f"the {100 * FREE_TRAIN_DUTY:.1f} % agreed for it. Add --free-train-duty-ok "
                             "(or choose --mode train)")
    rest, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
        elif a == "run":
            continue
        elif a == "--method-session":
            skip = True
        elif a.startswith("--method-session="):
            continue
        else:
            rest.append(a)
    for name in RUN_STEPS:
        check_abort()
        st = session_state(session)
        passed = {"session": True, "depth": st.get("depth_ok"), "align": st.get("tilt_ok")}.get(name)
        if name in ("session", "depth", "align") and name in st.get("steps_ok", []) and passed:
            logger.info("run: %s already done in this session; skipped", name)
        else:
            logger.info("run: ---- %s", name)
            _run_step(name, rest, own_process)
        st = session_state(session)
        if name == "session":
            if args.method_session:
                import_method(session, Path(args.method_session))
            elif "method_session" not in st and not args.fake:
                import_method(session)
        if name == "depth" and not st.get("depth_ok"):
            raise SystemExit("run stopped: the depth calibration failed (see depth/log.txt). Check the hydrophone "
                             "and the water, then run the same command again")
        if name == "align" and not st.get("tilt_ok"):
            raise SystemExit("run stopped: the array is tilted more than 1 deg or the tilt could not be measured "
                             "(see align/log.txt). Re-seat the array in its fixture, then run the same command again")
    logger.info("run complete. Open %s and check each acceptance row",
                session / "analysis" / "report.md")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=STEPS)
    p.add_argument("--session", required=True, help="session folder (one per array and mounting)")
    p.add_argument("--preset", default=None, help="the clinical preset settings JSON from the installed release")
    p.add_argument("--fake", action="store_true", help="simulated tank, no hardware")
    p.add_argument("--dll")
    p.add_argument("--host", default="localhost")
    p.add_argument("--frequency-khz", type=float, default=400.0)
    p.add_argument("--transmit-delay-us", type=float, default=sd.TRANSMIT_DELAY_US_400)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--coupling", default="DC 1M")
    p.add_argument("--vdiv", type=float, default=0.05, help="starting V/div (auto-ranged)")
    p.add_argument("--no-autorange-down", dest="autorange_down", action="store_false")
    p.add_argument("--search-mode", choices=["soniq", "points"], default="soniq",
                   help="align/peaks line searches: soniq (default), one focus free-running while SONIQ scans each "
                        "line; points, each point fired and recorded")
    p.add_argument("--trigger-source", default=None)
    p.add_argument("--trigger-level-v", type=float, default=None)
    p.add_argument("--arm-delay-s", type=float, default=1.0)
    p.add_argument("--refire-after-s", type=float, default=1.0)
    p.add_argument("--max-fires", type=int, default=8)
    g = p.add_argument_group("session")
    g.add_argument("--operator", default="")
    g.add_argument("--water-temp-c", type=float, default=None)
    g.add_argument("--water-do-mg-l", type=float, default=None)
    g = p.add_argument_group("depth")
    g.add_argument("--depths", type=float, nargs="+", default=[30.0, 40.0, 50.0],
                   help="distances from the face, mm; reached after a rough-in where the hydrophone is")
    g.add_argument("--depth-voltage", type=float, default=30.0)
    g.add_argument("--depth-duration-us", type=float, default=8.0)
    g.add_argument("--depth-vdiv", type=float, default=0.005)
    g.add_argument("--repeats", type=int, default=16, help="shots per depth")
    g.add_argument("--sos", type=float, default=None)
    g = p.add_argument_group("averaging (SONIQ collects N triggers per record; one fire sends N pulses or trains)")
    g.add_argument("--averages", type=int, default=1,
                   help="triggers SONIQ averages per record (1 = off; the bench trigger jitter, about 150 ns, makes averaging read low)")
    g.add_argument("--search-averages", type=int, default=1, help="averages for the peak line searches")
    g.add_argument("--map-averages", type=int, default=1,
                   help="SONIQ averages per map point (Peter, 10 Dec: averaging is for the fixed-point steps; the maps take single records)")
    g.add_argument("--shot-interval-ms", type=float, default=SHOT_INTERVAL_MS,
                   help="focus mode: pulse spacing while SONIQ averages")
    g.add_argument("--train-repeat-ms", type=float, default=TRAIN_REPEAT_MS,
                   help="train mode: train spacing while SONIQ averages")
    g.add_argument("--soniq-correlation", action="store_true",
                   help="let SONIQ line records up by correlation before averaging (if acq finds jitter)")
    g = p.add_argument_group("acq, rfcheck")
    g.add_argument("--acq-singles", type=int, default=16)
    g.add_argument("--acq-averages", type=int, nargs="+", default=[4, 16])
    g.add_argument("--acq-records", type=int, default=4)
    g.add_argument("--acq-skip-train", action="store_true")
    g.add_argument("--jitter-limit-ns", type=float, default=5.0)
    g.add_argument("--rf-depths", type=float, nargs="+", default=[10.0, 11.0, 13.0, 15.0, 18.0, 22.0, 28.0, 35.0])
    g.add_argument("--rf-foci", type=int, nargs="+", default=[1, 2])
    g.add_argument("--rf-records", type=int, default=16, help="single records for the settle test")
    g.add_argument("--rf-far-z", type=float, default=65.0, help="depth for the settle test")
    g.add_argument("--rf-short-us", type=float, default=10.0, help="pulse for the settle test")
    g.add_argument("--clean-start-margin-us", type=float, default=None,
                   help=f"override the measured clean-window start margin (default {CLEAN_START_MARGIN_US:g} "
                        "until rfcheck)")
    g.add_argument("--clean-end-margin-us", type=float, default=CLEAN_END_MARGIN_US)
    g = p.add_argument_group("pickup (focus 1 on axis, single records, averaged offline)")
    g.add_argument("--pk-depths", type=float, nargs="+", default=[35.0, 50.0, 65.0])
    g.add_argument("--pk-records", type=int, default=32, help="single records per depth")
    g.add_argument("--pk-pulse-us", type=float, default=DEFAULT_PLAN["pulse_us"])
    g.add_argument("--pk-bands", nargs="+", default=["0.05-2.0", "0.05-1.0", "0.3-0.5"],
                   help="band-passes to try, MHz; the first is the reporting band")
    g.add_argument("--pk-max-groups", type=int, default=8, help="disjoint groups per number averaged")
    g.add_argument("--pk-tolerance-pct", type=float, default=2.0)
    g.add_argument("--fake-start-z-mm", type=float, default=None,
                   help="--fake only: where the hydrophone starts, true mm from the face (default 45)")
    g.add_argument("--fake-z-label-off-mm", type=float, default=None,
                   help="--fake only: how far SONIQ's z label is from the true distance (default 0.4)")
    g.add_argument("--fake-droop-pct-per-ms", type=float, default=0.0,
                   help="--fake only: I_PA falls this much per ms through each pulse")
    g = p.add_argument_group("align, pulse, train, peaks")
    g.add_argument("--align-half-mm", type=float, default=6.0)
    g.add_argument("--align-from-here", action="store_true", help="start the search at the current x/y")
    g.add_argument("--skip-tilt", action="store_true",
                   help="re-find the focus-1 peak only and keep the tilt from an earlier align of the same mounting "
                        "(after a SONIQ restart; not after re-mounting the array)")
    g.add_argument("--tilt-depths-mm", type=float, nargs="+", default=[25.0, 40.0, 55.0],
                   help="on-axis foci (focus 1's elements, steered) whose lateral peaks give the tilt")
    g.add_argument("--tilt-half-mm", type=float, default=4.0, help="lateral scan half-width for the tilt foci")
    g.add_argument("--fake-tilt-deg", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="--fake only: tilt the simulated array's axis")
    g.add_argument("--pulse-lengths-us", type=float, nargs="+", default=[20.0, 50.0, 100.0, 200.0, 500.0])
    g.add_argument("--pulse-drift-limit-pct", type=float, default=1.0,
                   help="largest I_PA change through the longest pulse before it counts as drift")
    g.add_argument("--pulse-steady-min-us", type=float, default=50.0,
                   help="shortest pulse judged and fitted; shorter ones are reported only")
    g.add_argument("--pulse-repeats", type=int, default=4, help="averaged records per pulse length")
    g.add_argument("--train-repeats", type=int, default=4, help="averaged records per point and mode")
    g.add_argument("--train-interval-ms", type=float, default=TRAIN_INTERVAL_MS)
    g.add_argument("--train-samples-per-cycle", type=float, default=TRAIN_SAMPLES_PER_CYCLE,
                   help="sampling of the whole-train record (25 = 200k points; SONIQ crashed on that, bench 11 Dec)")
    g.add_argument("--peak-repeats", type=int, default=4, help="averaged records at each focus peak")
    g.add_argument("--foci", default="1-16")
    g = p.add_argument_group("maps")
    g.add_argument("--mode", choices=["soniq", "free", "train", "focus"], default="soniq",
                   help="soniq (default): the train free-running while SONIQ runs its own 2D scans and integrates "
                        "each point's record (compare D, 18 Dec); free: the train free-running, one record per point; "
                        "train: the train fired per point; focus: each focus fired per point")
    g.add_argument("--d-spot-points", type=int, default=5,
                   help="--mode soniq: points per grid also read one record at a time (compare B) as a check")
    g.add_argument("--plan", default=None, help="JSON overriding parts of the default scan plan")
    g.add_argument("--grids", nargs="+", default=list(GRID_ORDER), choices=list(GRID_ORDER))
    g.add_argument("--redo", action="store_true", help="retake what is already saved")
    g = p.add_argument_group("timing")
    g.add_argument("--timing-preset", default=None,
                   help="the research lowv preset (default: beside the clinical one in the release package)")
    g.add_argument("--timing-arm-delay-s", type=float, default=1.0,
                   help="wait after arming before firing when a timing record is retaken; grows to 2.5 times this "
                        "(keep it to 1 s or so: SONIQ gives up about 5 s after arming)")
    g.add_argument("--timing-spc-pulses", type=float, default=0.3,
                   help="samples per carrier cycle over the few-pulse record (about 120 kS/s, 60k points)")
    g.add_argument("--timing-spc-train", type=float, default=0.0377,
                   help="samples per carrier cycle over the whole-train record (about 15 kS/s, 30k points)")
    g = p.add_argument_group("compare (map methods A, B, C on a small x-y grid)")
    g.add_argument("--cmp-methods", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C", "D"])
    g.add_argument("--d-points", "--cmp-d-points", type=int, nargs="+", default=None,
                   help="D (compare): scope points per record, one scan each (default: SONIQ's; maps use the first)")
    g.add_argument("--d-interval-ms", "--cmp-d-interval-ms", type=float, default=20.0 / 17,
                   help="D and maps --mode soniq: slot interval; 17 slots must fill SONIQ's 20 ms record (20/17 ms)")
    g.add_argument("--d-cycles", "--cmp-d-cycles", type=int, default=39,
                   help="D and maps --mode soniq: cycles per pulse; 39 keeps 16 pulses in 20 ms inside the agreed "
                        "7.8 %% duty")
    g.add_argument("--cmp-d-record", type=int, nargs="+", default=[0, 1], choices=[0, 1],
                   help="D: SONIQ's Record Waveforms off (0) and/or on (1), one scan each")
    g.add_argument("--cmp-half-mm", type=float, default=4.0)
    g.add_argument("--cmp-step-mm", type=float, default=2.0)
    g.add_argument("--cmp-z", type=float, default=None, help="grid depth, mm (default: focus 1's preset depth)")
    g.add_argument("--cmp-centre", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"))
    g.add_argument("--keep-every-cmp", type=int, default=1, help="keep the raw record of every Nth point (A, B)")
    g.add_argument("--free-focus-interval-ms", type=float, default=FREE_FOCUS_MIN_INTERVAL_MS)
    g.add_argument("--free-train-interval-ms", type=float, default=FREE_TRAIN_INTERVAL_MS)
    g.add_argument("--cmp-tag", default="", help="write compare_<tag> instead of compare (keeps earlier runs)")
    g.add_argument("--free-train-duty-ok", action="store_true",
                   help="allow a free-running train above the agreed 7.8 %% duty (a shorter interval or longer pulse)")
    g = p.add_argument_group("run")
    g.add_argument("--method-session", default=None,
                   help="method-validation session folder whose acq/rfcheck/pickup/pulse/train results this run uses "
                        "(default: those kept with the code, openlifu_verification/ver14_method.json)")
    g.add_argument("--keep-every", type=int, default=None,
                   help="keep the raw record of every Nth point (default 20 in train mode, 1 in focus mode; 0 none)")
    g.add_argument("--estimate-only", action="store_true")
    g = p.add_argument_group("analyze")
    g.add_argument("--balance-power-w", type=float, default=None, help="P_120 from the balance steps")
    g.add_argument("--spec2", default=str(ROOT / "docs" / "ver14_spec2_nominal.json"))
    g.add_argument("--uncertainty", default=str(ROOT / "docs" / "ver14_uncertainty_budget.json"))
    g.add_argument("--mirror", action="store_true",
                   help="fill foci missing from focus-mode maps from their mirror partner")
    p.add_argument("--allow-low-bits", action="store_true",
                   help="keep going when the scope digitizes below 12 bits (otherwise the step stops at its first record)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def require_released_preset(args, st: dict) -> None:
    """A real session measures the released preset file itself. The copy kept with this code is
    for the simulator and the tests."""
    if args.fake:
        return
    path = args.preset or st.get("preset_path")
    if not path or Path(path).resolve() == BUNDLED_PRESET.resolve():
        raise SystemExit("pass --preset <file>: the clinical preset from the installed release "
                         "(preset_settings\\clinical\\diathermy_soft_tissue\\diathermy_soft_tissue_settings.json). "
                         "The copy kept with this code is for the simulator and the tests only")
    if not Path(path).is_file():
        raise SystemExit(f"--preset: there is no file {path}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.allow_full_drive = True  # VER-14 drives at the preset's own voltage; check_* guard it
    args.foci_list = parse_foci(args.foci)
    sd.STOP_BELOW_BITS = None if args.allow_low_bits else 12
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    session = Path(args.session)
    session.mkdir(parents=True, exist_ok=True)
    global _stop_file
    _stop_file = session / STOP_FILE_NAME
    if args.step in ("run", "session"):
        require_released_preset(args, session_state(session))
    if args.step == "run":
        return run_all(list(sys.argv[1:] if argv is None else argv), args, own_process=argv is None)
    if args.step == "analyze":
        from openlifu_verification import ver14_analysis as va
        return va.analyze(session, balance_power_w=args.balance_power_w, spec2_path=args.spec2,
                          budget_path=args.uncertainty, mirror=args.mirror)
    st = session_state(session)
    if not args.fake and not (args.preset or st.get("preset_path")):
        raise SystemExit(f"{args.session} has no preset yet: run the session step first, with --preset <file>")
    preset = load_preset(args.preset or st.get("preset_path"))
    if st.get("preset_sha256") not in (None, preset.sha256):
        raise SystemExit("this session was started with a different preset file (sha256 differs)")
    step = Step(session, f"{args.step}_{args.cmp_tag}" if args.step == "compare" and args.cmp_tag else args.step,
                args)
    step.json(f"args_{datetime.now():%Y%m%d-%H%M%S}.json", vars(args))
    world = FakePresetWorld(args) if args.fake else None
    if args.fake and st.get("fake_stage"):
        world.soniq.pos.update({int(k): v for k, v in st["fake_stage"]["pos"].items()})
        world.soniq.label_off.update({int(k): v for k, v in st["fake_stage"]["label_off"].items()})
    soniq = SoniqClient(world.soniq) if args.fake else SoniqClient(dll_path=args.dll, host=args.host)
    finished = False
    try:
        with soniq:
            soniq.call("SetXdcrFreqMHz", args.frequency_khz / 1000.0)
            v_per_mpa = soniq.call("GetHydrophoneVperMPa")
            if not v_per_mpa or not np.isfinite(v_per_mpa):
                raise SoniqError("SONIQ reports no hydrophone sensitivity at this frequency")
            info = soniq.info()
            tx = FakePresetTransmitter(args, world) if args.fake else PresetTransmitter(args)
            with tx:
                fn = {"session": step_session, "depth": step_depth, "align": step_align, "acq": step_acq,
                      "pulse": step_pulse, "rfcheck": step_rfcheck, "pickup": step_pickup, "train": step_train,
                      "peaks": step_peaks,
                      "maps": step_maps, "timing": step_timing, "compare": step_compare}[args.step]
                try:
                    check_tilt(args.step, st)
                    fn((soniq, tx, preset, v_per_mpa, info), args, step)
                    finished = True
                finally:
                    tx.stop()
    finally:
        step.close()
        st = session_state(session)
        extra = {}
        if args.fake:  # the fake stage keeps its place between steps, as the real one does
            extra["fake_stage"] = {"pos": world.soniq.pos, "label_off": world.soniq.label_off}
        if finished:
            extra["steps_ok"] = sorted(set(st.get("steps_ok", [])) | {args.step})
        update_session(session, steps_run=st.get("steps_run", []) + [
            {"step": args.step, "at": datetime.now().isoformat(timespec="seconds")}], **extra)


if __name__ == "__main__":
    try:
        main()
    except SoniqConnectionLost as e:
        logger.error("STOPPED: %s", e)
        sys.exit(CONNECTION_LOST_EXIT)
    except RunAborted:
        sys.exit(STOPPED_EXIT)
