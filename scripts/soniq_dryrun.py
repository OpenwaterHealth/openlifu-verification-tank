"""Bench dry run: drive the AIMS III tank through SONIQ, fire the Valdara
array from the SDK, capture single shots and clean them with the
verification-tank method.

Each step answers one question. Run them in order the first time
(see docs/soniq_dryrun.md):

  align    Continuous low-voltage output so you can line up the hydrophone
           with SONIQ's own Search / Align Beam (SONIQ stays unlocked).
  info     Can we connect to SONIQ and read its setup?       (no motion, no output)
  config   Does SONIQ take and keep our scope settings?      (no motion, no output)
  move     Can we move the hydrophone and read it back?      (motion, no output)
  arm      Does arm-then-fire catch a single pulse?          (output, low voltage)
  depth    Does the plane-wave arrival give the depth?       (output, low voltage)
  shot     Do cleaned values match SONIQ's on the same data? (output)
  foci     Can we fire the 16 foci one shot each?            (output)
  line     Does a scripted line agree with SONIQ's 1D scan?  (motion + output)
  analyze  Re-run the cleaning on a saved step folder.       (offline)

Add --fake to rehearse any step with a simulated SONIQ and array.

Every step writes a folder under --out with log.txt, info.json and, for
steps that capture, shots.npz (raw volts + settings for every record),
results.csv and PNG plots.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np


def _ensure_picosdk_importable():
    """The package imports its PicoScope driver at import time. On the AIMS PC
    SONIQ owns the PicoScope and the 64-bit PicoSDK may not be installed; this
    script never opens the scope directly, so stub the driver if it is missing."""
    try:
        import picosdk.ps5000a  # noqa: F401
    except Exception as e:  # noqa: BLE001
        stub = types.ModuleType("picosdk.ps5000a")
        from unittest.mock import MagicMock
        stub.ps5000a = MagicMock(name="ps5000a-unavailable")
        sys.modules["picosdk.ps5000a"] = stub
        logging.getLogger(__name__).info(
            "PicoSDK driver not loadable (%s); stubbed - SONIQ owns the scope.", e)


_ensure_picosdk_importable()

from openlifu_verification.arrival_time import find_first_arrival_us  # noqa: E402
from openlifu_verification.pulse_align import align_pulse_traces  # noqa: E402
from openlifu_verification.soniq_client import (  # noqa: E402
    MAX_FETCH_POINTS, PARAM_PNP, PARAM_PPP, FakeSoniq, ScopeConfig, SoniqClient, SoniqError, Waveform,
    capture_shot)
from openlifu_verification.soniq_shot import (  # noqa: E402
    ShotTiming, analyze_shot, plot_shot, effective_bits, pickup_onset_us)

logger = logging.getLogger("soniq_dryrun")

TRANSMIT_DELAY_US_400 = 114.3   # trigger -> emission, verification tank, 400 kHz
SOS_DEFAULT = 1490.0            # m/s, as the tank's set_focus uses
LONG_PULSE_US = 1000.0
HIGH_VOLTAGE = 20.0


# ---------------------------------------------------------------- helpers
def ring_foci(radius_mm: float, z_mm: float, n_ring: int) -> list[tuple[float, float, float]]:
    """Centre focus plus ``n_ring`` foci evenly on a circle (the diathermy wheel geometry)."""
    pts = [(0.0, 0.0, z_mm)]
    for k in range(n_ring):
        a = 2 * math.pi * k / n_ring
        pts.append((radius_mm * math.cos(a), radius_mm * math.sin(a), z_mm))
    return pts


#: SONIQ's scope timebases (us/div): it snaps any other value to a nearby one, sometimes
#: downward (bench 9 Dec: 29.3 -> 20, 11.5 -> 10), which cuts the end off the record.
TIMEBASES_US = tuple(m * 10.0 ** e for e in range(-2, 6) for m in (1, 2, 5))  # to 500 ms/div (timing)


def set_record(soniq: SoniqClient, *, start_em_us: float, stop_em_us: float,
               transmit_delay_us: float, freq_kHz: float, samples_per_cycle: int = 40) -> dict:
    """Place SONIQ's record over [start, stop] us of the emission frame.

    The record spans delay - TB .. delay + 9 TB from the trigger (manual 5.7). TB is the
    smallest of SONIQ's 1-2-5 timebases that covers the span; what SONIQ then reports is
    checked to cover [start, stop].
    """
    need = (stop_em_us - start_em_us) / 10.0
    tb = min((v for v in TIMEBASES_US if v >= need * (1 - 1e-9)), default=TIMEBASES_US[-1])
    delay = start_em_us + transmit_delay_us + tb
    points = int(math.ceil(10 * tb * freq_kHz / 1000.0 * samples_per_cycle))
    max_pts = soniq.call("GetScopeMaxPoints")
    points = int(min(max(points, 1000), max_pts))
    if points > MAX_FETCH_POINTS:
        # Larger records have crashed SONIQ when read back: take fewer, if still fine enough to measure.
        per_cycle = MAX_FETCH_POINTS / (10 * tb * freq_kHz / 1000.0)
        if per_cycle < min(8.0, samples_per_cycle):
            raise SoniqError(f"a {10 * tb / 1000:g} ms record needs {points} points for {samples_per_cycle} samples a "
                             f"cycle; at most {MAX_FETCH_POINTS} can be read back safely ({per_cycle:.1f} a cycle). "
                             "Use a shorter record")
        logger.info("record: %d points capped to %d (%.1f samples a cycle): larger records have crashed SONIQ",
                    points, MAX_FETCH_POINTS, per_cycle)
        points = MAX_FETCH_POINTS
    soniq.call("SetScopeTimebase", tb)
    soniq.call("SetScopeDelay", delay)
    soniq.call("SetScopePoints", points)
    got = {"timebase_us": soniq.call("GetScopeTimebase"), "delay_us": soniq.call("GetScopeDelay"),
           "points": soniq.call("GetScopePoints")}
    logger.info("record: emission %.1f..%.1f us -> timebase %g us/div, delay %.2f us, %d points "
                "(SONIQ has %s)", start_em_us, stop_em_us, tb, delay, points, got)
    lo = got["delay_us"] - got["timebase_us"] - transmit_delay_us
    hi = got["delay_us"] + 9 * got["timebase_us"] - transmit_delay_us
    if lo > start_em_us + 0.5 or hi < stop_em_us - 0.5:
        raise SoniqError(f"SONIQ's record covers {lo:.1f}..{hi:.1f} us of the emission, not the "
                         f"{start_em_us:.1f}..{stop_em_us:.1f} us asked for (timebase {got['timebase_us']:g} us/div)")
    return got


class StepDir:
    def __init__(self, root: Path, step: str):
        self.path = root / f"{datetime.now():%Y%m%d-%H%M%S}_{step}"
        self.path.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(self.path / "log.txt", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(fh)
        self._fh = fh
        self.shots: list[dict] = []
        self.rows: list[dict] = []

    def json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8")

    def add_shot(self, wf: Waveform, meta: dict) -> None:
        self.shots.append({"volts": wf.volts, "meta": {
            **meta, "timebase_us": wf.timebase_us, "delay_us": wf.delay_us,
            "volts_per_div": wf.volts_per_div, "offset_to_first_div_us": wf.offset_to_first_div_us,
            "soniq_params": wf.soniq_params}})

    def save(self) -> None:
        if self.shots:
            np.savez_compressed(self.path / "shots.npz",
                                **{f"v{i:05d}": s["volts"] for i, s in enumerate(self.shots)},
                                meta=json.dumps([s["meta"] for s in self.shots], default=_jsonable))
        if self.rows:
            keys = list(dict.fromkeys(k for r in self.rows for k in r))
            with open(self.path / "results.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.rows)
        logger.info("Saved %s", self.path)
        logging.getLogger().removeHandler(self._fh)
        self._fh.close()


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _summary(rows: list[dict], key: str) -> str:
    vals = np.array([r[key] for r in rows if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])])
    if not vals.size:
        return f"{key}: no values"
    med, rng = np.median(vals), vals.max() - vals.min()
    # A percentage spread means nothing for values that sit near zero (baseline, offsets).
    spread = (f"spread {100 * rng / abs(med):.2f} %" if abs(med) > rng
              else f"range {rng:.4g}")
    return f"{key}: median {med:.4g}, min {vals.min():.4g}, max {vals.max():.4g}, {spread} (n={vals.size})"


# ---------------------------------------------------------------- transmitter
class Transmitter:
    """The Valdara array through VerificationTank (research firmware only)."""

    def __init__(self, args):
        from openlifu_verification import VerificationTank
        self.args = args
        self.tank = VerificationTank(frequency=args.frequency_khz, use_picoscope=False,
                                     num_modules=1, calibration_path=None, use_calibration=False)

    def __enter__(self):
        self.tank.__enter__()
        lifu = self.tank.lifu
        info = {}
        try:
            info["tx_firmware"] = lifu.txdevice.get_version()
        except Exception as e:  # noqa: BLE001
            info["tx_firmware"] = f"error: {e}"
        try:
            info["console_firmware"] = lifu.hvcontroller.get_version()
        except Exception as e:  # noqa: BLE001
            info["console_firmware"] = f"error: {e}"
        from openlifu_verification.device_info import read_lifu_identity
        info["identity"] = read_lifu_identity(lifu)  # serial numbers from each device's user config
        self.info = info
        logger.info("Transmitter: %s", info)
        return self

    def __exit__(self, *exc):
        self.tank.__exit__(*exc)

    def configure(self, *, voltage: float, duration_us: float, focus, trigger_mode: str = "single",
                  interval_ms: float = 20.0) -> dict:
        _guard(self.args, voltage, duration_us)
        resolved = self.tank.apply_pulse(frequency_kHz=self.args.frequency_khz, voltage=voltage,
                                         duration_usec=duration_us, interval_msec=interval_ms,
                                         pulse_count=1, trigger_mode=trigger_mode)
        self.set_focus(focus)
        self.tank.enable_hv_output(wait=True)
        return resolved

    def set_focus(self, focus) -> None:
        self.tank.set_focus(*focus)

    def fire(self) -> None:
        self.tank.run_trigger()

    def start_continuous(self) -> None:
        self.tank.lifu.txdevice.start_trigger()

    def stop(self) -> None:
        try:
            self.tank.lifu.txdevice.stop_trigger()
        except Exception as e:  # noqa: BLE001
            logger.warning("stop_trigger: %s", e)

    def timing(self, focus, hydrophone, duration_us: float) -> ShotTiming:
        if focus[2] > 1e5:  # plane wave
            z = hydrophone[2]
            a = z * 1e-3 / SOS_DEFAULT * 1e6
            return ShotTiming(duration_us, a, a, 0.0)
        first, last, max_delay = self.tank.focus_timing_us(*focus, hydrophone_mm=hydrophone)
        return ShotTiming(duration_us, first, last, max_delay)

    @property
    def transmit_delay_us(self) -> float:
        return self.args.transmit_delay_us


def _guard(args, voltage: float, duration_us: float) -> None:
    if (voltage > HIGH_VOLTAGE or duration_us > LONG_PULSE_US) and not args.allow_full_drive:
        raise SystemExit(f"{voltage:g} V / {duration_us:g} us is above the dry-run limits "
                         f"({HIGH_VOLTAGE:g} V, {LONG_PULSE_US:g} us). Add --allow-full-drive once "
                         "the low-voltage steps pass and the HNR-500 exposure limit allows it.")


# ---------------------------------------------------------------- fake hardware
class FakeWorld:
    """Simulated array + hydrophone for --fake rehearsals (SONIQ position = array frame)."""

    def __init__(self, args, v_per_mpa=0.05):
        self.args = args
        self.v_per_mpa = v_per_mpa
        g = (np.arange(8) - 3.5) * 5.0
        xx, yy = np.meshgrid(g, g)
        self.elements = np.stack([xx.ravel(), yy.ravel(), np.zeros(64)], axis=1)
        self.state = {"focus": (0.0, 0.0, 33.0), "voltage": 10.0, "duration": 50.0}
        self.soniq = FakeSoniq(self.signal, v_per_mpa=v_per_mpa)
        self.soniq.pos = {0: 0.3, 1: -0.2, 2: 31.6}  # hydrophone a little off the focus
        # Noise is drawn per sample, so a record of another length gets other noise; at 8 repeats the
        # depth pick moves +-0.25 mm with the draw. Seed 1 (seeds 1-3 checked 9 Dec; 0 sat at the edge).
        self.rng = np.random.default_rng(1)
        #: amplitude (V) of the decaying offset left behind the transmit pickup
        self.tail_v = 0.0

    def focus_timing_us(self, x, y, z, hydrophone_mm=None):
        focus = np.array([x, y, z])
        h = focus if hydrophone_mm is None else np.asarray(hydrophone_mm, float)
        tof_f = np.linalg.norm(focus - self.elements, axis=1) / SOS_DEFAULT * 1e3
        tof_h = np.linalg.norm(h - self.elements, axis=1) / SOS_DEFAULT * 1e3
        arr = tof_f.max() - tof_f + tof_h
        return float(arr.min()), float(arr.max()), float(tof_f.max() - tof_f.min())

    def signal(self, t_trig, pos):
        s = self.state
        td = self.args.transmit_delay_us
        f = self.args.frequency_khz / 1000.0  # cycles per us
        h = np.array([pos["x"], pos["y"], pos["z"]])
        fx, fy, fz = s["focus"]
        if fz > 1e5:
            amp, (a0, a1, md) = 0.02 * s["voltage"], (h[2] / SOS_DEFAULT * 1e3,) * 2 + (0.0,)
        else:
            d2 = (h[0] - fx) ** 2 + (h[1] - fy) ** 2
            amp = 0.05 * s["voltage"] * math.exp(-d2 / (2 * 2.5 ** 2))
            a0, a1, md = self.focus_timing_us(fx, fy, fz, hydrophone_mm=h)
        D = s["duration"]
        t = t_trig - td
        ramp = 1.5  # us: ring-up/down of a few cycles, like the array
        env = np.clip((t - a0) / ramp, 0, 1) * np.clip((a1 + D - t) / ramp, 0, 1)
        ph = 2 * np.pi * f * (t - a0)
        p = amp * env * (np.sin(ph) + 0.03 * (1 - np.cos(2 * ph)))  # mild +PPP asymmetry
        v = p * self.v_per_mpa
        tx = (t >= 0) & (t <= D + md)
        v = v + tx * 0.004 * np.sin(2 * np.pi * 2.0 * t)  # transmit pickup
        # slowly decaying offset the firing step leaves behind the pickup
        v = v + self.tail_v * (t >= 0) * np.exp(-np.clip(t - D - md, 0, None) / 25.0)
        v = v + 0.003 + self.rng.normal(0, 2e-4, t.size)  # DC offset + noise
        return v


class FakeTransmitter(Transmitter):
    def __init__(self, args, world: FakeWorld):  # noqa: D401 - no SDK
        self.args = args
        self.world = world
        self.info = {"tx_firmware": "fake", "console_firmware": "fake",
                     "identity": {"console": {"sn": "FAKE-CONSOLE", "hwid": "", "fw": "fake"},
                                  "modules": [{"module": m, "sn": f"FAKE-TXM{m}", "hwid": "", "fw": "fake"}
                                              for m in range(2)]}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def configure(self, *, voltage, duration_us, focus, trigger_mode="single", interval_ms=20.0):
        _guard(self.args, voltage, duration_us)
        self.world.state.update(voltage=voltage, duration=duration_us, focus=tuple(focus))
        return {"voltage": voltage, "duration_usec": duration_us, "trigger_mode": trigger_mode}

    def set_focus(self, focus):
        self.world.state["focus"] = tuple(focus)

    def fire(self):
        self.world.soniq.fire()

    def start_continuous(self):
        pass

    def stop(self):
        pass

    def timing(self, focus, hydrophone, duration_us):
        if focus[2] > 1e5:
            a = hydrophone[2] / SOS_DEFAULT * 1e3
            return ShotTiming(duration_us, a, a, 0.0)
        return ShotTiming(duration_us, *self.world.focus_timing_us(*focus, hydrophone_mm=hydrophone))


# ---------------------------------------------------------------- steps
def _hydrophone_in_array_frame(soniq: SoniqClient, args) -> tuple[float, float, float]:
    p = soniq.position()
    return (p["x"] - args.x0, p["y"] - args.y0, p["z"])


def _shoot(soniq, tx, out: StepDir, *, focus, label: str, repeats: int, v_per_mpa: float,
           hydrophone=None, extra: dict | None = None) -> list[dict]:
    args = out.args
    hydrophone = hydrophone or _hydrophone_in_array_frame(soniq, args)
    timing = tx.timing(focus, hydrophone, args.duration_us)
    rows, records, onsets = [], [], []
    for k in range(repeats):
        wf, cap = capture_fresh(soniq, tx, args, args.duration_us)
        records.append(wf.volts)
        onsets.append(cap["pickup_onset_us"])
        if k == 0:
            _check_resolution(wf)
        res, arrays = analyze_shot(wf, timing, transmit_delay_us=args.transmit_delay_us,
                                   frequency_kHz=args.frequency_khz, v_per_mpa=v_per_mpa)
        row = {"label": label, "repeat": k, "focus_x": focus[0], "focus_y": focus[1],
               "focus_z": focus[2], "hyd_x": hydrophone[0], "hyd_y": hydrophone[1],
               "hyd_z": hydrophone[2], "fires": cap["fires"], "record_s": round(cap["record_s"], 3),
               "pickup_onset_us": cap["pickup_onset_us"],
               **{k2: v for k2, v in res.as_dict().items() if k2 != "flags"},
               "flags": "; ".join(res.flags), **(extra or {})}
        rows.append(row)
        out.rows.append(row)
        out.add_shot(wf, {"label": label, "repeat": k, "focus": focus, "hydrophone": hydrophone,
                          "timing": timing.__dict__, "capture": cap})
        if k == 0:
            plot_shot(arrays, res, out.path / f"{label}.png", title=label)
        if res.flags:
            logger.warning("%s #%d: %s", label, k, "; ".join(res.flags))
    soniq.idle()  # Auto while the next point is set up
    # No pickup CHECK here: with long pulses on 20 mV/div the single-record
    # estimate hops between cycles of the switching ripple (bench, 8 Dec:
    # -8.95..+3.93 us in a line). The depth step's short-pulse check is the one
    # that holds (0.00 us, spread under 0.2 us); the values stay in the rows.
    logger.debug("%s: pickup onsets %s", label, onsets)
    _check_identical(records, label)
    return rows


def step_info(soniq, args, out: StepDir):
    info = soniq.info()
    out.json("info.json", info)
    for k, v in info.items():
        logger.info("%-24s %s", k, v)
    problems = []
    if not str(info["soniq_version"]).startswith(("5.3", "5.4", "5.5", "6")):
        problems.append(f"SONIQ version {info['soniq_version']}: async calls need 5.3+ (not used here)")
    if not info["scope_connected"]:
        problems.append("scope not connected")
    if not info["hydrophone_table_valid"]:
        problems.append("no tabular hydrophone calibration loaded (Setup / Measurement Setup / Load Text)")
    if info["hydrophone_inverted"]:
        problems.append("hydrophone Inverted is ON (config step turns it off)")
    for p in problems:
        logger.warning("CHECK: %s", p)
    logger.info("info: %s", "OK" if not problems else f"{len(problems)} item(s) to check")


def scope_config_from_args(args) -> ScopeConfig:
    return ScopeConfig(channel=args.channel, coupling=args.coupling, volts_per_div=args.vdiv,
                       timebase_us=10.0, delay_us=args.transmit_delay_us, points=10000,
                       trigger_source=args.trigger_source, trigger_level_v=args.trigger_level_v)


def step_config(soniq, args, out: StepDir):
    rb = soniq.configure(scope_config_from_args(args), freq_MHz=args.frequency_khz / 1000.0,
                         prf_Hz=1000.0 / 20.0)
    out.json("scope_readback.json", rb)
    soniq.call("SaveScopeSettings", str(out.path / "scope_settings.txt"))
    for m in rb["mismatches"]:
        logger.warning("MISMATCH %s", m)
    logger.info("config: %s; sensitivity at %.3f MHz = %.5g V/MPa", "OK" if not rb["mismatches"]
                else f"{len(rb['mismatches'])} mismatch(es)", rb["xdcr_freq_MHz"], rb["hydrophone_V_per_MPa"])


def step_move(soniq, args, out: StepDir):
    start = soniq.position()
    logger.info("start position %s", start)
    rows = []
    for ax in args.axes:
        for d in (args.step_mm, -args.step_mm):
            t0 = time.perf_counter()
            p = soniq.move_rel(**{ax: d})
            rows.append({"axis": ax, "delta_mm": d, **{f"pos_{k}": v for k, v in p.items()},
                         "move_s": round(time.perf_counter() - t0, 3)})
            logger.info("move %s %+g -> %s (%.2f s)", ax, d, p, rows[-1]["move_s"])
    end = soniq.position()
    err = max(abs(end[k] - start[k]) for k in start)
    out.rows.extend(rows)
    logger.info("move: return error %.4f mm -> %s", err, "OK" if err <= 0.02 else "CHECK")


def _prepare_shot_scope(soniq, args, *, z_mm: float, duration_us: float, long_tail: bool = False):
    soniq.configure(scope_config_from_args(args), freq_MHz=args.frequency_khz / 1000.0, prf_Hz=50.0)
    tof = z_mm * 1e-3 / SOS_DEFAULT * 1e6
    if long_tail:
        start, stop = duration_us - 40.0, duration_us + tof + 80.0
    else:
        start, stop = -20.0, duration_us + tof + 60.0
    return set_record(soniq, start_em_us=start, stop_em_us=stop,
                      transmit_delay_us=args.transmit_delay_us, freq_kHz=args.frequency_khz)


def step_arm(soniq, tx, args, out: StepDir, v_per_mpa):
    h = _hydrophone_in_array_frame(soniq, args)
    _prepare_shot_scope(soniq, args, z_mm=h[2], duration_us=args.duration_us)
    focus = (0.0, 0.0, 1e6)
    tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=focus)
    for delay in args.arm_delays:
        args.arm_delay_s = delay
        try:
            rows = _shoot(soniq, tx, out, focus=focus, label=f"arm_{delay:g}s", repeats=args.repeats,
                          v_per_mpa=v_per_mpa, extra={"arm_delay_s": delay})
        except SoniqError as e:
            logger.error("arm delay %.3f s: %s", delay, e)
            out.rows.append({"label": f"arm_{delay:g}s", "arm_delay_s": delay, "fires": -1,
                             "flags": f"capture failed: {e}"})
            continue
        fires = [r["fires"] for r in rows]
        logger.info("arm delay %.3f s: fires per record %s", delay, fires)
    ok = [d for d in args.arm_delays
          if all(r["fires"] == 1 for r in out.rows if r.get("arm_delay_s") == d)]
    logger.info("arm: shortest delay with one fire per record: %s", min(ok) if ok else "none - CHECK")


PICKUP_TOL_US = 0.7
ZERO_WINDOW_US = 4.0  # quiet stretch after the skip used to level the trace (as verificationtank)


def capture_fresh(soniq, tx, args, duration_us: float):
    """capture_shot (which refuses empty, flat and repeated records), plus
    where the transmit pickup starts in the emission frame.

    The pickup is electrical, so it should start at 0 us at any depth. The
    single-shot estimate wanders by about a microsecond (bench, 8 Dec: +0.76
    to +1.00 us on fresh 14-bit records at 20 mm), so it is not a test of
    freshness; callers report the median over repeats as a transmit-delay check.
    """
    wf, cap = capture_shot(soniq, tx.fire, arm_delay_s=args.arm_delay_s,
                           refire_after_s=args.refire_after_s, max_fires=args.max_fires)
    t = wf.time_from_trigger_us() - args.transmit_delay_us
    cap["pickup_onset_us"] = pickup_onset_us(t, wf.volts, duration_us)
    return wf, cap


def _check_pickup(onsets, what: str) -> float:
    """Log the median pickup start over repeats; CHECK when it is off 0. Returns the median."""
    on = np.asarray([o for o in onsets if np.isfinite(o)])
    if not on.size:
        return float("nan")
    med = float(np.median(on))
    logger.info("%s: transmit pickup starts at %+.2f us (median of %d; range %+.2f..%+.2f)",
                what, med, on.size, on.min(), on.max())
    if abs(med) > PICKUP_TOL_US:
        logger.warning("CHECK: %s: the transmit pickup starts %+.2f us from emission. If every "
                       "depth shows the same shift, --transmit-delay-us is off by that much",
                       what, med)
    return med


def _depth_skip_us(dur_us: float, tof_guess_us: float) -> float:
    """Start of the arrival search: clear of the transmit pickup, but before the arrival.

    The pickup stops when the last element stops (dur_us); 6 us more clears the
    ring of the pickup when the arrival is late enough, else stop 4 us short
    of the expected arrival (never less than 1 us after transmit ends).
    """
    return max(dur_us + 1.0, min(dur_us + 6.0, tof_guess_us - 4.0))


def _measure_arrival(soniq, tx, args, out: StepDir, *, z_label: float, dur: float, c_guess: float,
                     rough_max_mm: float | None = None):
    """Plane-wave shots at the current position; returns (arrival result, t, mean trace, skip).

    rough_max_mm: SONIQ's z is not trusted. The record runs to that distance, the search starts
    just clear of the pickup, and the trace is not levelled on a quiet stretch (which needs to know
    where the arrival is). Good to about a period: enough to know where the hydrophone is."""
    if rough_max_mm is not None:
        tof_guess = rough_max_mm * 1e-3 / c_guess * 1e6
        set_record(soniq, start_em_us=-20.0, stop_em_us=tof_guess + 10.0 + dur,
                   transmit_delay_us=args.transmit_delay_us, freq_kHz=args.frequency_khz)
        skip = dur + 6.0
    else:
        tof_guess = z_label * 1e-3 / c_guess * 1e6
        set_record(soniq, start_em_us=-20.0, stop_em_us=tof_guess + 40.0 + dur,
                   transmit_delay_us=args.transmit_delay_us, freq_kHz=args.frequency_khz)
        skip = _depth_skip_us(dur, tof_guess)
    if rough_max_mm is None and tof_guess - 2.0 < dur + 1.0:
        logger.warning("depth %.1f mm: arrival (%.1f us) overlaps the %.1f us pulse's pickup; "
                       "use a shorter --depth-duration-us", z_label, tof_guess, dur)
    traces, t, onsets = [], None, []
    for k in range(args.repeats):
        wf, cap = capture_fresh(soniq, tx, args, dur)
        onsets.append(cap["pickup_onset_us"])
        t = wf.time_from_trigger_us() - args.transmit_delay_us
        traces.append(wf.volts - wf.volts[t < -0.5].mean())
        out.add_shot(wf, {"label": f"depth_{z_label:g}", "repeat": k, "capture": cap})
    soniq.idle()  # Auto while the next depth is set up
    bits = _check_resolution(wf)
    _check_pickup(onsets, f"depth {z_label:g} mm")
    _check_identical(traces, f"depth {z_label:g} mm")
    traces = np.array(traces)
    # Records jitter against the trigger (bench, 16 Dec: up to 0.35 us between the 16 records),
    # so lining them up on the first record makes each depth inherit that record's delay, and
    # the fitted speed of sound comes out tens of m/s off. Line them up on the median record.
    max_shift = int(0.5 / (t[1] - t[0]))
    _, lags = align_pulse_traces(traces, dt_s=(t[1] - t[0]) * 1e-6, max_shift_samples=max_shift)
    ref = int(np.argsort(lags)[len(lags) // 2])
    aligned, lags = align_pulse_traces(traces, dt_s=(t[1] - t[0]) * 1e-6, max_shift_samples=max_shift,
                                       reference=ref)
    logger.info("depth %g mm: records spread %.0f ns in time; lined up on the median one (record %d)",
                z_label, float(np.ptp(lags) * 1e9), ref)
    mean = aligned.mean(axis=0)
    # The plane-wave firing step leaves a slowly decaying offset under the trace
    # after the pickup (verificationtank.calibrate_hydrophone_depth). Levelled
    # against the pre-emission baseline, its first crest after the skip is taken
    # as the onset (bench, 8 Dec, 14 bits: 14.01 us at 50 mm, skip 14.0). As the
    # tank does: take the offset as the median of the quiet stretch just after
    # the skip (up to ZERO_WINDOW_US, ending 2 us before the expected arrival),
    # subtract it, and search after that stretch.
    search = skip
    base = (t >= skip) & (t < min(skip + ZERO_WINDOW_US, tof_guess - 2.0))
    if rough_max_mm is None and base.sum() >= 8:
        mean = mean - float(np.median(mean[base]))
        search = float(t[base][-1])
    # A coarse digitizer (8 bits: 0.8 mV steps on 20 mV/div) leaves single-step
    # blips that pass the picker's 5 % threshold, and a baseline of exact zeros
    # whose noise estimate is zero, so the walk-back runs onto blips before the
    # onset. Zero everything within 2 steps of the baseline and require a crest
    # of at least 3 steps. (A band-pass instead smears ringing ahead of the
    # onset and moves the pick a period early.) No effect on a fine record.
    pick = mean.copy()
    frac = 0.05
    if np.isfinite(bits):
        lsb = 2 * wf.full_scale_v() / 2 ** bits
        pick[np.abs(pick) < 2 * lsb] = 0.0
        peak = float(np.max(pick[t >= search])) if np.any(t >= search) else 0.0
        if peak > 0:
            frac = max(frac, min(0.5, 3 * lsb / peak))
    res = find_first_arrival_us(t, pick, frequency_kHz=args.frequency_khz, skip_us=search,
                                min_prominence_frac=frac)
    # An onset at the very start of the search is the window edge cutting into
    # something already ringing, not an arrival.
    edge = 0.25 * 1000.0 / args.frequency_khz
    if res is not None and res.arrival_us - search < edge:
        logger.error("depth %.1f mm: the only onset found is at the start of the search (%.2f us, "
                     "search from %.2f us): leftover pickup, not an arrival", z_label, res.arrival_us,
                     search)
        res = None
    return res, t, (mean, pick), search, float(np.ptp(lags) * 1e9)


_RES_WARNED = False
# Set by a caller (ver14_acoustic) to stop at the first record below this many bits, instead of warning.
STOP_BELOW_BITS = None


def _check_identical(records, what: str) -> None:
    """Repeats that are bit-for-bit identical are either a stale record handed
    back again or a record too coarse to show any noise: neither is a measurement."""
    if len(records) >= 2 and all(np.array_equal(records[0], r) for r in records[1:]):
        logger.warning("CHECK: %s: all %d records are bit-for-bit identical. Either SONIQ is "
                       "returning an old record or the scope is too coarse to show noise "
                       "(see the resolution line)", what, len(records))


def _check_resolution(wf) -> float:
    """Log the digitizer resolution seen in a record; warn once per run at about 8 bits."""
    global _RES_WARNED
    bits = effective_bits(wf.volts, wf.full_scale_v())
    logger.info("scope resolution seen in the record: %.1f bits (%.3g mV step on %.3g V full scale)",
                bits, 2 * wf.full_scale_v() / 2 ** bits * 1e3 if np.isfinite(bits) else float("nan"),
                wf.full_scale_v())
    if STOP_BELOW_BITS is not None and np.isfinite(bits) and bits < STOP_BELOW_BITS:
        raise SystemExit(f"STOPPED: the scope is digitizing at about {bits:.0f} bits. Set 14 bits in SONIQ's "
                         "oscilloscope dialog (the SONIQ API cannot set it), then rerun this step. "
                         "Add --allow-low-bits to run anyway.")
    if np.isfinite(bits) and bits < 11 and not _RES_WARNED:
        _RES_WARNED = True
        logger.warning("CHECK: the scope is digitizing at about %.0f bits. Set 14 bits (or more) in "
                       "SONIQ's oscilloscope dialog; the SONIQ API cannot set it. With channel B as the "
                       "trigger, two channels are on, so 14 bits is the PicoScope 5000's maximum.", bits)
    return bits


ROUGH_MAX_MM = 80.0    # the rough-in record reaches this far from the face
ROUGH_MIN_MM = 25.0    # nearer than this (or inside the pickup) and the stage is not moved
ROUGH_MAX_OFF_MM = 15.0  # a rough distance this far from SONIQ's z is a mispick or a wrong label: stop


def _rough_in(soniq, tx, args, out: StepDir, c: float, z_label: float, dur: float) -> list[float]:
    """Before any move: one set of plane waves where the hydrophone already is, read in a
    window that does not trust SONIQ's z, gives the rough distance from the face. --depths
    are then distances from the face, and this returns the SONIQ z positions that reach them.
    Stops without moving when the hydrophone is too near, the arrival is not found, or SONIQ's
    z is far from the reading. A pick of the pickup ringing comes early, reads the hydrophone
    nearer than it is, and so moves the stage away from the face, never towards it."""
    tx.configure(voltage=args.voltage, duration_us=dur, focus=(0.0, 0.0, 1e6))
    res, t, mean, skip, _ = _measure_arrival(soniq, tx, args, out, z_label=z_label, dur=dur, c_guess=c,
                                            rough_max_mm=ROUGH_MAX_MM)
    if res is None:
        raise SystemExit(f"STOPPED (stage not moved): no plane-wave arrival between {skip * c * 1e-3:.0f} and "
                         f"{ROUGH_MAX_MM:g} mm from the face. Check the hydrophone is under the face, about 35 mm "
                         "from it, and the scope settings, then rerun depth.")
    rough = res.arrival_us * c * 1e-3
    off = rough - z_label
    _plot_depth(t, mean, res, out.path / "depth_rough_in.png")
    logger.info("depth rough-in: arrival %.2f us = %.1f mm from the face where SONIQ reads z %.2f (offset %+.1f mm)",
                res.arrival_us, rough, z_label, off)
    if rough < ROUGH_MIN_MM:
        raise SystemExit(f"STOPPED (stage not moved): the hydrophone reads {rough:.1f} mm from the face, nearer "
                         f"than {ROUGH_MIN_MM:g} mm. Jog it back to about 35 mm and rerun depth.")
    if abs(off) > ROUGH_MAX_OFF_MM:
        raise SystemExit(f"STOPPED (stage not moved): the hydrophone reads {rough:.1f} mm from the face but SONIQ "
                         f"says z {z_label:.1f} mm. Check its distance with the ruler (see depth_rough_in.png), "
                         "Assign SONIQ z to it, and rerun depth.")
    targets = [float(z) - off for z in args.depths]
    logger.info("depth: the depths %s mm from the face are SONIQ z %s", [f"{z:g}" for z in args.depths],
                [f"{z:.2f}" for z in targets])
    return targets


def step_depth(soniq, tx, args, out: StepDir, v_per_mpa):
    """Arrival time of a plane wave at one or more SONIQ z positions.

    One depth: z from arrival x speed of sound, against SONIQ's z.
    Several (--depths): fit arrival = (z_SONIQ + offset) / c, giving the z
    offset and the speed of sound together. The offset also absorbs any
    error in the transmit delay (0.67 us per mm at 1490 m/s): the two
    cannot be separated by arrival times alone.
    """
    dur = args.depth_duration_us
    cfg = scope_config_from_args(args)
    cfg.volts_per_div = args.depth_vdiv  # plane-wave arrivals are a few mV
    soniq.configure(cfg, freq_MHz=args.frequency_khz / 1000.0, prf_Hz=50.0)
    c_soniq = soniq.call("GetVelocity")
    c = args.sos or c_soniq
    start = soniq.position()
    depths = args.depths or [start["z"]]
    rows = []
    period = 1000.0 / args.frequency_khz
    configured = None
    if args.depths and getattr(args, "depth_rough_in", False):
        depths = _rough_in(soniq, tx, args, out, c, start["z"], dur)
    try:
        for z in depths:
            if args.depths:
                z_before = soniq.position()["z"]
                t0 = time.perf_counter()
                soniq.move_abs(z=float(z))
                move_s = time.perf_counter() - t0
                logger.info("depth: moved z %.3f -> %.3f mm in %.2f s", z_before, float(z), move_s)
                if abs(float(z) - z_before) > 1.0 and move_s < 0.2:
                    logger.warning("CHECK: a %.1f mm move returned in %.2f s; the positioner may still "
                                   "be moving", abs(float(z) - z_before), move_s)
            z_soniq = soniq.position()["z"]
            # Shallow depths: shorten the pulse (whole cycles) so its pickup has rung
            # down 10 us before the arrival; otherwise a pickup lobe is taken as the onset.
            # Only where needed: a one-cycle plane wave is too weak to pick reliably deeper.
            tof_guess = z_soniq * 1e-3 / c * 1e6
            d = dur
            if tof_guess - 10.0 < dur:
                n = max(1, int(np.floor((tof_guess - 10.0) / period)))
                # The SDK floors duration x frequency to whole cycles, and 2.5 us x
                # 400 kHz floors to 0 (repeat -1). Ask for n + 1/2 cycles: it sends n.
                d = (n + 0.5) * period
                logger.info("depth %.1f mm: pulse shortened %.1f us -> %d cycle(s) to clear the pickup",
                            z_soniq, dur, n)
            if configured != d:
                tx.configure(voltage=args.voltage, duration_us=d, focus=(0.0, 0.0, 1e6))
                configured = d
            res, t, mean, skip, lag_ns = _measure_arrival(soniq, tx, args, out, z_label=z_soniq,
                                                          dur=d, c_guess=c)
            if res is None:
                logger.error("depth %.2f mm: no arrival found after %.1f us - CHECK signal / record window",
                             z_soniq, skip)
                continue
            z_meas = res.arrival_us * c * 1e-3
            row = {"soniq_z_mm": z_soniq, "arrival_us": res.arrival_us, "skip_us": skip, "sos_m_s": c,
                   "z_measured_mm": z_meas, "offset_mm": z_meas - z_soniq, "lag_spread_ns": lag_ns,
                   "pulse_us": d}
            rows.append(row)
            out.rows.append(row)
            logger.info("depth: SONIQ z %.3f mm: arrival %.3f us x %.1f m/s = %.3f mm; offset %+.3f mm",
                        z_soniq, res.arrival_us, c, z_meas, z_meas - z_soniq)
            if abs(z_meas - z_soniq) > 3.0:
                logger.warning("CHECK: depth %.1f mm reads %+.1f mm off. Either the hydrophone is not "
                               "where SONIQ says (check its z on the ruler) or the pick is on the wrong "
                               "feature (see depth_%.1fmm.png)", z_soniq, z_meas - z_soniq, z_soniq)
            _plot_depth(t, mean, res, out.path / f"depth_{z_soniq:.1f}mm.png")
    finally:
        if args.depths:
            t0 = time.perf_counter()
            soniq.move_abs(z=start["z"])
            logger.info("depth: returned to the start, z %.3f mm (SONIQ reads %.3f) in %.2f s",
                        start["z"], soniq.position()["z"], time.perf_counter() - t0)
    fit = None
    if len(rows) >= 2:
        zs = np.array([r["soniq_z_mm"] for r in rows])
        ta = np.array([r["arrival_us"] for r in rows])
        slope, icpt = np.polyfit(zs, ta, 1)          # us per mm, us
        c_fit = 1000.0 / slope                        # m/s
        offset = icpt * c_fit / 1000.0                # mm
        resid_um = (ta - (slope * zs + icpt)) * c_fit  # um... us * m/s = um
        fit = {"sos_fit_m_s": c_fit, "offset_fit_mm": offset, "sos_soniq_m_s": c_soniq,
               "residual_rms_um": float(np.sqrt(np.mean(resid_um ** 2))), "n": len(rows)}
        out.json("depth_fit.json", fit)
        logger.info("depth fit over %d depths: speed of sound %.1f m/s (SONIQ water %.1f m/s); "
                    "z offset %+.3f mm (true z = SONIQ z + offset); residual RMS %.0f um",
                    len(rows), c_fit, c_soniq, offset, fit["residual_rms_um"])
        _plot_depth_fit(zs, ta, slope, icpt, fit, out.path / "depth_fit.png")
        if fit["residual_rms_um"] > 100:
            per = ", ".join(f"{z:g} mm {r:+.0f} um" for z, r in zip(zs, resid_um))
            logger.warning("CHECK: fit residuals too large (%s); a depth is mispicked - see its png and "
                           "re-run without it", per)
    if args.apply and rows and fit and fit["residual_rms_um"] > 100:
        logger.warning("depth: SONIQ z NOT relabelled, because the fit failed; the stage keeps its labels")
    elif args.apply and rows:
        off = fit["offset_fit_mm"] if fit else rows[0]["offset_mm"]
        z_now = soniq.position()["z"]
        soniq.set_position_label("z", z_now + off)
        logger.info("depth: SONIQ z relabelled %.3f -> %.3f mm (no motion)", z_now, z_now + off)


def _plot_depth_fit(zs, ta, slope, icpt, fit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(7, 6), constrained_layout=True, sharex=True)
    zz = np.linspace(min(0.0, zs.min()), zs.max() * 1.05, 50)
    axs[0].plot(zs, ta, "o")
    axs[0].plot(zz, slope * zz + icpt, "-", lw=0.8,
                label=f"c {fit['sos_fit_m_s']:.1f} m/s, offset {fit['offset_fit_mm']:+.3f} mm")
    axs[0].set_ylabel("arrival (us)")
    axs[0].legend()
    axs[1].plot(zs, (ta - (slope * zs + icpt)) * fit["sos_fit_m_s"], "o")
    axs[1].axhline(0, color="0.5", lw=0.6)
    axs[1].set_ylabel("residual (um)")
    axs[1].set_xlabel("SONIQ z (mm)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_depth(t, traces, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean, filt = traces
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(t, mean * 1e3, lw=0.5, color="0.6", label="aligned mean")
    ax.plot(t, filt * 1e3, lw=0.8, color="tab:blue", label="picked (within 2 steps of 0 zeroed)")
    ax.axvline(res.arrival_us, color="tab:red", label=f"arrival {res.arrival_us:.2f} us")
    ax.axvspan(t[0], res.skip_us, color="0.85", label="skipped (transmit)")
    ax.set_xlabel("time from emission (us)")
    ax.set_ylabel("mV (baseline removed, aligned mean)")
    ax.legend()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def step_shot(soniq, tx, args, out: StepDir, v_per_mpa):
    h = _hydrophone_in_array_frame(soniq, args)
    focus = (args.focus_x, args.focus_y, args.focus_z)
    _prepare_shot_scope(soniq, args, z_mm=h[2], duration_us=args.duration_us,
                        long_tail=args.duration_us > LONG_PULSE_US)
    tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=focus)
    rows = _shoot(soniq, tx, out, focus=focus, label="shot", repeats=args.repeats, v_per_mpa=v_per_mpa)
    for key in ("pnp_mpa", "ppp_mpa", "prms_mpa", "isppa_w_cm2", "isppa_from_pnp_w_cm2",
                "soniq_pnp_mpa", "whole_record_pnp_mpa", "baseline_kpa", "noise_inband_kpa_rms",
                "effective_pulse_us", "ringup_shortfall_us", "data_path_ratio"):
        logger.info("shot: %s", _summary(rows, key))
    ratios = [r["data_path_ratio"] for r in rows if np.isfinite(r["data_path_ratio"])]
    if ratios:
        worst = max(abs(x - 1) for x in ratios)
        logger.info("shot: data path (recomputed vs SONIQ whole-record PNP) worst %.2f %% -> %s",
                    100 * worst, "OK" if worst <= 0.01 else "CHECK")


def step_foci(soniq, tx, args, out: StepDir, v_per_mpa):
    h = _hydrophone_in_array_frame(soniq, args)
    foci = ring_foci(args.ring_radius_mm, args.focus_z, args.n_ring)
    _prepare_shot_scope(soniq, args, z_mm=h[2], duration_us=args.duration_us)
    tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=foci[0])
    per_focus = []
    for i, f in enumerate(foci):
        tx.set_focus(f)
        rows = _shoot(soniq, tx, out, focus=f, label=f"focus{i + 1:02d}", repeats=args.repeats,
                      v_per_mpa=v_per_mpa, hydrophone=h, extra={"focus_index": i + 1})
        isppa = np.nanmedian([r["isppa_w_cm2"] for r in rows])
        pnp = np.nanmedian([r["pnp_mpa"] for r in rows])
        per_focus.append((i + 1, pnp, isppa))
        logger.info("focus %2d at (%.2f, %.2f, %.1f): PNP %.4g MPa, ISPPA %.4g W/cm2",
                    i + 1, *f, pnp, isppa)
    isppa = np.array([p[2] for p in per_focus])
    logger.info("foci: mean pulse-average intensity at the hydrophone %.4g W/cm2; "
                "x 0.5 (clinical duty) = %.4g W/cm2", np.nanmean(isppa), 0.5 * np.nanmean(isppa))
    _plot_foci(per_focus, out.path / "foci.png")


def _plot_foci(per_focus, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    ax.bar([p[0] for p in per_focus], [p[1] for p in per_focus])
    ax.set_xlabel("focus")
    ax.set_ylabel("cleaned PNP at hydrophone (MPa)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def step_line(soniq, tx, args, out: StepDir, v_per_mpa):
    start = soniq.position()
    focus = (args.focus_x, args.focus_y, args.focus_z)
    _prepare_shot_scope(soniq, args, z_mm=start["z"], duration_us=args.duration_us)
    tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=focus)
    offsets = np.arange(-args.half_width_mm, args.half_width_mm + 1e-9, args.step_mm)
    scripted = []
    try:
        for dx in offsets:
            soniq.move_abs(**{args.axis: start[args.axis] + dx})
            rows = _shoot(soniq, tx, out, focus=focus, label=f"line_{dx:+.2f}", repeats=args.repeats,
                          v_per_mpa=v_per_mpa, extra={"offset_mm": float(dx)})
            scripted.append((dx, np.nanmedian([r["pnp_mpa"] for r in rows]),
                             np.nanmedian([r["whole_record_pnp_mpa"] for r in rows]),
                             np.nanmedian([r["soniq_pnp_mpa"] for r in rows])))
    finally:
        soniq.move_abs(**{args.axis: start[args.axis]})
    native = None
    if args.soniq_native:
        tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=focus,
                     trigger_mode="continuous", interval_ms=args.interval_ms)
        tx.start_continuous()
        try:
            native = soniq.scan_1d(axis=args.axis, start_mm=start[args.axis] + offsets[0],
                                   end_mm=start[args.axis] + offsets[-1], points=len(offsets),
                                   params=(PARAM_PNP, PARAM_PPP), record_waveforms=True)
        finally:
            tx.stop()
        out.json("soniq_native_1d.json", native)
        # SONIQ's own file, for opening in SONIQ. SONIQ.exe has its own working
        # folder, so a relative path fails (bench, 8 Dec: SaveFileAs returned 51).
        try:
            soniq.save_as(str((out.path / "soniq_native_1d.snq").resolve()))
        except SoniqError as e:
            logger.warning("SONIQ could not save its own copy of the 1D scan (%s); the data is in "
                           "soniq_native_1d.json", e)
    _plot_line(scripted, native, start[args.axis], out.path / "line.png")
    if native is not None:
        s = np.array([r[2] for r in scripted])
        n = native["columns"][PARAM_PNP]
        if s.shape == n.shape:
            dev = np.max(np.abs(s / n - 1))
            logger.info("line: scripted whole-record PNP vs SONIQ 1D scan PNP: worst %.2f %%", 100 * dev)


def _plot_line(scripted, native, origin, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    s = np.array(scripted)
    ax.plot(s[:, 0], s[:, 1], "o-", label="scripted, clean window (median peaks)")
    ax.plot(s[:, 0], s[:, 2], "s--", label="scripted, whole record (SONIQ method)")
    ax.plot(s[:, 0], s[:, 3], "x:", label="SONIQ WaveformCalculate, same shots")
    if native is not None:
        ax.plot(native["position_mm"] - origin, native["columns"][PARAM_PNP], "^-",
                label="SONIQ 1D scan, continuous TX")
    ax.set_xlabel("offset (mm)")
    ax.set_ylabel("PNP (MPa)")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def step_align(args):
    """Run the array continuously (no SONIQ connection) until Enter is pressed."""
    focus = (args.focus_x, args.focus_y, args.focus_z)
    world = FakeWorld(args) if args.fake else None
    tx = FakeTransmitter(args, world) if args.fake else Transmitter(args)
    with tx:
        tx.configure(voltage=args.voltage, duration_us=args.duration_us, focus=focus,
                     trigger_mode="continuous", interval_ms=args.interval_ms)
        tx.start_continuous()
        logger.info("align: %g V, %g us every %g ms at focus %s. Use SONIQ (Search / Align Beam, "
                    "Position) now. Press Enter here to stop.", args.voltage, args.duration_us,
                    args.interval_ms, focus)
        try:
            if not args.fake:
                input()
        finally:
            tx.stop()
    logger.info("align: output stopped")


def step_analyze(args):
    folder = Path(args.folder)
    data = np.load(folder / "shots.npz")
    metas = json.loads(str(data["meta"]))
    v_per_mpa = args.v_per_mpa or json.loads((folder / "info.json").read_text())["v_per_mpa"]
    out = StepDir(folder, "reanalysis")
    out.args = args
    for i, m in enumerate(metas):
        if "timing" not in m:
            continue
        wf = Waveform(volts=data[f"v{i:05d}"], timebase_us=m["timebase_us"], delay_us=m["delay_us"],
                      volts_per_div=m["volts_per_div"], offset_to_first_div_us=m["offset_to_first_div_us"],
                      soniq_params=m["soniq_params"])
        res, _ = analyze_shot(wf, ShotTiming(**m["timing"]), transmit_delay_us=args.transmit_delay_us,
                              frequency_kHz=args.frequency_khz, v_per_mpa=v_per_mpa,
                              start_margin_us=args.start_margin_us, end_margin_us=args.end_margin_us)
        out.rows.append({"label": m["label"], "repeat": m["repeat"],
                         **{k: v for k, v in res.as_dict().items() if k != "flags"},
                         "flags": "; ".join(res.flags)})
    out.save()
    logger.info("analyze: %s", _summary(out.rows, "pnp_mpa"))


# ---------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["align", "info", "config", "move", "arm", "depth", "shot", "foci", "line", "analyze"])
    p.add_argument("--fake", action="store_true", help="simulated SONIQ and array (no hardware)")
    p.add_argument("--dll", help="full path of SoniqClient64.dll")
    p.add_argument("--host", default="localhost")
    p.add_argument("--out", default="runs/soniq_dryrun")
    p.add_argument("--frequency-khz", type=float, default=400.0)
    p.add_argument("--transmit-delay-us", type=float, default=TRANSMIT_DELAY_US_400,
                   help="trigger-to-emission delay (verification tank value; the depth step checks it)")
    p.add_argument("--sos", type=float, default=None, help="speed of sound m/s (default: SONIQ's)")
    # scope
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--coupling", default="DC 1M")
    p.add_argument("--vdiv", type=float, default=0.02, help="V/div on the hydrophone channel")
    p.add_argument("--trigger-source", default=None,
                   help="SONIQ trigger input: External, Channel2, ... (default: keep SONIQ's setting)")
    p.add_argument("--trigger-level-v", type=float, default=None,
                   help="trigger level in volts (default: keep SONIQ's setting)")
    # transmit
    p.add_argument("--voltage", type=float, default=10.0)
    p.add_argument("--duration-us", type=float, default=50.0)
    p.add_argument("--depth-duration-us", type=float, default=8.0)
    p.add_argument("--depth-vdiv", type=float, default=0.005,
                   help="depth: V/div for the plane-wave shots (pickup may clip; the arrival must not)")
    p.add_argument("--depths", type=float, nargs="+", default=None,
                   help="depth: SONIQ z positions (mm) to visit; with 2 or more, fit offset and speed of sound")
    p.add_argument("--interval-ms", type=float, default=20.0)
    p.add_argument("--allow-full-drive", action="store_true")
    p.add_argument("--focus-x", type=float, default=0.0)
    p.add_argument("--focus-y", type=float, default=0.0)
    p.add_argument("--focus-z", type=float, default=33.0)
    p.add_argument("--ring-radius-mm", type=float, default=2.96)
    p.add_argument("--n-ring", type=int, default=15)
    # frame: SONIQ x/y of the array axis (from your alignment)
    p.add_argument("--x0", type=float, default=0.0)
    p.add_argument("--y0", type=float, default=0.0)
    # capture
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--arm-delay-s", type=float, default=0.2)
    p.add_argument("--arm-delays", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4])
    p.add_argument("--refire-after-s", type=float, default=0.5)
    p.add_argument("--max-fires", type=int, default=8)
    # move / line
    p.add_argument("--axes", default="xyz")
    p.add_argument("--axis", default="x")
    p.add_argument("--step-mm", type=float, default=0.5)
    p.add_argument("--half-width-mm", type=float, default=4.0)
    p.add_argument("--soniq-native", action="store_true")
    p.add_argument("--apply", action="store_true", help="depth: relabel SONIQ z to the measured depth")
    # analyze
    p.add_argument("--folder")
    p.add_argument("--v-per-mpa", type=float, default=None)
    p.add_argument("--start-margin-us", type=float, default=3.0)
    p.add_argument("--end-margin-us", type=float, default=3.0)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.step == "analyze":
        return step_analyze(args)
    if args.step == "align":
        return step_align(args)

    out = StepDir(Path(args.out), args.step + ("_fake" if args.fake else ""))
    out.args = args
    out.json("args.json", vars(args))
    world = FakeWorld(args) if args.fake else None
    soniq = SoniqClient(world.soniq) if args.fake else SoniqClient(dll_path=args.dll, host=args.host)
    try:
        with soniq:
            if args.step in ("info", "config", "move"):
                {"info": step_info, "config": step_config, "move": step_move}[args.step](soniq, args, out)
                if args.step != "info":
                    out.json("info.json", soniq.info())
                return
            soniq.call("SetXdcrFreqMHz", args.frequency_khz / 1000.0)
            v_per_mpa = soniq.call("GetHydrophoneVperMPa")
            if not v_per_mpa or not np.isfinite(v_per_mpa):
                raise SoniqError("SONIQ reports no hydrophone sensitivity at this frequency")
            info = soniq.info()
            info["v_per_mpa"] = v_per_mpa
            tx = FakeTransmitter(args, world) if args.fake else Transmitter(args)
            with tx:
                info["transmitter"] = tx.info
                out.json("info.json", info)
                logger.info("hydrophone %.5g V/MPa at %.3f MHz; transmitter %s", v_per_mpa,
                            args.frequency_khz / 1000, tx.info)
                step = {"arm": step_arm, "depth": step_depth, "shot": step_shot, "foci": step_foci,
                        "line": step_line}[args.step]
                try:
                    step(soniq, tx, args, out, v_per_mpa)
                finally:
                    tx.stop()
    finally:
        out.save()


if __name__ == "__main__":
    main()
