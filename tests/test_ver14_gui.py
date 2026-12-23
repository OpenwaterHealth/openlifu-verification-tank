"""VER-14 acoustic GUI: form -> command line, progress through the run's
stages, the run as its own program, and Stop leaving the simulated
transmitter with HV off."""
from __future__ import annotations

import dataclasses
import os
import sys
from datetime import date
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ver14_acoustic as v14  # noqa: E402
import ver14_gui as gui  # noqa: E402
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

FAST = ["--arm-delay-s", "0", "--refire-after-s", "0.01"]


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture()
def settings(tmp_path):
    return QSettings(str(tmp_path / "gui.ini"), QSettings.Format.IniFormat)


def _form(tmp_path, **kw) -> gui.RunForm:
    preset = tmp_path / "preset.json"
    preset.write_text("{}")
    method = tmp_path / "method"
    method.mkdir(exist_ok=True)
    values = dict(operator="PH", array_serial="VA-0012", water_temp_c="22.5", water_do_mg_l="3.1",
                  preset=str(preset), method_session=str(method), session=str(tmp_path / "sess"),
                  array_swapped=True)
    values.update(kw)
    return gui.RunForm(**values)


# ---------------------------------------------------------------- form -> argv
def test_argv_for_a_unit(tmp_path):
    form = _form(tmp_path)
    assert gui.validate(form) == []
    assert gui.build_argv(form) == [
        "run", "--session", str(tmp_path / "sess"), "--operator", "PH", "--water-temp-c", "22.5",
        "--water-do-mg-l", "3.1", "--preset", form.preset,
        "--align-half-mm", "12", "--clean-start-margin-us", "2", "--method-session", form.method_session]
    # The argv parses as the run's own command line.
    args = v14.build_parser().parse_args(gui.build_argv(form))
    assert (args.align_half_mm, args.clean_start_margin_us) == (12.0, 2.0)


def test_dissolved_oxygen_may_be_left_blank_and_timing_preset_is_passed(tmp_path):
    timing = tmp_path / "lowv.json"
    timing.write_text("{}")
    form = _form(tmp_path, water_do_mg_l="", timing_preset=str(timing))
    assert gui.validate(form) == []
    argv = gui.build_argv(form)
    assert "--water-do-mg-l" not in argv
    assert argv[argv.index("--timing-preset") + 1] == str(timing)
    assert gui.validate(_form(tmp_path, water_do_mg_l="x")) == [
        "Dissolved oxygen must be in mg/L (0 to 20), or left blank if not measured."]
    assert gui.validate(_form(tmp_path, timing_preset=str(tmp_path / "nope.json"))) == [
        "The timing (lowv) preset file does not exist."]


def test_argv_for_a_rehearsal_needs_no_method_session(tmp_path):
    form = _form(tmp_path, rehearsal=True, method_session="", preset="", water_temp_c="22,0")
    assert gui.validate(form) == []
    argv = gui.build_argv(form)
    assert argv[-5:] == ["--fake", "--foci", "1-2", "--grids", "axial_xz"]
    # A rehearsal needs no swap confirmation either.
    assert gui.validate(_form(tmp_path, rehearsal=True, array_swapped=False)) == []
    assert "--method-session" not in argv and "--preset" not in argv
    assert argv[argv.index("--water-temp-c") + 1] == "22"
    # A method folder left in the form is not passed to a rehearsal.
    assert "--method-session" not in gui.build_argv(_form(tmp_path, rehearsal=True))


def test_validate_names_each_missing_field(tmp_path):
    problems = gui.validate(gui.RunForm())
    assert problems == [
        "Confirm step 2: the array is seated, free of bubbles and connected.",
        "Enter the operator's initials.",
        "Enter the array serial number.",
        "Enter the water temperature in °C (10 to 40).",
        "Choose the clinical preset file.",
        "Choose the method-validation session folder.",
        "Enter the session folder for this array.",
    ]
    bad = _form(tmp_path, water_temp_c="72", method_session=str(tmp_path / "nope"))
    assert gui.validate(bad) == ["Enter the water temperature in °C (10 to 40).",
                                 "The method-validation session folder does not exist."]


def test_default_session_folder_is_relative_to_the_repo():
    text = gui.default_session_folder("VA 0012", today=date(2026, 12, 14))
    assert text == "runs\\ver14\\20261214_VA-0012"
    assert gui.resolve_session(text) == gui.ROOT / "runs" / "ver14" / "20261214_VA-0012"
    assert gui.default_session_folder("WLM44Q80028/WLM44Q80029", today=date(2026, 12, 14)) == \
        "runs\\ver14\\20261214_WLM44Q80028-WLM44Q80029"


def test_new_session_folder_never_reuses_one(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "ROOT", tmp_path)
    day = date(2026, 12, 23)
    assert gui.new_session_folder("WLM44Q80028", day) == "runs\\ver14\\20261223_WLM44Q80028"
    (tmp_path / "runs" / "ver14" / "20261223_WLM44Q80028").mkdir(parents=True)
    assert gui.new_session_folder("WLM44Q80028", day) == "runs\\ver14\\20261223_WLM44Q80028_2"


def test_form_widgets_map_to_argv_and_remember_files(tmp_path, settings):
    dlg = gui.Ver14Form(settings=settings, read_serials=None)
    f = _form(tmp_path)
    dlg.operator_edit.setText(f.operator)
    dlg.serial_edit.setText(f.array_serial)
    assert dlg.session_edit.text() == gui.new_session_folder("VA-0012")
    assert dlg.method_edit.text() == gui.DEFAULT_METHOD_SESSION  # nothing remembered yet
    dlg.swap_check.setChecked(True)
    dlg.temp_edit.setText(f.water_temp_c)
    dlg.do_edit.setText(f.water_do_mg_l)
    dlg.preset_edit.setText(f.preset)
    dlg.method_edit.setText(f.method_session)
    dlg.session_edit.setText(f.session)
    dlg.session_edit.textEdited.emit(f.session)  # as typed: no longer follows the serial
    dlg.serial_edit.setText("VA-0013")
    dlg.timing_edit.setText(str(tmp_path / "lowv.json"))
    assert dlg.form() == f.__class__(**{**f.__dict__, "array_serial": "VA-0013",
                                        "timing_preset": str(tmp_path / "lowv.json")})
    dlg.remember()
    again = gui.Ver14Form(settings=settings, read_serials=None)
    assert again.preset_edit.text() == f.preset and again.method_edit.text() == f.method_session
    assert again.timing_edit.text() == str(tmp_path / "lowv.json")
    assert not again.swap_check.isChecked()  # confirmed again for each array
    again.rehearsal_check.setChecked(True)
    assert not again.method_edit.isEnabled()


SERIALS = {"console": "WL134Q00007", "modules": ["VA-0012", "VA-0012"], "console_connected": True,
           "tx_connected": True}


def test_serials_fill_from_the_device_user_configs(settings):
    dlg = gui.Ver14Form(settings=settings, read_serials=lambda: SERIALS)
    dlg.read_from_devices()
    assert not dlg.start_button.isEnabled()  # the run waits for the USB ports
    dlg._serial_reader.wait()
    QApplication.processEvents()
    assert dlg.serial_edit.text() == "VA-0012"  # both modules carry the array's serial
    assert dlg.console_edit.text() == "WL134Q00007" and dlg.console_edit.isReadOnly()
    assert dlg.serial_note.text() == "Read from the TXM user config"
    assert dlg.console_note.text() == "Read from the console user config"
    assert dlg.session_edit.text() == gui.new_session_folder("VA-0012")
    assert dlg.start_button.isEnabled()


def test_typed_serial_is_kept_and_the_device_serial_shown(settings):
    dlg = gui.Ver14Form(settings=settings, read_serials=None)
    dlg.serial_edit.setText("VA-0099")
    dlg.on_serials_read(SERIALS)
    assert dlg.serial_edit.text() == "VA-0099"
    assert "says VA-0012" in dlg.serial_note.text()
    # A serial the devices filled in is replaced on the next read.
    dlg.serial_edit.setText("")
    dlg.on_serials_read({**SERIALS, "modules": ["VA-0013"]})
    dlg.on_serials_read({**SERIALS, "modules": ["VA-0014"]})
    assert dlg.serial_edit.text() == "VA-0014"


@pytest.mark.parametrize("serials, error, array_note, console_note", [
    (None, "Neither the console nor the transmitter is connected.",
     "Could not read the devices: type the serial from the array label", ""),
    ({"console": "", "modules": [], "console_connected": True, "tx_connected": False}, "",
     "Transmitter not connected: type the serial from the array label", "No serial in the console user config"),
    ({"console": "C", "modules": ["", ""], "console_connected": False, "tx_connected": True}, "",
     "No serial in the TXM user config: type it from the array label", "Console not connected"),
    ({"console": "C", "modules": ["A", ""], "console_connected": True, "tx_connected": True}, "",
     "Read from the TXM user configs (one module has no serial)", "Read from the console user config"),
])
def test_serial_notes_say_what_to_do(settings, serials, error, array_note, console_note):
    dlg = gui.Ver14Form(settings=settings, read_serials=None)
    dlg.on_serials_read(serials, error)
    assert (dlg.serial_note.text(), dlg.console_note.text()) == (array_note, console_note)
    assert dlg.serial_note.toolTip() == error
    assert dlg.serial_edit.text() == ("A" if serials and serials["modules"] == ["A", ""] else "")


def test_array_serial_joins_distinct_module_serials():
    assert gui.array_serial_from(["FAKE-TXM0", "FAKE-TXM1"]) == "FAKE-TXM0/FAKE-TXM1"
    assert gui.array_serial_from(["VA-1", "", "VA-1"]) == "VA-1"


def test_start_with_missing_fields_shows_problems_and_does_not_run(settings, monkeypatch):
    ran = []
    monkeypatch.setattr(gui, "run_once", lambda *a, **k: ran.append(a))
    dlg = gui.Ver14Form(settings=settings, read_serials=None)
    dlg.start_button.click()
    assert not ran
    assert "Enter the operator's initials." in dlg.problems_label.text()


# ---------------------------------------------------------------- progress
def _dialog():
    return gui.Ver14RunningDialog(on_stop=lambda: None)


def _log(dlg, raw):
    dlg.on_log(f"12:00:00 INFO {raw}", raw)


def test_phases_follow_the_run_markers():
    dlg = _dialog()
    assert [p.marker for p in gui.RUN_PHASES[1:-1]] == [f"run: ---- {s}" for s in v14.RUN_STEPS]
    assert [p.seconds / 60 for p in gui.RUN_PHASES[1:-1]] == [1, 2, 4, 12, 50, 3, 1]  # 18 Dec
    seen = []
    for name in v14.RUN_STEPS:
        _log(dlg, f"run: ---- {name}")
        seen.append(dlg.progress.value())
        assert dlg.section_label.text() == f"Current phase: {gui.RUN_PHASES[dlg._phase_idx].label}"
        assert gui.RUN_PHASES[dlg._phase_idx].marker == f"run: ---- {name}"
    assert seen == sorted(seen)
    _log(dlg, "run complete. Open x and check each acceptance row")
    assert dlg.section_label.text() == "Current phase: Complete"
    assert dlg.progress.value() == 100


def test_resumed_run_jumps_over_skipped_stages():
    dlg = _dialog()
    _log(dlg, "run: session already done in this session; skipped")
    _log(dlg, "run: ---- peaks")
    assert dlg.section_label.text() == "Current phase: Focus peaks"
    _log(dlg, "run: ---- depth")  # never back
    assert dlg.section_label.text() == "Current phase: Focus peaks"


def test_bar_moves_with_focus_count_in_peaks():
    dlg = _dialog()
    _log(dlg, "run: ---- peaks")
    start = dlg.progress.value()
    _log(dlg, "peaks: focus 9/16 (preset focus 9)")
    total = sum(p.seconds for p in gui.RUN_PHASES)
    expect = (sum(p.seconds for p in gui.RUN_PHASES[:4]) + 0.5 * 720) / total
    assert dlg.progress.value() == int(100 * expect)
    assert dlg.progress.value() > start


def test_bar_moves_with_points_in_maps_and_counts_saved_points():
    sp = gui.StageProgress()
    assert sp.feed("maps (train mode, 1 averages): axial_xz, axial_yz; 1000 points (0 with a 1-3 cycle clean "
                   "window), about 1000 records, about 0.4 h") == 0.0
    assert sp.feed("maps: axial_xz_train already complete (575 points)") == pytest.approx(0.575)
    assert sp.feed("maps: axial_yz_train: 325 of 425 points to take") == pytest.approx(0.675)
    assert sp.feed("maps: axial_yz_train: 100/325 points, 3.0 min left") == pytest.approx(0.775)
    assert sp.feed("maps: axial_yz_train: 325 points in 9.0 min") == pytest.approx(1.0)
    assert sp.feed("focus  1 peak at ...") is None

    dlg = _dialog()
    _log(dlg, "run: ---- maps")
    _log(dlg, "maps (focus mode, 1 averages): axial_xz; 100 points (0 with a 1-3 cycle clean window), about "
              "200 records, about 0.1 h")
    _log(dlg, "maps: axial_xz_f01: 100 of 100 points to take")
    _log(dlg, "maps: axial_xz_f01: 100 points in 1.0 min")
    assert dlg._phase_fraction == pytest.approx(0.5)
    assert dlg._phases[gui.MAPS_PHASE].seconds == pytest.approx(360)  # the run's own estimate


def test_bar_moves_with_soniq_scans_in_maps():
    sp = gui.StageProgress()
    assert sp.feed("maps (soniq mode: the train free-running at 30.000 ms, 16 cycles; SONIQ's own 2D scans): "
                   "axial_xz, axial_yz; about 2000 points, about 0.3 h") == 0.0
    assert sp.maps_hours == pytest.approx(0.3)
    assert sp.feed("maps: axial_xz already complete (1200 points)") == pytest.approx(0.6)
    assert sp.feed("maps: axial_yz coarse scan: 600 points in 4.5 min") == pytest.approx(0.9)
    assert sp.feed("maps: axial_yz fine scan: 200 points in 1.5 min") == pytest.approx(1.0)


def test_drive_not_adjusted_is_shown_prominently():
    dlg = _dialog()
    assert dlg.drive_label.isHidden()
    _log(dlg, "CHECK: drive not adjusted for this array's sensitivity (no stored value); using the preset's 30 V")
    assert not dlg.drive_label.isHidden() and dlg.drive_not_adjusted


# ---------------------------------------------------------------- the run as its own program
def _child(tmp_path, body: str) -> list[str]:
    """A stand-in for ``ver14_acoustic.py``: a Python program with ``body``."""
    script = tmp_path / "child.py"
    script.write_text("import logging, sys, time\nfrom pathlib import Path\n"
                      "logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')\n"
                      "log = logging.getLogger()\n" + body, encoding="utf-8")
    return [sys.executable, "-u", str(script)]


def _run_worker(argv, command, on_line=None):
    w = gui.RunWorker(argv, command=command)
    lines, seen = [], []
    w.log.connect(lambda formatted, raw: (lines.append((formatted, raw)), on_line and on_line(w, raw)))
    w.finished_run.connect(lambda *a: seen.append(a))
    w.run()  # inline
    return lines, seen


def test_worker_passes_log_lines_and_the_outcome(tmp_path):
    cmd = _child(tmp_path, "log.info('run: ---- depth')\nprint('plain')\nsys.exit(0)\n")
    lines, seen = _run_worker(["run", "--session", str(tmp_path / "s")], cmd)
    assert lines[0][1] == "run: ---- depth" and lines[0][0].endswith("INFO run: ---- depth")
    assert lines[0][0][:8].count(":") == 2  # the time of day, not the date
    assert ("plain", "plain") in lines
    assert seen == [("completed", "", "")]


def test_stop_asks_the_program_and_never_kills_it(tmp_path):
    """Stop writes the stop file; the program sees it, finishes its clean-up and exits 76."""
    sess = tmp_path / "s"
    cmd = _child(tmp_path, f"""
stop = Path(sys.argv[sys.argv.index('--session') + 1]) / {gui.STOP_FILE_NAME!r}
log.info('ready')
while not stop.exists():
    time.sleep(0.02)
time.sleep(0.3)  # the transmitter switching off
log.info('transmitter off')
sys.exit({gui.STOPPED_EXIT})
""")
    lines, seen = _run_worker(["run", "--session", str(sess)], cmd,
                              on_line=lambda w, raw: raw == "ready" and w.request_stop())
    assert [r for _, r in lines] == ["ready", "transmitter off"]
    assert seen == [("stopped", "", "")]
    assert not (sess / gui.STOP_FILE_NAME).exists()  # cleared for the next run
    assert (gui.STOP_FILE_NAME, gui.STOPPED_EXIT) == (v14.STOP_FILE_NAME, v14.STOPPED_EXIT)


def test_setup_message_and_traceback(tmp_path):
    msg = "run stopped: the depth calibration failed (see depth/log.txt). Check the hydrophone"
    _, seen = _run_worker(["run", "--session", str(tmp_path / "s")],
                          _child(tmp_path, f"raise SystemExit({msg!r})\n"))
    assert seen == [("setup", msg, msg)]
    title, text = gui.explain_stop(msg)
    assert title == "Depth calibration failed" and "same session folder" in text

    _, seen = _run_worker(["run", "--session", str(tmp_path / "s")],
                          _child(tmp_path, "raise RuntimeError('SONIQ went away')\n"))
    [(kind, message, details)] = seen
    assert kind == "failed" and message == "RuntimeError: SONIQ went away" and "Traceback" in details


@pytest.mark.parametrize("message, title, advice", [
    ("run stopped: the array is tilted more than 1 deg or the tilt could not be measured (see align/log.txt).",
     "Array tilt check failed", "Use a new session folder"),
    ("run stopped in `maps`: SONIQ's connection was lost 3 times. If SONIQ is still open...",
     "SONIQ's connection was lost", "set 14 bits"),
    ("SoniqError: SONIQ reports no hydrophone sensitivity at this frequency",
     "Run stopped: SONIQ", "use a new session folder"),
])
def test_stop_messages_say_what_to_do(message, title, advice):
    got_title, text = gui.explain_stop(message)
    assert got_title == title and advice in text and text.startswith(message)


def test_timing_give_up_shows_the_steps_own_recovery_text(tmp_path, monkeypatch):
    """When SONIQ gives up on a timing record, the message the step leaves reaches the operator
    whole, without the general advice to change the session folder after a SONIQ restart."""
    base = ["--session", str(tmp_path / "sess"), "--fake"]
    v14.main(["session", *base, "--arm-delay-s", "0", "--refire-after-s", "0.01"])
    real = v14.capture_shot

    def blanked(*a, **k):  # what the real SONIQ answers after giving up (bench, 14 and 23 Dec)
        wf, cap = real(*a, **k)
        return dataclasses.replace(wf, volts=wf.volts * float("nan")), cap
    monkeypatch.setattr(v14, "capture_shot", blanked)
    with pytest.raises(SystemExit) as e:
        v14.main(["timing", *base, "--arm-delay-s", "0"])
    own = str(e.value)
    kind, message, _ = gui.classify_exit(
        1, [own, f"run stopped in `timing` (see the message above). {v14.RUN_STOPPED}"])
    title, text = gui.explain_stop(message)
    assert (kind, title) == ("setup", "Timing: SONIQ gave up waiting")
    assert text.startswith(own) and "set 14 bits" in text and "with the same session folder" in text
    assert v14.RUN_STOPPED not in text


def test_a_step_message_not_about_soniq_gets_no_soniq_advice():
    title, text = gui.explain_stop("timing: no lowv preset at x.\n"
                                   f"run stopped in `timing` (see the message above). {v14.RUN_STOPPED}")
    assert title == "Run stopped by a check" and "no lowv preset" in text


def test_the_copy_of_the_preset_in_the_code_is_refused_for_a_real_run(tmp_path, settings):
    copy = str(v14.BUNDLED_PRESET)
    [problem] = gui.validate(_form(tmp_path, preset=copy))
    assert "installed release" in problem
    assert gui.validate(_form(tmp_path, preset=copy, rehearsal=True)) == []
    assert gui.Ver14Form(settings=settings, read_serials=None).preset_edit.text() == ""  # none offered
    with pytest.raises(SystemExit, match="installed release"):  # the run refuses it as well
        v14.main(gui.build_argv(_form(tmp_path, preset=copy)))


def test_result_line_and_open_report(tmp_path):
    sess = tmp_path / "sess"
    (sess / "analysis").mkdir(parents=True)
    (sess / "analysis" / "report.md").write_text(
        "# VER-14\n\n**Result: NOT PASSED** (18 of 20 acceptance rows pass). The operator checks each row.\n")
    v14.update_session(sess, array_serial="FAKE-TXM0/FAKE-TXM1")
    assert gui.report_result_line(sess) == \
        "Result: NOT PASSED (18 of 20 acceptance rows pass). The operator checks each row."
    dlg = gui.ResultDialog(sess, "FAKE-TXM0")
    assert dlg.result_label.text().startswith("Result: NOT PASSED")
    assert "expected for now" in dlg.not_passed_note.text()
    assert dlg.open_button.isEnabled() and dlg.serial_warning is None and dlg.drive_label is None
    assert gui.ResultDialog(sess, "VA-0099").serial_warning is not None
    assert gui.ResultDialog(sess, drive_not_adjusted=True).drive_label is not None


# ---------------------------------------------------------------- Stop inside a step
def _stop_in_peaks(tmp_path, monkeypatch):
    """Peaks in this process on the simulated tank, with the stop file written after the first line
    scan. Returns (the simulated worlds, HV state when Stop was asked, the exception)."""
    worlds = []

    class World(v14.FakePresetWorld):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            worlds.append(self)
    monkeypatch.setattr(v14, "FakePresetWorld", World)

    sess = tmp_path / "sess"
    base = ["--session", str(sess), "--fake", "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    v14.main(["session", *base])
    v14.update_session(sess, steps_ok=["session", "depth", "align"], depth_ok=True, tilt_ok=True)

    real = v14._scan_line_soniq
    hv_at_stop = []

    def scan(ctx, *a, **k):
        vals = real(ctx, *a, **k)
        if not (sess / v14.STOP_FILE_NAME).exists():
            hv_at_stop.append(worlds[-1].state.get("hv_on"))
            gui.RunWorker(["run", "--session", str(sess)]).request_stop()  # as the Stop button does
        return vals
    monkeypatch.setattr(v14, "_scan_line_soniq", scan)
    with pytest.raises(v14.RunAborted) as e:
        v14.main(["peaks", *base, "--foci", "1", "--peak-repeats", "1"])
    return worlds, hv_at_stop, e.value


def test_stop_file_stops_a_step_with_hv_off_and_soniq_closed(tmp_path, monkeypatch):
    """The stop file ends a step the Ctrl+C way: transmitter stopped, HV off, SONIQ put back and closed."""
    worlds, hv_at_stop, _ = _stop_in_peaks(tmp_path, monkeypatch)
    assert hv_at_stop == [True]
    assert worlds[-1].state["hv_on"] is False
    assert not worlds[-1].soniq.free_running  # the free-running focus was stopped
    assert worlds[-1].soniq.connected is False
    st = v14.session_state(tmp_path / "sess")
    assert "peaks" not in st["steps_ok"] and st["steps_run"][-1]["step"] == "peaks"


@pytest.mark.slow
def test_gui_run_stops_and_resumes_to_the_report(tmp_path):
    """The real program through the worker: Stop in peaks, then Start again to the report."""
    sess = tmp_path / "sess"
    form = _form(tmp_path, rehearsal=True, preset="", session=str(sess))
    plan = tmp_path / "plan.json"
    plan.write_text('{"axial": {"lateral_half_mm": 2, "lateral_step_mm": 2, "z_from_mm": 30, "z_to_mm": 40, '
                    '"z_step_mm": 10}}')
    argv = gui.build_argv(form) + ["--arm-delay-s", "0", "--refire-after-s", "0.01", "--foci", "1",
                                   "--peak-repeats", "1", "--plan", str(plan)]
    cmd = [sys.executable, "-u", str(gui.SCRIPT)]
    lines, seen = _run_worker(argv, cmd, on_line=lambda w, raw: raw.startswith("peaks: focus") and w.request_stop())
    assert seen == [("stopped", "", "")], lines[-20:]
    assert any("STOPPED on request" in r for _, r in lines)
    lines, seen = _run_worker(argv, cmd)
    assert seen == [("completed", "", "")], lines[-20:]
    assert {"peaks", "maps", "timing"} <= set(v14.session_state(sess)["steps_ok"])
    assert gui.report_result_line(sess).startswith("Result: ")
