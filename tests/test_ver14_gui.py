"""VER-14 acoustic GUI: form -> command line, progress through the run's
stages, and Stop leaving the simulated transmitter with HV off."""
from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ver14_gui as gui  # noqa: E402
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

v14 = gui.v14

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
                  preset=str(preset), method_session=str(method), session=str(tmp_path / "sess"))
    values.update(kw)
    return gui.RunForm(**values)


# ---------------------------------------------------------------- form -> argv
def test_argv_for_a_unit(tmp_path):
    form = _form(tmp_path)
    assert gui.validate(form) == []
    assert gui.build_argv(form) == [
        "run", "--session", str(tmp_path / "sess"), "--operator", "PH", "--water-temp-c", "22.5",
        "--water-do-mg-l", "3.1", "--preset", form.preset, "--method-session", form.method_session]


def test_argv_for_a_rehearsal_needs_no_method_session(tmp_path):
    form = _form(tmp_path, rehearsal=True, method_session="", preset="", water_temp_c="22,0")
    assert gui.validate(form) == []
    argv = gui.build_argv(form)
    assert argv[-7:] == ["--fake", "--foci", "1-2", "--grids", "axial_xz", "--timing-arm-delay-s", "1"]
    assert "--method-session" not in argv and "--preset" not in argv
    assert argv[argv.index("--water-temp-c") + 1] == "22"
    # A method folder left in the form is not passed to a rehearsal.
    assert "--method-session" not in gui.build_argv(_form(tmp_path, rehearsal=True))


def test_validate_names_each_missing_field(tmp_path):
    problems = gui.validate(gui.RunForm())
    assert problems == [
        "Enter the operator's initials.",
        "Enter the array serial number.",
        "Enter the water temperature in °C (10 to 40).",
        "Enter the water's dissolved oxygen in mg/L (0 to 20).",
        "Choose the clinical preset file from the installed release.",
        "Choose the method-validation session folder.",
        "Enter the session folder for this unit.",
    ]
    bad = _form(tmp_path, water_temp_c="72", method_session=str(tmp_path / "nope"))
    assert gui.validate(bad) == ["Enter the water temperature in °C (10 to 40).",
                                 "The method-validation session folder does not exist."]


def test_default_session_folder_is_relative_to_the_repo():
    text = gui.default_session_folder("VA 0012", today=date(2026, 12, 14))
    assert text == "runs\\ver14\\20261214_VA-0012"
    assert gui.resolve_session(text) == gui.ROOT / "runs" / "ver14" / "20261214_VA-0012"


def test_form_widgets_map_to_argv_and_remember_files(tmp_path, settings):
    dlg = gui.Ver14Form(settings=settings)
    f = _form(tmp_path)
    dlg.operator_edit.setText(f.operator)
    dlg.serial_edit.setText(f.array_serial)
    assert dlg.session_edit.text() == gui.default_session_folder("VA-0012")
    dlg.temp_edit.setText(f.water_temp_c)
    dlg.do_edit.setText(f.water_do_mg_l)
    dlg.preset_edit.setText(f.preset)
    dlg.method_edit.setText(f.method_session)
    dlg.session_edit.setText(f.session)
    dlg.session_edit.textEdited.emit(f.session)  # as typed: no longer follows the serial
    dlg.serial_edit.setText("VA-0013")
    assert dlg.form() == f.__class__(**{**f.__dict__, "array_serial": "VA-0013"})
    dlg.remember()
    again = gui.Ver14Form(settings=settings)
    assert again.preset_edit.text() == f.preset and again.method_edit.text() == f.method_session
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
    assert dlg.session_edit.text() == gui.default_session_folder("VA-0012")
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
    dlg = gui.Ver14Form(settings=settings)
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
    assert [p.seconds / 60 for p in gui.RUN_PHASES[1:-1]] == [1, 2, 6, 40, 150, 1, 1]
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
    expect = (sum(p.seconds for p in gui.RUN_PHASES[:4]) + 0.5 * 2400) / total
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


# ---------------------------------------------------------------- outcomes
def _worker_outcome(argv):
    w = gui.RunWorker(argv)
    seen = []
    w.completed.connect(lambda s: seen.append(("completed", s)))
    w.stopped.connect(lambda: seen.append(("stopped", "")))
    w.setup_stopped.connect(lambda m: seen.append(("setup", m)))
    w.failed.connect(lambda tb: seen.append(("failed", tb)))
    w.run()  # inline
    return seen


def test_setup_check_message_and_traceback(monkeypatch, tmp_path):
    msg = "run stopped: the depth calibration failed (see depth/log.txt)."

    def _setup(argv):
        raise SystemExit(msg)
    monkeypatch.setattr(v14, "main", _setup)
    assert _worker_outcome(["run", "--session", str(tmp_path)]) == [("setup", msg)]

    def _boom(argv):
        raise RuntimeError("SONIQ went away")
    monkeypatch.setattr(v14, "main", _boom)
    [(kind, tb)] = _worker_outcome(["run", "--session", str(tmp_path)])
    assert kind == "failed" and "Traceback" in tb and "SONIQ went away" in tb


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
    assert dlg.open_button.isEnabled() and dlg.serial_warning is None
    assert gui.ResultDialog(sess, "VA-0099").serial_warning is not None


def _stop_in_peaks(tmp_path, monkeypatch):
    """Rehearsal run from peaks (session, depth, align marked done) with Stop pressed after the first
    peak-search record. Returns (argv, the simulated worlds, HV state when Stop was pressed, outcome)."""
    worlds = []

    class World(v14.FakePresetWorld):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            worlds.append(self)
    monkeypatch.setattr(v14, "FakePresetWorld", World)

    sess = tmp_path / "sess"
    form = _form(tmp_path, rehearsal=True, preset="", session=str(sess))  # the bundled preset
    argv = gui.build_argv(form) + FAST + ["--foci", "1", "--peak-repeats", "1"]
    v14.main(["session", "--session", str(sess), "--fake", *FAST])
    v14.update_session(sess, steps_ok=["session", "depth", "align"], depth_ok=True, tilt_ok=True)

    real_take = v14.take
    hv_at_stop = []

    def take(ctx, *a, **k):
        rows = real_take(ctx, *a, **k)
        if ctx.step.path.name == "peaks" and not v14.ABORT.is_set():
            hv_at_stop.append(worlds[-1].state.get("hv_on"))
            gui.RunWorker(argv).request_stop()  # as the Stop button does
        return rows
    monkeypatch.setattr(v14, "take", take)
    outcome = _worker_outcome(argv)
    monkeypatch.setattr(v14, "take", real_take)
    return argv, worlds, hv_at_stop, outcome


def test_stop_turns_hv_off_and_closes_soniq(tmp_path, monkeypatch):
    """Stop during the peak search ends the run the Ctrl+C way: HV off, SONIQ put back and closed."""
    _, worlds, hv_at_stop, outcome = _stop_in_peaks(tmp_path, monkeypatch)
    assert outcome == [("stopped", "")]
    assert hv_at_stop == [True]
    assert worlds[-1].state["hv_on"] is False
    assert worlds[-1].soniq.connected is False
    st = v14.session_state(tmp_path / "sess")
    assert "peaks" not in st["steps_ok"] and st["steps_run"][-1]["step"] == "peaks"
    assert not v14.ABORT.is_set()


@pytest.mark.slow
def test_rerun_after_stop_resumes_to_the_report(tmp_path, monkeypatch):
    """The same command again carries on from where Stop left it, to the report."""
    argv, worlds, _, outcome = _stop_in_peaks(tmp_path, monkeypatch)
    assert outcome == [("stopped", "")]
    sess = tmp_path / "sess"
    plan = tmp_path / "plan.json"
    plan.write_text('{"axial": {"lateral_half_mm": 2, "lateral_step_mm": 2, "z_from_mm": 30, "z_to_mm": 40, '
                    '"z_step_mm": 10}}')
    seen = _worker_outcome(argv + ["--plan", str(plan)])
    assert seen == [("completed", str(sess))], seen
    assert worlds[-1].state["hv_on"] is False
    assert {"peaks", "maps", "timing"} <= set(v14.session_state(sess)["steps_ok"])
    assert gui.report_result_line(sess).startswith("Result: ")
