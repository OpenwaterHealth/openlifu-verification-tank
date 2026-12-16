"""Qt form for the VER-14 acoustic output run (``ver14_acoustic.py run``).

The operator fills in the form (initials, array serial, water temperature
and dissolved oxygen, the clinical preset file, the method-validation
session folder and the session folder for this unit) and clicks Start.
When the form opens, or on "Read from devices", the array serial is read
from the transmitter modules' user configs and the console serial from
the console's, as the run records them. A serial the operator typed is
kept.

The run goes on a background thread while a progress dialog shows the
current stage (session, depth, align, peaks, maps, timing, analyze), a
progress bar and the log. The bar follows the focus count in ``peaks``
and the point count in ``maps``, the two long stages.

Stop asks the run to stop at the next point. The transmitter then stops
with HV off and SONIQ's scope settings are put back, as on Ctrl+C.
Clicking Start again with the same session folder resumes the run.

If a set-up check stops the run (depth calibration, array tilt, missing
method session), its message is shown. When the run completes, the
result line of ``analysis/report.md`` is shown with an "Open report"
button.

"Rehearsal (simulated hardware)" runs on the simulated tank
(``--fake --foci 1-2 --grids axial_xz``, with a 1 s timing arm delay) and needs
no method session.

Example::

    python scripts/ver14_gui.py
    python scripts/ver14_gui.py --theme Dark
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")  # the run draws its plots on the worker thread

from PySide6.QtCore import QSettings, Qt, QThread, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QDesktopServices, QFont, QIcon  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ver14_acoustic as v14  # noqa: E402

from openlifu_verification.gui_common import (  # noqa: E402
    THEME_NAMES,
    RunningDialog,
    _attach_qt_log_handler,
    _LogBridge,
    _Phase,
    apply_theme,
)
from openlifu_verification.device_info import read_lifu_serials  # noqa: E402
from openlifu_verification.paths import APP_ICON  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]

#: Extra arguments of a rehearsal on the simulated tank.
#: The simulated scope gives up 5 s after arming, so the timing stage's 8 s arm
#: delay (for the real SONIQ's long records) is cut to 1 s.
REHEARSAL_ARGS = ["--fake", "--foci", "1-2", "--grids", "axial_xz", "--timing-arm-delay-s", "1"]

#: The stages of ``ver14_acoustic.py run`` with their expected length on
#: the tank (s). Each starts at its ``run: ---- <stage>`` log line.
RUN_PHASES: list[_Phase] = [
    _Phase(None, "Starting", 5.0),
    _Phase("run: ---- session", "Session: devices and scope check", 60.0),
    _Phase("run: ---- depth", "Depth calibration", 120.0),
    _Phase("run: ---- align", "Alignment and array tilt", 360.0),
    _Phase("run: ---- peaks", "Focus peaks", 2400.0),
    _Phase("run: ---- maps", "Field maps", 9000.0),
    _Phase("run: ---- timing", "Pulse timing", 60.0),
    _Phase("run: ---- analyze", "Analysis and report", 60.0),
    _Phase("run complete.", "Complete", 0.0),
]

SETTINGS_ORG = "Openwater"
SETTINGS_APP = "VER14AcousticGUI"
KEY_PRESET = "preset_path"
KEY_METHOD = "method_session"


# ----------------------------------------------------------------------
# Form values -> command line
# ----------------------------------------------------------------------
@dataclass
class RunForm:
    """What the operator entered."""
    operator: str = ""
    array_serial: str = ""
    water_temp_c: str = ""
    water_do_mg_l: str = ""
    preset: str = ""
    method_session: str = ""
    session: str = ""
    rehearsal: bool = False


def default_session_folder(array_serial: str, today: Optional[date] = None) -> str:
    """``runs\\ver14\\<yyyymmdd>_<array serial>`` (relative to the repository)."""
    day = (today or date.today()).strftime("%Y%m%d")
    serial = re.sub(r"[^A-Za-z0-9._-]+", "-", array_serial.strip()) or "array"
    return f"runs\\ver14\\{day}_{serial}"


def resolve_session(text: str) -> Path:
    """The session folder as an absolute path; a relative one is taken
    from the repository folder."""
    p = Path(text.strip().replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def _number(text: str) -> Optional[float]:
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        return None


def validate(form: RunForm) -> list[str]:
    """Problems that keep the run from starting, in plain words (empty: OK)."""
    problems = []
    if not form.operator.strip():
        problems.append("Enter the operator's initials.")
    if not form.array_serial.strip():
        problems.append("Enter the array serial number.")
    t = _number(form.water_temp_c)
    if t is None or not 10.0 <= t <= 40.0:
        problems.append("Enter the water temperature in °C (10 to 40).")
    do = _number(form.water_do_mg_l)
    if do is None or not 0.0 <= do <= 20.0:
        problems.append("Enter the water's dissolved oxygen in mg/L (0 to 20).")
    if form.preset.strip():
        if not Path(form.preset.strip()).is_file():
            problems.append("The clinical preset file does not exist.")
    elif not form.rehearsal:
        problems.append("Choose the clinical preset file from the installed release.")
    if not form.rehearsal:
        m = form.method_session.strip()
        if not m:
            problems.append("Choose the method-validation session folder.")
        elif not Path(m).is_dir():
            problems.append("The method-validation session folder does not exist.")
    if not form.session.strip():
        problems.append("Enter the session folder for this unit.")
    return problems


def build_argv(form: RunForm) -> list[str]:
    """The ``ver14_acoustic.py`` arguments for this form."""
    argv = ["run", "--session", str(resolve_session(form.session)),
            "--operator", form.operator.strip(),
            "--water-temp-c", f"{_number(form.water_temp_c):g}",
            "--water-do-mg-l", f"{_number(form.water_do_mg_l):g}"]
    if form.preset.strip():
        argv += ["--preset", form.preset.strip()]
    if form.rehearsal:
        argv += REHEARSAL_ARGS
    elif form.method_session.strip():
        argv += ["--method-session", form.method_session.strip()]
    return argv


# ----------------------------------------------------------------------
# Progress within the long stages
# ----------------------------------------------------------------------
_PEAKS_RE = re.compile(r"^peaks: focus (\d+)/(\d+)")
_MAPS_TOTAL_RE = re.compile(r"^maps \(.*about (\d+) records")
_MAPS_TODO_RE = re.compile(r"^maps: (\S+): (\d+) of (\d+) points to take")
_MAPS_DONE_RE = re.compile(r"^maps: (\S+): (\d+)/(\d+) points")
_MAPS_STEM_END_RE = re.compile(r"^maps: (\S+): (\d+) points in ")
_MAPS_COMPLETE_RE = re.compile(r"^maps: (\S+) already complete \((\d+) points\)")


class StageProgress:
    """Reads the run's log lines and works out how much of the current
    long stage is done: ``peaks: focus k/n`` lines in peaks, and the
    per-grid point counts in maps."""

    def __init__(self) -> None:
        self.maps_total = 0
        self._size: dict[str, int] = {}   # stem -> points in its grid
        self._base: dict[str, int] = {}   # stem -> points saved before this run
        self._done: dict[str, int] = {}   # stem -> points saved now

    def feed(self, raw: str) -> Optional[float]:
        """Return the share of the stage done after ``raw`` (0..1), or
        None if the line says nothing about it."""
        m = _PEAKS_RE.match(raw)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            return (k - 1) / n if n else None
        m = _MAPS_TOTAL_RE.match(raw)
        if m:
            self.maps_total = int(m.group(1))
            self._size.clear()
            self._base.clear()
            self._done.clear()
            return 0.0
        m = _MAPS_TODO_RE.match(raw)
        if m:
            stem, todo, size = m.group(1), int(m.group(2)), int(m.group(3))
            self._size[stem] = size
            self._base[stem] = self._done[stem] = size - todo
            return self._fraction()
        m = _MAPS_DONE_RE.match(raw)
        if m:
            stem = m.group(1)
            self._done[stem] = self._base.get(stem, 0) + int(m.group(2))
            return self._fraction()
        m = _MAPS_STEM_END_RE.match(raw)
        if m:
            stem = m.group(1)
            self._done[stem] = self._size.get(stem, self._done.get(stem, 0))
            return self._fraction()
        m = _MAPS_COMPLETE_RE.match(raw)
        if m:
            self._done[m.group(1)] = int(m.group(2))
            return self._fraction()
        return None

    def _fraction(self) -> Optional[float]:
        if self.maps_total <= 0:
            return None
        return min(sum(self._done.values()) / self.maps_total, 1.0)


class Ver14RunningDialog(RunningDialog):
    """The shared progress dialog, with a Stop button and the bar
    following the focus and point counts in peaks and maps."""

    def __init__(self, *, on_stop, rehearsal: bool = False,
                 parent: Optional[QWidget] = None):
        super().__init__(
            phases=RUN_PHASES,
            header="VER-14 acoustic run in progress",
            title="VER-14 acoustic output -- Running",
            dry_run=rehearsal,
            on_abort=on_stop,
            abort_text="Stop",
            abort_busy_text="Stopping…",
            abort_tooltip=("Stop at the next point. HV goes off and SONIQ is "
                           "put back. Start again with the same session folder "
                           "to resume."),
            parent=parent,
        )
        if rehearsal:
            self.setWindowTitle("VER-14 acoustic output -- Running  [REHEARSAL]")
        self._stage = StageProgress()
        # No gate tracker here: give the log the room.
        self.terminal.setMinimumHeight(220)
        self.terminal.setMaximumHeight(16777215)
        self.resize(760, 460)

    def _on_raw_log(self, raw: str) -> None:
        f = self._stage.feed(raw)
        if f is not None:
            self.set_phase_fraction(f)

    def _on_abort_clicked(self) -> None:
        super()._on_abort_clicked()
        self.section_label.setText(
            "Stop requested – stopping at the next point…")


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------
class RunWorker(QThread):
    """Runs ``ver14_acoustic.main(argv)`` on a background thread."""

    #: The run completed; payload is the session folder.
    completed = Signal(str)
    #: The operator stopped the run (Stop button).
    stopped = Signal()
    #: A set-up check stopped the run; payload is its message.
    setup_stopped = Signal(str)
    #: Any other error; payload is the traceback.
    failed = Signal(str)

    def __init__(self, argv: list[str], parent=None):
        super().__init__(parent)
        self.argv = list(argv)

    def request_stop(self) -> None:
        """Called from the GUI thread."""
        v14.ABORT.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        v14.ABORT.clear()
        try:
            v14.main(self.argv)
            self.completed.emit(self.argv[self.argv.index("--session") + 1])
        except v14.RunAborted:
            self.stopped.emit()
        except SystemExit as e:
            if e.code in (None, 0):
                self.completed.emit(self.argv[self.argv.index("--session") + 1])
            else:
                self.setup_stopped.emit(str(e.code))
        except Exception:  # noqa: BLE001 - shown to the operator
            tb = traceback.format_exc()
            logger.error("run failed:\n%s", tb)
            self.failed.emit(tb)
        finally:
            v14.ABORT.clear()


# ----------------------------------------------------------------------
# End of run
# ----------------------------------------------------------------------
def report_result_line(session: Path) -> Optional[str]:
    """The ``Result:`` line of ``analysis/report.md`` without markdown."""
    path = session / "analysis" / "report.md"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Result:"):
            return line.replace("**", "").strip()
    return None


class ResultDialog(QDialog):
    """Shows the result line of the report and opens the report."""

    def __init__(self, session: Path, array_serial: str = "",
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("VER-14 acoustic output -- Complete")
        self.report_path = session / "analysis" / "report.md"
        line = report_result_line(session)

        header = QLabel("Run complete")
        f = QFont()
        f.setPointSize(f.pointSize() + 4)
        f.setBold(True)
        header.setFont(f)

        self.result_label = QLabel(line or "The report has no result line.")
        self.result_label.setWordWrap(True)
        rf = QFont()
        rf.setBold(True)
        self.result_label.setFont(rf)

        note = QLabel("Open the report and check each acceptance row (A1–A20).")
        note.setWordWrap(True)
        where = QLabel(f"Report: {self.report_path}")
        where.setProperty("role", "subtle")
        where.setWordWrap(True)
        where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(header)
        layout.addWidget(self.result_label)
        layout.addWidget(note)

        self.serial_warning = None
        st = v14.session_state(session)
        device_sn = str(st.get("array_serial") or "")
        if array_serial and device_sn and array_serial.strip() not in device_sn:
            self.serial_warning = QLabel(
                f"The connected array reports serial {device_sn}, not "
                f"{array_serial.strip()} as entered. Check which array is "
                "on the tank before signing the report.")
            self.serial_warning.setProperty("role", "alert")
            self.serial_warning.setWordWrap(True)
            layout.addWidget(self.serial_warning)

        layout.addWidget(where)
        self.open_button = QPushButton("Open report")
        self.open_button.setDefault(True)
        self.open_button.setEnabled(self.report_path.is_file())
        self.open_button.clicked.connect(self.open_report)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.open_button)
        row.addWidget(close)
        layout.addLayout(row)
        self.resize(560, 0)

    def open_report(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.report_path)))


# ----------------------------------------------------------------------
# Serial numbers from the device user configs
# ----------------------------------------------------------------------
def array_serial_from(modules: list[str]) -> str:
    """The array serial as the run records it: the TXM modules' serials,
    each once, joined with "/"."""
    return "/".join(dict.fromkeys(sn for sn in modules if sn))


def serial_status(serials: Optional[dict], error: str = "") -> tuple[str, str]:
    """Operator-facing notes for the array and console serial fields,
    from :func:`read_lifu_serials`'s result (or the error it raised)."""
    if serials is None:
        return "Could not read the devices: type the serial from the array label", ""
    if not serials.get("tx_connected"):
        array = "Transmitter not connected: type the serial from the array label"
    elif not array_serial_from(serials.get("modules") or []):
        array = "No serial in the TXM user config: type it from the array label"
    elif not all(serials["modules"]):
        array = "Read from the TXM user configs (one module has no serial)"
    else:
        array = "Read from the TXM user config"
    if not serials.get("console_connected"):
        console = "Console not connected"
    elif not serials.get("console"):
        console = "No serial in the console user config"
    else:
        console = "Read from the console user config"
    return array, console


class _SerialReader(QThread):
    """Reads the serials once, off the GUI thread. Emits
    ``done(serials or None, error)``."""

    done = Signal(object, str)

    def __init__(self, read: Callable[[], dict], parent=None):
        super().__init__(parent)
        self._read = read

    def run(self) -> None:
        try:
            serials = self._read()
        except Exception as e:  # noqa: BLE001 - shown to the operator
            logger.warning("Could not read the device serial numbers: %s", e)
            self.done.emit(None, str(e))
            return
        self.done.emit(serials, "")


# ----------------------------------------------------------------------
# Form
# ----------------------------------------------------------------------
class Ver14Form(QDialog):
    """The start screen: what the run needs, then Start."""

    def __init__(self, settings: Optional[QSettings] = None,
                 read_serials: Optional[Callable[[], dict]] = read_lifu_serials,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("VER-14 acoustic output run")
        self._read_serials = read_serials
        self._serial_reader: Optional[_SerialReader] = None
        self._serial_autofill = ""  # what the devices filled in, if the operator kept it
        self._shown_once = False
        self._settings = settings if settings is not None else QSettings(
            SETTINGS_ORG, SETTINGS_APP)

        header = QLabel("VER-14 acoustic output run")
        f = QFont()
        f.setPointSize(f.pointSize() + 4)
        f.setBold(True)
        header.setFont(f)
        intro = QLabel("Fill in every field, then click Start. The run takes "
                       "about 3.5 hours.")
        intro.setProperty("role", "subtle")
        intro.setWordWrap(True)

        # --- Operator and unit ---
        unit = QGroupBox("Operator and unit")
        uf = self._form(unit)
        self.operator_edit = QLineEdit()
        self.operator_edit.setPlaceholderText("e.g. PH")
        self.operator_edit.setMaxLength(8)
        self.serial_edit = QLineEdit()
        self.serial_edit.setPlaceholderText("as on the array label")
        self.read_button = QPushButton("Read from devices")
        self.read_button.setToolTip(
            "Read the serial numbers from the transmitter (TXM) and console "
            "user configs. Plug in the array and console first.")
        self.read_button.clicked.connect(self.read_from_devices)
        self.read_button.setEnabled(read_serials is not None)
        serial_row = QWidget()
        sr = QHBoxLayout(serial_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.addWidget(self.serial_edit, 1)
        sr.addWidget(self.read_button)
        self.serial_note = QLabel("")
        self.serial_note.setProperty("role", "subtle")
        self.serial_note.setWordWrap(True)
        self.console_edit = QLineEdit()
        self.console_edit.setReadOnly(True)
        self.console_edit.setPlaceholderText("read from the console")
        self.console_note = QLabel("")
        self.console_note.setProperty("role", "subtle")
        self.console_note.setWordWrap(True)
        uf.addRow("Operator initials", self.operator_edit)
        uf.addRow("Array serial", serial_row)
        uf.addRow("", self.serial_note)
        uf.addRow("Console serial", self.console_edit)
        uf.addRow("", self.console_note)

        # --- Water ---
        water = QGroupBox("Water")
        wf = self._form(water)
        self.temp_edit = QLineEdit()
        self.temp_edit.setPlaceholderText("e.g. 22.0")
        self.do_edit = QLineEdit()
        self.do_edit.setPlaceholderText("e.g. 3.5")
        wf.addRow("Temperature (°C)", self.temp_edit)
        wf.addRow("Dissolved oxygen (mg/L)", self.do_edit)

        # --- Files ---
        files = QGroupBox("Files")
        ff = self._form(files)
        self.preset_edit = QLineEdit(str(self._settings.value(KEY_PRESET, "") or ""))
        self.preset_edit.setPlaceholderText("preset settings JSON from the installed release")
        ff.addRow("Clinical preset file",
                  self._with_browse(self.preset_edit, self._browse_preset))
        self.method_edit = QLineEdit(str(self._settings.value(KEY_METHOD, "") or ""))
        self.method_edit.setPlaceholderText("session folder of the method validation")
        ff.addRow("Method-validation session",
                  self._with_browse(self.method_edit, self._browse_method))
        self.session_edit = QLineEdit(default_session_folder(""))
        self._session_auto = True
        self.session_edit.textEdited.connect(self._on_session_edited)
        ff.addRow("Session folder",
                  self._with_browse(self.session_edit, self._browse_session))
        self.serial_edit.textChanged.connect(self._on_serial_changed)

        self.rehearsal_check = QCheckBox("Rehearsal (simulated hardware)")
        self.rehearsal_check.setToolTip(
            "Run on the simulated tank, with no hardware: foci 1-2 and one "
            "axial map. Needs no method-validation session.")
        self.rehearsal_check.toggled.connect(self._on_rehearsal_toggled)

        self.problems_label = QLabel("")
        self.problems_label.setProperty("role", "alert")
        self.problems_label.setWordWrap(True)
        self.problems_label.hide()

        self.start_button = QPushButton("Start")
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self._on_start)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addWidget(self.rehearsal_check)
        buttons.addStretch(1)
        buttons.addWidget(self.start_button)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(header)
        layout.addWidget(intro)
        layout.addWidget(unit)
        layout.addWidget(water)
        layout.addWidget(files)
        layout.addWidget(self.problems_label)
        layout.addLayout(buttons)
        self.resize(760, 0)

    # --- layout helpers ---
    @staticmethod
    def _form(group: QGroupBox) -> QFormLayout:
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        return form

    @staticmethod
    def _with_browse(edit: QLineEdit, on_browse) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        b = QPushButton("Browse…")
        b.clicked.connect(on_browse)
        row.addWidget(b)
        return w

    # --- serial numbers from the devices ---
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._shown_once:
            self._shown_once = True
            self.read_from_devices()

    def read_from_devices(self) -> None:
        """Read the TXM and console serials in the background; Start
        waits until the read is done (the run needs the USB ports)."""
        if self._read_serials is None or (
                self._serial_reader is not None and self._serial_reader.isRunning()):
            return
        self.serial_note.setText("Reading the device user configs\u2026")
        self.console_note.setText("")
        self.read_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self._serial_reader = _SerialReader(self._read_serials, self)
        self._serial_reader.done.connect(self.on_serials_read)
        self._serial_reader.start()

    def on_serials_read(self, serials: Optional[dict], error: str = "") -> None:
        """Fill the serial fields from what the devices report. A serial
        the operator typed is kept."""
        self.read_button.setEnabled(self._read_serials is not None)
        self.start_button.setEnabled(True)
        array_note, console_note = serial_status(serials, error)
        array = array_serial_from((serials or {}).get("modules") or [])
        typed = self.serial_edit.text().strip()
        if array and (not typed or typed == self._serial_autofill):
            self._serial_autofill = array
            self.serial_edit.setText(array)
        elif array and typed != array:
            array_note = (f"The TXM user config says {array}; keeping the "
                          "serial typed here")
        self.serial_note.setText(array_note)
        self.serial_note.setToolTip(error)
        self.console_edit.setText((serials or {}).get("console") or "")
        self.console_note.setText(console_note)

    def done(self, result: int) -> None:
        if self._serial_reader is not None:
            self._serial_reader.wait()
        super().done(result)

    # --- field behaviour ---
    def _on_serial_changed(self, text: str) -> None:
        if self._session_auto:
            self.session_edit.setText(default_session_folder(text))

    def _on_session_edited(self, _text: str) -> None:
        self._session_auto = False

    def _on_rehearsal_toggled(self, on: bool) -> None:
        self.method_edit.setEnabled(not on)

    def _browse_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Clinical preset file", self.preset_edit.text(),
            "Preset settings (*.json);;All files (*)")
        if path:
            self.preset_edit.setText(str(Path(path)))

    def _browse_method(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Method-validation session folder", self.method_edit.text())
        if path:
            self.method_edit.setText(str(Path(path)))

    def _browse_session(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Session folder", str(resolve_session(self.session_edit.text()).parent))
        if path:
            self._session_auto = False
            self.session_edit.setText(str(Path(path)))

    # --- values ---
    def form(self) -> RunForm:
        return RunForm(
            operator=self.operator_edit.text(),
            array_serial=self.serial_edit.text(),
            water_temp_c=self.temp_edit.text(),
            water_do_mg_l=self.do_edit.text(),
            preset=self.preset_edit.text(),
            method_session=self.method_edit.text(),
            session=self.session_edit.text(),
            rehearsal=self.rehearsal_check.isChecked(),
        )

    def remember(self) -> None:
        """Keep the preset and method folder for the next run."""
        form = self.form()
        if form.preset.strip():
            self._settings.setValue(KEY_PRESET, form.preset.strip())
        if form.method_session.strip():
            self._settings.setValue(KEY_METHOD, form.method_session.strip())
        self._settings.sync()

    def show_problems(self, problems: list[str]) -> None:
        self.problems_label.setText("\n".join(problems))
        self.problems_label.setVisible(bool(problems))

    def _on_start(self) -> None:
        form = self.form()
        problems = validate(form)
        self.show_problems(problems)
        if problems:
            return
        self.remember()
        run_once(form, parent=self)


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------
def run_once(form: RunForm, parent: Optional[QWidget] = None) -> str:
    """Run once with the progress dialog; show the outcome. Returns the
    outcome kind: completed, stopped, setup, failed."""
    argv = build_argv(form)
    bridge = _LogBridge()
    handler = _attach_qt_log_handler(bridge)
    worker = RunWorker(argv)
    dlg = Ver14RunningDialog(on_stop=worker.request_stop,
                             rehearsal=form.rehearsal, parent=parent)
    bridge.message.connect(dlg.on_log, Qt.ConnectionType.QueuedConnection)
    outcome: dict = {"kind": None, "payload": ""}

    def _done(kind: str, payload: str = "") -> None:
        outcome.update(kind=kind, payload=payload)
        dlg.done(QDialog.DialogCode.Accepted)

    worker.completed.connect(lambda s: _done("completed", s))
    worker.stopped.connect(lambda: _done("stopped"))
    worker.setup_stopped.connect(lambda m: _done("setup", m))
    worker.failed.connect(lambda tb: _done("failed", tb))
    logger.info("VER-14 GUI starting: ver14_acoustic.py %s", " ".join(argv))
    worker.start()
    dlg.exec()
    worker.wait()
    logging.getLogger().removeHandler(handler)

    kind = outcome["kind"]
    if kind == "completed":
        # A rehearsal records the simulated array, so its serial is not compared.
        ResultDialog(Path(outcome["payload"]), "" if form.rehearsal else form.array_serial,
                     parent).exec()
    elif kind == "stopped":
        QMessageBox.information(
            parent, "Run stopped",
            "The run was stopped. The transmitter is off (HV off) and "
            "SONIQ's scope settings are restored.\n\n"
            "To resume, click Start again with the same session folder. "
            "The finished stages and points are kept.")
    elif kind == "setup":
        QMessageBox.warning(parent, "Run stopped by a set-up check",
                            outcome["payload"])
    elif kind == "failed":
        box = QMessageBox(QMessageBox.Icon.Critical, "Run failed",
                          "The run stopped with an unexpected error. HV is "
                          "off. Click Show Details for the error, and keep "
                          "the session folder for the record.", parent=parent)
        box.setDetailedText(outcome["payload"])
        box.exec()
    return kind or "failed"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VER-14 acoustic output run (form and progress).")
    p.add_argument("--theme", choices=THEME_NAMES, default="Light")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if APP_ICON.is_file():
        app.setWindowIcon(QIcon(str(APP_ICON)))
    apply_theme(app, args.theme)
    Ver14Form().exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
