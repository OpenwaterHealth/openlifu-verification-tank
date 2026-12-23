"""Qt form for the VER-14 acoustic output run (``ver14_acoustic.py run``).

The form takes the operator through one array on the tank, in order:

1. Park the hydrophone: SONIQ moves z to 60 mm first (after an element
   scan it may be 12 mm from the array), then x and y to 0.
2. Swap the array (seat it in the holder's corners, clear bubbles from its
   face, reconnect it; do not move the hydrophone) and confirm.
3. The array and console serials are read from the device user configs,
   and a new session folder is suggested from the array serial and the
   date.
4. Start. A progress dialog shows the stage (session, depth, align, peaks,
   maps, timing, analyze), a progress bar and the log.

The run is ``ver14_acoustic.py run`` started as its own program, exactly
as from the command line, so each step also runs as its own program (a
fresh SONIQ connection per step: what has worked on the bench). Its log
comes back through its output.

Stop writes a stop file in the session folder. The run stops at the next
line scan, map point or SONIQ scan (a SONIQ plane scan runs for minutes and
is not interrupted), switches the transmitter off and puts SONIQ's scope
back, as on Ctrl+C. The run is never killed. Start again with the same
session folder to resume.

If a check stops the run (depth calibration, array tilt, SONIQ's connection
lost), the message says what to do. At the end the result line of
``analysis/report.md`` is shown with an "Open report" button; NOT PASSED is
expected while the acceptance limits are drafts.

"Rehearsal (simulated hardware)" runs on the simulated tank
(``--fake --foci 1-2 --grids axial_xz``) and needs no method
session; parking is simulated.

Example::

    python scripts/ver14_gui.py
    python scripts/ver14_gui.py --theme Dark
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QSettings, Qt, QThread, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (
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

from openlifu_verification.gui_common import (
    THEME_NAMES,
    RunningDialog,
    _Phase,
    apply_theme,
)
from openlifu_verification.device_info import read_lifu_serials
from openlifu_verification.paths import APP_ICON
from openlifu_verification.preset_foci import BUNDLED_PRESET

logger = logging.getLogger(__name__)

SCRIPT = Path(__file__).resolve().with_name("ver14_acoustic.py")

# Kept in step with ver14_acoustic.py (not imported: the GUI runs it as a program).
STOP_FILE_NAME = "STOP_REQUESTED"
STOPPED_EXIT = 76

#: Extra arguments of a rehearsal on the simulated tank.
REHEARSAL_ARGS = ["--fake", "--foci", "1-2", "--grids", "axial_xz"]

#: Arguments every run gets, as in the 18 Dec session.
RUN_DEFAULT_ARGS = ["--align-half-mm", "12", "--clean-start-margin-us", "2"]

#: The method-validation session these runs use, until one is chosen.
DEFAULT_METHOD_SESSION = "runs\\ver14\\development_20261211"

#: The stages of ``ver14_acoustic.py run`` with their length on the tank (s),
#: from 18 Dec. Each starts at its ``run: ---- <stage>`` log line. The maps
#: stage takes the length the run logs for it when it starts.
RUN_PHASES: list[_Phase] = [
    _Phase(None, "Starting", 10.0),
    _Phase("run: ---- session", "Session: devices and scope check", 60.0),
    _Phase("run: ---- depth", "Depth calibration", 120.0),
    _Phase("run: ---- align", "Alignment and array tilt", 240.0),
    _Phase("run: ---- peaks", "Focus peaks", 720.0),
    _Phase("run: ---- maps", "Field maps", 3000.0),
    _Phase("run: ---- timing", "Pulse timing", 180.0),
    _Phase("run: ---- analyze", "Analysis and report", 60.0),
    _Phase("run complete.", "Complete", 0.0),
]
MAPS_PHASE = [p.label for p in RUN_PHASES].index("Field maps")

SETTINGS_ORG = "Openwater"
SETTINGS_APP = "VER14AcousticGUI"
KEY_PRESET = "preset_path"
KEY_TIMING = "timing_preset_path"
KEY_METHOD = "method_session"

DRIVE_NOT_ADJUSTED = "drive not adjusted"
DRIVE_WARNING = ("Drive not adjusted: this array has no stored sensitivity, so the preset's own "
                 "voltage is used and its results are not comparable with other arrays. The run "
                 "carries on.")
NOT_PASSED_NOTE = ("NOT PASSED is expected for now: the acceptance limits are still drafts. It is not "
                   "an operator error. Keep the session folder; the report is reviewed separately.")
NEW_SESSION_ADVICE = ("Use a new session folder (click New next to Session folder): a rerun in the same "
                      "folder skips a depth calibration that already passed.")
SONIQ_ADVICE = ("If SONIQ is still open, click Start again with the same session folder: finished steps "
                "and maps are kept. If SONIQ closed or was restarted, its position zero may be lost: set "
                "14 bits in its oscilloscope dialog, check the position it shows, and use a new session "
                "folder (click New next to Session folder).")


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
    timing_preset: str = ""
    method_session: str = ""
    session: str = ""
    rehearsal: bool = False
    array_swapped: bool = False


def _clean_serial(serial: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", serial.strip()).strip("-") or "array"


def default_session_folder(array_serial: str, today: Optional[date] = None) -> str:
    """``runs\\ver14\\<yyyymmdd>_<array serial>`` (relative to the repository)."""
    day = (today or date.today()).strftime("%Y%m%d")
    return f"runs\\ver14\\{day}_{_clean_serial(array_serial)}"


def new_session_folder(array_serial: str, today: Optional[date] = None) -> str:
    """:func:`default_session_folder`, or with ``_2``, ``_3``... added if a
    folder of that name already exists: a new session every time."""
    base = default_session_folder(array_serial, today)
    text, n = base, 1
    while resolve_session(text).exists():
        n += 1
        text = f"{base}_{n}"
    return text


def resolve_session(text: str) -> Path:
    """A folder as an absolute path; a relative one is taken from the
    repository folder."""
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
    if not form.rehearsal and not form.array_swapped:
        problems.append("Confirm step 2: the array is seated, free of bubbles and connected.")
    if not form.operator.strip():
        problems.append("Enter the operator's initials.")
    if not form.array_serial.strip():
        problems.append("Enter the array serial number.")
    t = _number(form.water_temp_c)
    if t is None or not 10.0 <= t <= 40.0:
        problems.append("Enter the water temperature in \u00b0C (10 to 40).")
    if form.water_do_mg_l.strip():
        do = _number(form.water_do_mg_l)
        if do is None or not 0.0 <= do <= 20.0:
            problems.append("Dissolved oxygen must be in mg/L (0 to 20), or left blank if not measured.")
    if form.preset.strip():
        if not Path(form.preset.strip()).is_file():
            problems.append("The clinical preset file does not exist.")
        elif not form.rehearsal and Path(form.preset.strip()).resolve() == BUNDLED_PRESET.resolve():
            problems.append("Choose the clinical preset from the installed release: the copy kept with this "
                            "code is for rehearsals only.")
    elif not form.rehearsal:
        problems.append("Choose the clinical preset file.")
    if form.timing_preset.strip() and not Path(form.timing_preset.strip()).is_file():
        problems.append("The timing (lowv) preset file does not exist.")
    if not form.rehearsal:
        m = form.method_session.strip()
        if not m:
            problems.append("Choose the method-validation session folder.")
        elif not resolve_session(m).is_dir():
            problems.append("The method-validation session folder does not exist.")
    if not form.session.strip():
        problems.append("Enter the session folder for this array.")
    return problems


def build_argv(form: RunForm) -> list[str]:
    """The ``ver14_acoustic.py`` arguments for this form."""
    argv = ["run", "--session", str(resolve_session(form.session)),
            "--operator", form.operator.strip(),
            "--water-temp-c", f"{_number(form.water_temp_c):g}"]
    if form.water_do_mg_l.strip():
        argv += ["--water-do-mg-l", f"{_number(form.water_do_mg_l):g}"]
    if form.preset.strip():
        argv += ["--preset", form.preset.strip()]
    if form.timing_preset.strip():
        argv += ["--timing-preset", form.timing_preset.strip()]
    argv += RUN_DEFAULT_ARGS
    if form.rehearsal:
        argv += REHEARSAL_ARGS
    elif form.method_session.strip():
        argv += ["--method-session", str(resolve_session(form.method_session))]
    return argv


# ----------------------------------------------------------------------
# Progress within the long stages
# ----------------------------------------------------------------------
_PEAKS_RE = re.compile(r"^peaks: focus (\d+)/(\d+)")
_MAPS_TOTAL_RE = re.compile(r"^maps \(.*about (\d+) (?:records|points), about ([\d.]+) h")
_MAPS_TODO_RE = re.compile(r"^maps: (\S+): (\d+) of (\d+) points to take")
_MAPS_DONE_RE = re.compile(r"^maps: (\S+): (\d+)/(\d+) points")
_MAPS_STEM_END_RE = re.compile(r"^maps: (\S+): (\d+) points in ")
_MAPS_SCAN_RE = re.compile(r"^maps: (\S+) (\w+) scan: (\d+) points in ")
_MAPS_COMPLETE_RE = re.compile(r"^maps: (\S+) already complete \((\d+) points\)")


class StageProgress:
    """Reads the run's log lines and works out how much of the current
    long stage is done: ``peaks: focus k/n`` lines in peaks; in maps the
    SONIQ scans (soniq mode) or the per-grid point counts (other modes).
    ``maps_hours`` is the length the maps stage announced."""

    def __init__(self) -> None:
        self.maps_total = 0
        self.maps_hours: Optional[float] = None
        self._size: dict[str, int] = {}   # stem -> points in its grid
        self._base: dict[str, int] = {}   # stem -> points saved before this run
        self._done: dict[str, int] = {}   # stem (or grid + scan) -> points done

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
            self.maps_hours = float(m.group(2))
            self._size.clear()
            self._base.clear()
            self._done.clear()
            return 0.0
        m = _MAPS_SCAN_RE.match(raw)
        if m:
            self._done[f"{m.group(1)} {m.group(2)}"] = int(m.group(3))
            return self._fraction()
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
            if stem in self._size:
                self._done[stem] = self._size[stem]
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
    """The shared progress dialog, with a Stop button, the bar following
    peaks and maps, and a warning if the drive was not adjusted."""

    def __init__(self, *, on_stop, rehearsal: bool = False,
                 parent: Optional[QWidget] = None):
        self.drive_label = QLabel(DRIVE_WARNING)
        self.drive_label.setProperty("role", "alert")
        self.drive_label.setWordWrap(True)
        self.drive_label.hide()
        super().__init__(
            phases=RUN_PHASES,
            header="VER-14 acoustic run in progress",
            title="VER-14 acoustic output -- Running",
            dry_run=rehearsal,
            on_abort=on_stop,
            abort_text="Stop",
            abort_busy_text="Stopping\u2026",
            abort_tooltip=("Stop at the next line scan, map point or SONIQ scan. The "
                           "transmitter is switched off and SONIQ put back. Start again "
                           "with the same session folder to resume."),
            extra_widgets=[self.drive_label],
            parent=parent,
        )
        if rehearsal:
            self.setWindowTitle("VER-14 acoustic output -- Running  [REHEARSAL]")
        self.drive_not_adjusted = False
        self._stage = StageProgress()
        # No gate tracker here: give the log the room.
        self.terminal.setMinimumHeight(220)
        self.terminal.setMaximumHeight(16777215)
        self.resize(780, 500)

    def _on_raw_log(self, raw: str) -> None:
        if DRIVE_NOT_ADJUSTED in raw and not self.drive_not_adjusted:
            self.drive_not_adjusted = True
            self.drive_label.show()
        hours = self._stage.maps_hours
        f = self._stage.feed(raw)
        if self._stage.maps_hours is not None and self._stage.maps_hours != hours:
            self.set_phase_seconds(MAPS_PHASE, self._stage.maps_hours * 3600.0)
        if f is not None:
            self.set_phase_fraction(f)

    def _on_abort_clicked(self) -> None:
        super()._on_abort_clicked()
        self.section_label.setText(
            "Stop requested \u2013 stopping after the current line scan, map point or SONIQ "
            "scan (a SONIQ plane scan can take several minutes). The transmitter is then "
            "switched off.")
        self.section_label.setWordWrap(True)


# ----------------------------------------------------------------------
# The run as its own program
# ----------------------------------------------------------------------
_LOG_LINE_RE = re.compile(r"^\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d),\d+ (DEBUG|INFO|WARNING|ERROR|CRITICAL) (.*)$")


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    paths = [str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def classify_exit(code: int, plain: list[str]) -> tuple[str, str, str]:
    """``(kind, message, details)`` of a finished run from its exit code and
    the lines it printed that are not log records (messages, tracebacks).
    kind: completed, stopped, setup (a check or a message), failed (a traceback)."""
    if code == 0:
        return "completed", "", ""
    if code == STOPPED_EXIT:
        return "stopped", "", ""
    text = [ln.rstrip() for ln in plain if ln.strip()]
    traceback_seen = any(ln.startswith("Traceback (most recent call last)") for ln in text)
    messages = [ln for ln in text if not ln.startswith((" ", "\t", "Traceback"))]
    message = "\n".join(messages[-2:]) if messages else f"The run ended with code {code}."
    return ("failed" if traceback_seen else "setup"), message, "\n".join(text)


class RunWorker(QThread):
    """Runs ``ver14_acoustic.py <argv>`` as its own program and passes its
    log on. Stop only asks (a stop file); the program is never killed, so
    a step always gets to switch the transmitter off."""

    #: (formatted line for the log box, the message alone)
    log = Signal(str, str)
    #: (kind, message, details): see :func:`classify_exit`
    finished_run = Signal(str, str, str)

    def __init__(self, argv: list[str], parent=None, command: Optional[list[str]] = None):
        super().__init__(parent)
        self.argv = list(argv)
        self.command = command or [sys.executable, "-u", str(SCRIPT)]
        self.session = Path(self.argv[self.argv.index("--session") + 1])

    @property
    def stop_file(self) -> Path:
        return self.session / STOP_FILE_NAME

    def request_stop(self) -> None:
        """Called from the GUI thread."""
        self.session.mkdir(parents=True, exist_ok=True)
        self.stop_file.write_text("stop requested from the VER-14 GUI\n", encoding="utf-8")

    def run(self) -> None:  # noqa: D401 - QThread entry point
        self.stop_file.unlink(missing_ok=True)
        plain: list[str] = []
        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.Popen([*self.command, *self.argv], cwd=str(ROOT), env=child_env(),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
                                    creationflags=flags)
        except OSError as e:
            self.finished_run.emit("failed", f"Could not start the run: {e}", "")
            return
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            m = _LOG_LINE_RE.match(line)
            if m:
                self.log.emit(f"{m.group(1)} {m.group(2)} {m.group(3)}", m.group(3))
            else:
                plain.append(line)
                if line.strip():
                    self.log.emit(line, line)
        code = proc.wait()
        self.stop_file.unlink(missing_ok=True)
        self.finished_run.emit(*classify_exit(code, plain))


def explain_stop(message: str) -> tuple[str, str]:
    """A title and plain advice for a run that a check stopped."""
    low = message.lower()
    # A step's own message comes before `run`'s "run stopped in ... (see the message above)", whose
    # general SONIQ advice is not the cause.
    cause = "\n".join(ln for ln in message.splitlines() if "(see the message above)" not in ln) or message
    if "timing: soniq gave up" in low:
        return ("Timing: SONIQ gave up waiting",
                f"{cause}\n\nTo run timing again, click Start with the same session folder: the finished "
                "peaks and maps are kept. If the position no longer reads right, use a new session folder "
                "instead (click New next to Session folder).")
    if "depth calibration failed" in low:
        return ("Depth calibration failed",
                f"{message}\n\nCheck the hydrophone for bubbles and the water level, then click Start "
                "again with the same session folder.")
    if "tilted" in low or "tilt could not" in low:
        return ("Array tilt check failed",
                f"{message}\n\nRe-seat the array in the corners of its holder and clear bubbles from its "
                f"face. {NEW_SESSION_ADVICE}")
    if "connection was lost" in low or "no value" in low:
        return "SONIQ's connection was lost", f"{message}\n\n{SONIQ_ADVICE}"
    if "soniq" in cause.lower():
        return "Run stopped: SONIQ", f"{message}\n\n{SONIQ_ADVICE}"
    return "Run stopped by a check", message


# ----------------------------------------------------------------------
# Park the hydrophone
# ----------------------------------------------------------------------
PARK_Z_MM = 60.0


def park_hydrophone(fake: bool = False) -> dict:
    """Move the hydrophone clear of the array: z to 60 mm FIRST (it may be
    12 mm from the array after an element scan), then x and y to 0.
    Returns the position SONIQ reports."""
    from openlifu_verification.soniq_client import FakeSoniq, SoniqClient
    client = (SoniqClient(FakeSoniq(lambda t, pos: t * 0.0)) if fake else SoniqClient())
    with client as soniq:
        soniq.move_abs(z=PARK_Z_MM)
        soniq.move_abs(x=0.0, y=0.0)
        return soniq.position()


class _ParkWorker(QThread):
    """Parks the hydrophone in its own program (a fresh SONIQ connection,
    like a run step). Emits ``done(position or None, error)``."""

    done = Signal(object, str)

    def __init__(self, fake: bool, parent=None, command: Optional[list[str]] = None):
        super().__init__(parent)
        self.fake = fake
        self.command = command or [sys.executable, "-u", str(Path(__file__).resolve())]

    def run(self) -> None:
        args = ["--park"] + (["--fake"] if self.fake else [])
        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            out = subprocess.run([*self.command, *args], cwd=str(ROOT), env=child_env(),
                                 capture_output=True, encoding="utf-8", errors="replace",
                                 stdin=subprocess.DEVNULL, timeout=300, creationflags=flags)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.done.emit(None, str(e))
            return
        lines = [ln for ln in (out.stdout or "").splitlines() if ln.strip()]
        if out.returncode == 0 and lines:
            try:
                self.done.emit(json.loads(lines[-1]), "")
                return
            except ValueError:
                pass
        err = [ln for ln in (out.stderr or "").splitlines() if ln.strip()]
        self.done.emit(None, err[-1] if err else f"parking ended with code {out.returncode}")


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


def session_array_serial(session: Path) -> str:
    try:
        st = json.loads((session / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(st.get("array_serial") or "")


class ResultDialog(QDialog):
    """Shows the result line of the report and opens the report."""

    def __init__(self, session: Path, array_serial: str = "", *,
                 drive_not_adjusted: bool = False, parent: Optional[QWidget] = None):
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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(header)
        layout.addWidget(self.result_label)
        self.not_passed_note = None
        if line and "NOT PASSED" in line:
            self.not_passed_note = QLabel(NOT_PASSED_NOTE)
            self.not_passed_note.setWordWrap(True)
            layout.addWidget(self.not_passed_note)
        self.drive_label = None
        if drive_not_adjusted:
            self.drive_label = QLabel(DRIVE_WARNING.replace(" The run carries on.", ""))
            self.drive_label.setProperty("role", "alert")
            self.drive_label.setWordWrap(True)
            layout.addWidget(self.drive_label)

        self.serial_warning = None
        device_sn = session_array_serial(session)
        if array_serial and device_sn and array_serial.strip() not in device_sn:
            self.serial_warning = QLabel(
                f"The connected array reports serial {device_sn}, not "
                f"{array_serial.strip()} as entered. Check which array is "
                "on the tank.")
            self.serial_warning.setProperty("role", "alert")
            self.serial_warning.setWordWrap(True)
            layout.addWidget(self.serial_warning)

        where = QLabel(f"Session folder: {session}")
        where.setProperty("role", "subtle")
        where.setWordWrap(True)
        where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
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
        self.resize(600, 0)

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
    """The start screen: park, swap, serials, then Start."""

    def __init__(self, settings: Optional[QSettings] = None,
                 read_serials: Optional[Callable[[], dict]] = read_lifu_serials,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("VER-14 acoustic output run")
        self._read_serials = read_serials
        self._serial_reader: Optional[_SerialReader] = None
        self._park_worker: Optional[_ParkWorker] = None
        self._serial_autofill = ""  # what the devices filled in, if the operator kept it
        self._session_auto = True
        self._shown_once = False
        self._settings = settings if settings is not None else QSettings(
            SETTINGS_ORG, SETTINGS_APP)

        header = QLabel("VER-14 acoustic output run")
        f = QFont()
        f.setPointSize(f.pointSize() + 4)
        f.setBold(True)
        header.setFont(f)
        intro = QLabel("Work down the steps, then click Start. A run takes about 1\u00bc hours.")
        intro.setProperty("role", "subtle")
        intro.setWordWrap(True)

        # --- 1. Park ---
        park = QGroupBox("1. Park the hydrophone")
        pl = QVBoxLayout(park)
        ptext = QLabel("SONIQ must be open. The hydrophone moves up to z 60 mm first, then to "
                       "x 0, y 0, clear of the array.")
        ptext.setWordWrap(True)
        self.park_button = QPushButton("Park hydrophone")
        self.park_button.clicked.connect(self.park)
        self.park_note = QLabel("")
        self.park_note.setProperty("role", "subtle")
        self.park_note.setWordWrap(True)
        prow = QHBoxLayout()
        prow.addWidget(self.park_button)
        prow.addWidget(self.park_note, 1)
        pl.addWidget(ptext)
        pl.addLayout(prow)

        # --- 2. Swap ---
        swap = QGroupBox("2. Swap the array")
        sl = QVBoxLayout(swap)
        stext = QLabel("Seat the array in the corners of its holder, clear bubbles from its face "
                       "and reconnect it. Do not move the hydrophone.")
        stext.setWordWrap(True)
        self.swap_check = QCheckBox("Done: the array is seated, free of bubbles and connected")
        self.swap_check.toggled.connect(self._on_swapped)
        sl.addWidget(stext)
        sl.addWidget(self.swap_check)

        # --- 3. Array and water ---
        unit = QGroupBox("3. Array, operator and water")
        uf = self._form(unit)
        self.operator_edit = QLineEdit()
        self.operator_edit.setPlaceholderText("e.g. SK")
        self.operator_edit.setMaxLength(8)
        self.serial_edit = QLineEdit()
        self.serial_edit.setPlaceholderText("read from the array, or as on its label")
        self.read_button = QPushButton("Read from devices")
        self.read_button.setToolTip(
            "Read the serial numbers from the transmitter (TXM) and console "
            "user configs. Connect the array and console first.")
        self.read_button.clicked.connect(self.read_from_devices)
        self.read_button.setEnabled(read_serials is not None)
        self.serial_note = QLabel("")
        self.serial_note.setProperty("role", "subtle")
        self.console_edit = QLineEdit()
        self.console_edit.setReadOnly(True)
        self.console_edit.setPlaceholderText("read from the console")
        self.console_note = QLabel("")
        self.console_note.setProperty("role", "subtle")
        self.temp_edit = QLineEdit()
        self.temp_edit.setPlaceholderText("e.g. 22.0")
        self.do_edit = QLineEdit()
        self.do_edit.setPlaceholderText("leave blank if not measured")
        uf.addRow("Array serial", self._row(self.serial_edit, self.read_button))
        uf.addRow("", self.serial_note)
        uf.addRow("Console serial", self.console_edit)
        uf.addRow("", self.console_note)
        uf.addRow("Operator initials", self.operator_edit)
        uf.addRow("Water temperature (\u00b0C)", self.temp_edit)
        uf.addRow("Dissolved oxygen (mg/L)", self.do_edit)

        # --- Files ---
        files = QGroupBox("4. Files and session folder")
        ff = self._form(files)
        self.preset_edit = QLineEdit(str(self._settings.value(KEY_PRESET, "") or ""))
        self.preset_edit.setPlaceholderText("diathermy_soft_tissue_settings.json (clinical)")
        ff.addRow("Clinical preset", self._row(self.preset_edit, self._browse_button(self._browse_preset)))
        self.timing_edit = QLineEdit(str(self._settings.value(KEY_TIMING, "") or ""))
        self.timing_edit.setPlaceholderText("blank: found next to the clinical preset")
        ff.addRow("Timing (lowv) preset", self._row(self.timing_edit, self._browse_button(self._browse_timing)))
        self.method_edit = QLineEdit(str(self._settings.value(KEY_METHOD, "") or DEFAULT_METHOD_SESSION))
        ff.addRow("Method-validation session",
                  self._row(self.method_edit, self._browse_button(self._browse_method)))
        self.session_edit = QLineEdit(new_session_folder(""))
        self.session_edit.textEdited.connect(self._on_session_edited)
        new_button = QPushButton("New")
        new_button.setToolTip("A new session folder from the array serial and today's date")
        new_button.clicked.connect(self.suggest_new_session)
        ff.addRow("Session folder", self._row(self.session_edit, new_button,
                                              self._browse_button(self._browse_session)))
        self.serial_edit.textChanged.connect(self._on_serial_changed)

        self.rehearsal_check = QCheckBox("Rehearsal (simulated hardware)")
        self.rehearsal_check.setToolTip(
            "Run on the simulated tank, with no hardware: foci 1-2 and one axial map. "
            "Needs no method-validation session; parking is simulated.")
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
        layout.setSpacing(8)
        layout.addWidget(header)
        layout.addWidget(intro)
        layout.addWidget(park)
        layout.addWidget(swap)
        layout.addWidget(unit)
        layout.addWidget(files)
        layout.addWidget(self.problems_label)
        layout.addLayout(buttons)
        self.resize(780, 0)

    # --- layout helpers ---
    @staticmethod
    def _form(group: QGroupBox) -> QFormLayout:
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        return form

    @staticmethod
    def _row(edit: QWidget, *buttons: QWidget) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        for b in buttons:
            row.addWidget(b)
        return w

    @staticmethod
    def _browse_button(on_browse) -> QPushButton:
        b = QPushButton("Browse\u2026")
        b.clicked.connect(on_browse)
        return b

    # --- busy state: Start waits for anything holding SONIQ or the USB ports ---
    def _busy(self) -> bool:
        return any(w is not None and w.isRunning() for w in (self._serial_reader, self._park_worker))

    def _refresh_buttons(self) -> None:
        busy = self._busy()
        self.start_button.setEnabled(not busy)
        self.park_button.setEnabled(not busy)
        self.read_button.setEnabled(self._read_serials is not None and not busy)

    # --- 1. park ---
    def park(self) -> None:
        if self._busy():
            return
        self.park_note.setText("Parking\u2026")
        self._park_worker = _ParkWorker(self.rehearsal_check.isChecked(), self)
        self._park_worker.done.connect(self.on_parked)
        self._park_worker.start()
        self._refresh_buttons()

    def on_parked(self, pos: Optional[dict], error: str = "") -> None:
        if pos is None:
            self.park_note.setText(f"Could not park: {error}. Is SONIQ open?")
        else:
            sim = " (simulated)" if self.rehearsal_check.isChecked() else ""
            self.park_note.setText(f"Parked{sim} at x {pos['x']:.1f}, y {pos['y']:.1f}, z {pos['z']:.1f} mm. "
                                   "Now swap the array.")
        self._refresh_buttons()

    # --- 2. swap ---
    def _on_swapped(self, done: bool) -> None:
        if done:
            self.read_from_devices()

    # --- 3. serial numbers from the devices ---
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._shown_once:
            self._shown_once = True
            self.read_from_devices()

    def read_from_devices(self) -> None:
        """Read the TXM and console serials in the background; Start
        waits until the read is done (the run needs the USB ports)."""
        if self._read_serials is None or self._busy():
            return
        self.serial_note.setText("Reading the device user configs\u2026")
        self.console_note.setText("")
        self._serial_reader = _SerialReader(self._read_serials, self)
        self._serial_reader.done.connect(self.on_serials_read)
        self._serial_reader.start()
        self._refresh_buttons()

    def on_serials_read(self, serials: Optional[dict], error: str = "") -> None:
        """Fill the serial fields from what the devices report. A serial
        the operator typed is kept."""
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
        self._refresh_buttons()

    def done(self, result: int) -> None:
        for w in (self._serial_reader, self._park_worker):
            if w is not None:
                w.wait()
        super().done(result)

    # --- field behaviour ---
    def suggest_new_session(self) -> None:
        self._session_auto = True
        self.session_edit.setText(new_session_folder(self.serial_edit.text()))

    def _on_serial_changed(self, text: str) -> None:
        if self._session_auto:
            self.session_edit.setText(new_session_folder(text))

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

    def _browse_timing(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Timing (lowv) preset file", self.timing_edit.text() or self.preset_edit.text(),
            "Preset settings (*.json);;All files (*)")
        if path:
            self.timing_edit.setText(str(Path(path)))

    def _browse_method(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Method-validation session folder", str(resolve_session(self.method_edit.text())))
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
            timing_preset=self.timing_edit.text(),
            method_session=self.method_edit.text(),
            session=self.session_edit.text(),
            rehearsal=self.rehearsal_check.isChecked(),
            array_swapped=self.swap_check.isChecked(),
        )

    def remember(self) -> None:
        """Keep the presets and method folder for the next run."""
        form = self.form()
        for key, value in ((KEY_PRESET, form.preset), (KEY_TIMING, form.timing_preset),
                           (KEY_METHOD, form.method_session)):
            self._settings.setValue(key, value.strip())
        self._settings.sync()

    def show_problems(self, problems: list[str]) -> None:
        self.problems_label.setText("\n".join(problems))
        self.problems_label.setVisible(bool(problems))

    def _on_start(self) -> None:
        form = self.form()
        problems = validate(form)
        self.show_problems(problems)
        if problems or self._busy():
            return
        self.remember()
        kind = run_once(form, parent=self)
        if kind == "completed":
            # The next array needs the swap steps again.
            self.swap_check.setChecked(False)
            self.park_note.setText("")
            self.suggest_new_session()


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------
def run_once(form: RunForm, parent: Optional[QWidget] = None,
             command: Optional[list[str]] = None) -> str:
    """Run once with the progress dialog; show the outcome. Returns the
    outcome kind: completed, stopped, setup, failed."""
    argv = build_argv(form)
    worker = RunWorker(argv, command=command)
    dlg = Ver14RunningDialog(on_stop=worker.request_stop,
                             rehearsal=form.rehearsal, parent=parent)
    worker.log.connect(dlg.on_log, Qt.ConnectionType.QueuedConnection)
    outcome: dict = {"kind": "failed", "message": "", "details": ""}

    def _done(kind: str, message: str, details: str) -> None:
        outcome.update(kind=kind, message=message, details=details)
        dlg.done(QDialog.DialogCode.Accepted)

    worker.finished_run.connect(_done, Qt.ConnectionType.QueuedConnection)
    first = f"ver14_acoustic.py {' '.join(argv)}"
    dlg.on_log(first, first)
    worker.start()
    dlg.exec()
    worker.wait()

    kind = outcome["kind"]
    session = worker.session
    if kind == "completed":
        ResultDialog(session, "" if form.rehearsal else form.array_serial,
                     drive_not_adjusted=dlg.drive_not_adjusted, parent=parent).exec()
    elif kind == "stopped":
        QMessageBox.information(
            parent, "Run stopped",
            "The run was stopped. The transmitter is off and SONIQ's scope "
            "settings are restored.\n\n"
            "To resume, click Start again with the same session folder. "
            "Finished stages and maps are kept; a map plane that was being "
            "scanned is taken again.")
    elif kind == "setup":
        title, text = explain_stop(outcome["message"])
        QMessageBox.warning(parent, title, text)
    else:
        box = QMessageBox(QMessageBox.Icon.Critical, "Run failed",
                          "The run stopped with an unexpected error. The transmitter "
                          "was switched off by the step. Click Show Details for the "
                          f"error, and keep the session folder for the record.\n\n{outcome['message']}",
                          parent=parent)
        box.setDetailedText(outcome["details"])
        box.exec()
    return kind


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VER-14 acoustic output run (form and progress).")
    p.add_argument("--theme", choices=THEME_NAMES, default="Light")
    p.add_argument("--park", action="store_true", help=argparse.SUPPRESS)  # the Park button's program
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.park:
        print(json.dumps(park_hydrophone(fake=args.fake)), flush=True)
        return 0
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if APP_ICON.is_file():
        app.setWindowIcon(QIcon(str(APP_ICON)))
    apply_theme(app, args.theme)
    Ver14Form().exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
