"""Shared Qt pieces for the verification-tank GUIs.

Used by ``scripts/run_report_gui.py`` (TXM characterization) and any
other operator GUI that runs a long measurement on a worker thread:

* the Light / Dark theme (:class:`Palette`, :func:`apply_theme`);
* :class:`RunningDialog`, a modal progress dialog whose bar follows a
  list of :class:`_Phase` (each starts when its marker appears in an
  INFO log record), with a mini terminal and an Abort button;
* :class:`_LogBridge` / :class:`_QtLogHandler`, which carry ``logging``
  records from the worker thread to the GUI thread.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Theme system
# ----------------------------------------------------------------------
# Two hand-tuned palettes (Light / Dark) are applied application-wide
# via ``QApplication.setStyleSheet``. Widgets that need state-specific
# colors (e.g. the gate glyph) advertise a dynamic ``state`` property
# that the QSS keys on, so a theme swap re-colors everything without
# any per-widget bookkeeping.

@dataclass(frozen=True)
class Palette:
    """Named color slots consumed by :func:`_build_qss` and by widgets
    that build rich-text (``ResultDialog``) at construction time.

    Keeping colors here (as opposed to buried inline) means adding a
    third theme is just another :class:`Palette` instance."""
    name: str
    window_bg: str        # dialog / app background
    panel_bg: str         # inputs, group boxes, terminal
    panel_alt_bg: str     # subtle stripe (progress trough, hover)
    text: str             # primary foreground
    subtle_text: str      # form-label style hint text
    muted: str            # PENDING glyph, SKIP glyph
    border: str           # 1px separators / input outline
    accent: str           # CHECKING glyph, focus ring, progress fill
    accent_hover: str     # button hover
    success: str          # PASS glyph, verdict PASS
    danger: str           # FAIL glyph, verdict FAIL
    warning: str          # (reserved) yellow highlights
    success_bg: str       # valid input fill
    danger_bg: str        # invalid input fill


_LIGHT = Palette(
    name="Light",
    window_bg="#f4f6f9",
    panel_bg="#ffffff",
    panel_alt_bg="#eef1f5",
    text="#1c2126",
    subtle_text="#4d5865",
    muted="#8a939e",
    border="#d5dbe3",
    accent="#1f6feb",
    accent_hover="#155bcb",
    success="#1a7a1a",
    danger="#b32020",
    warning="#c68a00",
    success_bg="#e3f4e3",
    danger_bg="#fbe5e5",
)

_DARK = Palette(
    name="Dark",
    window_bg="#1e2229",
    panel_bg="#262b33",
    panel_alt_bg="#2f353e",
    text="#e6edf3",
    subtle_text="#c0c8d1",
    muted="#8b95a1",
    border="#3a4149",
    accent="#58a6ff",
    accent_hover="#7cb9ff",
    success="#4caf50",
    danger="#ff6b6b",
    warning="#e0b341",
    success_bg="#1f3a22",
    danger_bg="#3d2326",
)

_PALETTES: dict[str, Palette] = {p.name: p for p in (_LIGHT, _DARK)}

# Module-level "currently applied" palette so widgets that build
# rich-text at construction time (verdict label, write-line) can
# read the right colors without needing a back-reference to the
# QApplication.
_current_palette: Palette = _LIGHT


def current_palette() -> Palette:
    """Return the palette in force. Widgets that need to embed a
    color into rich text (e.g. HTML ``<span style='color:...'>``)
    read from here at build time."""
    return _current_palette


def _build_qss(p: Palette) -> str:
    """Assemble the QSS stylesheet for palette ``p``.

    Kept as a plain string with ``{p.field}`` interpolation for
    readability. Selectors intentionally target base widget types
    (rather than every subclass) so downstream custom widgets
    inherit the look automatically."""
    return f"""
    QWidget {{
        background-color: {p.window_bg};
        color: {p.text};
        font-size: 10pt;
    }}
    QDialog {{
        background-color: {p.window_bg};
    }}
    QLabel {{
        background: transparent;
        color: {p.text};
    }}
    QLabel[role="subtle"] {{
        color: {p.subtle_text};
    }}
    QLabel[role="section"] {{
        color: {p.subtle_text};
        font-weight: bold;
        padding-top: 2px;
    }}
    QLabel[role="alert"] {{
        color: {p.danger};
        font-weight: bold;
    }}

    /* --- Group boxes --- */
    QGroupBox {{
        background-color: {p.panel_bg};
        border: 1px solid {p.border};
        border-radius: 6px;
        margin-top: 14px;
        padding: 12px 10px 10px 10px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 6px;
        color: {p.subtle_text};
        font-weight: bold;
    }}

    /* --- Inputs --- */
    QLineEdit, QComboBox, QPlainTextEdit {{
        background-color: {p.panel_bg};
        color: {p.text};
        border: 1px solid {p.border};
        border-radius: 4px;
        padding: 4px 6px;
        selection-background-color: {p.accent};
        selection-color: {p.panel_bg};
    }}
    QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{
        border: 1px solid {p.accent};
    }}
    QLineEdit[valid="yes"] {{
        border: 1px solid {p.success};
        background-color: {p.success_bg};
    }}
    QLineEdit[valid="no"] {{
        border: 1px solid {p.danger};
        background-color: {p.danger_bg};
    }}
    QLabel#fieldDetail {{
        color: {p.subtle_text};
    }}
    QLabel#fieldDetail[valid="no"] {{
        color: {p.danger};
    }}
    QLineEdit:disabled, QComboBox:disabled {{
        color: {p.muted};
        background-color: {p.panel_alt_bg};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.panel_bg};
        color: {p.text};
        border: 1px solid {p.border};
        selection-background-color: {p.accent};
        selection-color: {p.panel_bg};
        outline: 0;
    }}

    QMenu {{
        background-color: {p.panel_bg};
        color: {p.text};
        border: 1px solid {p.border};
        padding: 4px 0;
    }}
    QMenu::item {{
        padding: 4px 16px 4px 24px;
    }}
    QMenu::item:selected {{
        background-color: {p.accent};
        color: {p.panel_bg};
    }}
    QMenu::item:disabled {{
        color: {p.muted};
    }}

    /* --- Checkbox --- */
    QCheckBox {{
        spacing: 8px;
        color: {p.text};
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border: 1px solid {p.border};
        border-radius: 3px;
        background-color: {p.panel_bg};
    }}
    QCheckBox::indicator:hover {{
        border: 1px solid {p.accent};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p.accent};
        border: 1px solid {p.accent};
        image: none;
    }}

    /* --- Buttons --- */
    QPushButton {{
        background-color: {p.panel_bg};
        color: {p.text};
        border: 1px solid {p.border};
        border-radius: 4px;
        padding: 6px 16px;
        min-width: 72px;
    }}
    QPushButton:hover {{
        border: 1px solid {p.accent};
    }}
    QPushButton:pressed {{
        background-color: {p.panel_alt_bg};
    }}
    QPushButton:default {{
        background-color: {p.accent};
        color: {p.panel_bg};
        border: 1px solid {p.accent};
        font-weight: bold;
    }}
    QPushButton:default:hover {{
        background-color: {p.accent_hover};
        border: 1px solid {p.accent_hover};
    }}
    QPushButton:disabled {{
        color: {p.muted};
        background-color: {p.panel_alt_bg};
        border: 1px solid {p.border};
    }}

    /* --- Progress bar --- */
    QProgressBar {{
        background-color: {p.panel_alt_bg};
        color: {p.text};
        border: 1px solid {p.border};
        border-radius: 4px;
        text-align: center;
        min-height: 20px;
    }}
    QProgressBar::chunk {{
        background-color: {p.accent};
        border-radius: 3px;
    }}

    /* --- Terminal (mini log) --- */
    QPlainTextEdit#miniTerminal {{
        background-color: {p.panel_alt_bg};
        color: {p.text};
        border: 1px solid {p.border};
        border-radius: 4px;
    }}

    /* --- Frame separator --- */
    QFrame#hLine {{
        color: {p.border};
        background-color: {p.border};
        max-height: 1px;
    }}

    /* --- Gate glyph (state-driven color) --- */
    QLabel#gateGlyph {{
        color: {p.muted};
        font-weight: bold;
    }}
    QLabel#gateGlyph[state="pending"] {{
        color: {p.muted};
    }}
    QLabel#gateGlyph[state="checking"] {{
        color: {p.accent};
    }}
    QLabel#gateGlyph[state="pass"] {{
        color: {p.success};
    }}
    QLabel#gateGlyph[state="fail"] {{
        color: {p.danger};
    }}
    QLabel#gateGlyph[state="warn"] {{
        color: {p.warning};
    }}
    QLabel#gateGlyph[state="skip"] {{
        color: {p.muted};
    }}
    QLabel#hwLed {{
        color: {p.muted};
    }}
    QLabel#hwLed[state="checking"] {{
        color: {p.accent};
    }}
    QLabel#hwLed[state="ok"] {{
        color: {p.success};
    }}
    QLabel#hwLed[state="missing"] {{
        color: {p.danger};
    }}
    QLabel#gateLabel[state="pass"] {{
        color: {p.text};
    }}
    QLabel#gateLabel[state="fail"] {{
        color: {p.danger};
    }}
    QLabel#gateLabel[state="warn"] {{
        color: {p.text};
    }}
    QLabel#gateLabel[state="skip"] {{
        color: {p.muted};
    }}

    /* --- Verdict header (ResultDialog) --- */
    QLabel#verdictBanner {{
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 14pt;
        font-weight: bold;
    }}
    QLabel#verdictBanner[verdict="pass"] {{
        background-color: {p.panel_alt_bg};
        color: {p.success};
        border: 1px solid {p.success};
    }}
    QLabel#verdictBanner[verdict="fail"] {{
        background-color: {p.panel_alt_bg};
        color: {p.danger};
        border: 1px solid {p.danger};
    }}
    QLabel#gradeSquare {{
        border-radius: 3px;
    }}
    QLabel#gradeSquare[status="PASS"] {{
        background-color: {p.success};
    }}
    QLabel#gradeSquare[status="FAIL"] {{
        background-color: {p.danger};
    }}
    QLabel#gradeSquare[status="WARN"] {{
        background-color: {p.warning};
    }}
    """


def _refresh_polish(widget: QWidget) -> None:
    """Force Qt to re-evaluate QSS on ``widget`` after a dynamic
    property change. Called from state-transition code."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def apply_theme(app: QApplication, name: str) -> None:
    """Apply the palette named ``name`` to ``app`` (and to every
    top-level widget already realised).

    Unknown names fall back to Light with a warning so a stale
    CLI value can't hard-crash the launcher."""
    global _current_palette
    if name not in _PALETTES:
        logger.warning("Unknown theme %r; falling back to Light.", name)
        name = "Light"
    _current_palette = _PALETTES[name]
    app.setStyleSheet(_build_qss(_current_palette))
    # Any widgets that use dynamic-property selectors need a repolish
    # to pick up the new stylesheet immediately.
    for w in app.allWidgets():
        _refresh_polish(w)


# List of valid theme names for argparse ``choices=``.
THEME_NAMES: tuple[str, ...] = tuple(_PALETTES.keys())

# ----------------------------------------------------------------------
# Progress phase model
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _Phase:
    marker: Optional[str]  # None: starts with the dialog
    label: str
    seconds: float


# ----------------------------------------------------------------------
# Log bridge
# ----------------------------------------------------------------------
class _LogBridge(QObject):
    """Marshals ``logging.Handler`` records onto the Qt event loop.

    :class:`_QtLogHandler` emits on whatever thread produced the log
    record (usually the worker QThread); the ``message`` signal is
    delivered via a queued connection so the connected slots always
    run on the GUI thread.
    """

    # (formatted_line, raw_message)
    message = Signal(str, str)


class _QtLogHandler(logging.Handler):
    """Standard ``logging`` handler that pushes records through a
    :class:`_LogBridge` signal.

    Kept intentionally minimal: it does the formatting (so the mini
    terminal doesn't need to know about ``LogRecord`` internals) and
    forwards the *raw* message alongside so the progress-phase table
    can key off the unadorned text.
    """

    def __init__(self, bridge: _LogBridge, level: int = logging.INFO):
        super().__init__(level)
        self._bridge = bridge
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s",
            datefmt="%H:%M:%S",
        ))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._bridge.message.emit(
                self.format(record), record.getMessage()
            )
        except Exception:  # noqa: BLE001 - never let logging crash the app
            self.handleError(record)

def _attach_qt_log_handler(bridge: _LogBridge) -> _QtLogHandler:
    """Attach a :class:`_QtLogHandler` to the root logger and return it
    so the caller can detach it after the run finishes."""
    root = logging.getLogger()
    handler = _QtLogHandler(bridge)
    root.addHandler(handler)
    # Root level: keep whatever the CLI configured. Ensure at least
    # INFO so the mini terminal shows the pipeline chatter.
    if root.level > logging.INFO or root.level == 0:
        root.setLevel(logging.INFO)
    return handler



# ----------------------------------------------------------------------
# Running dialog
# ----------------------------------------------------------------------
# Strip ANSI colour codes (openlifu-sdk sometimes emits them via
# console formatters) before appending to the mini terminal.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def _fmt_duration(seconds: float) -> str:
    """Format seconds as ``m:ss`` (or ``h:mm:ss`` past an hour)."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class RunningDialog(QDialog):
    """Modal progress dialog shown while a run goes on a worker thread.

    The dialog can't be dismissed by the operator (Esc / close are
    ignored); the Abort button calls ``on_abort`` (and emits
    :attr:`abort_requested`) so the caller can ask the worker to stop.
    The caller closes the dialog via ``done()`` once the worker
    signals that it finished, stopped or failed.

    ``phases`` drive the progress bar: each starts when its ``marker``
    appears in a raw log message passed to :meth:`on_log` (the first,
    with ``marker=None``, starts with the dialog). ``extra_widgets``
    are laid out between the progress bar and the log.
    """

    #: Emitted once when the operator presses Abort.
    abort_requested = Signal()

    def __init__(self, *, phases: Sequence[_Phase],
                 header: str = "Run in progress",
                 title: str = "OpenLIFU Verification -- Running",
                 dry_run: bool = False,
                 on_abort: Optional[Callable[[], None]] = None,
                 abort_tooltip: str = (
                     "Stop the run and return to the start screen."),
                 abort_text: str = "Abort",
                 abort_busy_text: str = "Aborting\u2026",
                 extra_widgets: Sequence[QWidget] = (),
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        if dry_run:
            title += "  [DRY RUN]"
        self.setWindowTitle(title)
        self.setModal(True)
        # No close button; the dialog closes itself when the worker
        # signals completion.
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)

        # --- Header ---
        self.header_label = QLabel(header)
        hfont = QFont()
        hfont.setPointSize(hfont.pointSize() + 4)
        hfont.setBold(True)
        self.header_label.setFont(hfont)

        self.section_label = QLabel("Current phase: preparing\u2026")
        self.section_label.setProperty("role", "subtle")

        # Chunky progress bar so it reads at a glance from across
        # the room.
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setMinimumHeight(24)

        # Progress and remaining time follow the phase model: the bar
        # moves through the current phase's expected share (capped at
        # its end until the next marker arrives).
        self._phases = list(phases)
        self._phase_starts = [0.0]
        for p in self._phases[:-1]:
            self._phase_starts.append(self._phase_starts[-1] + p.seconds)
        self._total_s = self._phase_starts[-1] + self._phases[-1].seconds
        self._phase_idx = 0
        self._t_start = time.monotonic()
        self._phase_t0 = self._t_start
        # Share of the current phase done, when the run reports it
        # (see :meth:`set_phase_fraction`); None: follow the clock.
        self._phase_fraction: Optional[float] = None
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._refresh_time_text)
        self._clock.start(1000)
        self._refresh_time_text()

        # --- Log group ---
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(6, 8, 6, 6)
        self.terminal = QPlainTextEdit()
        self.terminal.setObjectName("miniTerminal")
        self.terminal.setReadOnly(True)
        self.terminal.setMaximumBlockCount(4000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        if not mono.exactMatch():
            mono = QFont("Menlo")
            mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(8)
        self.terminal.setFont(mono)
        self.terminal.setFixedHeight(150)
        log_layout.addWidget(self.terminal)

        # --- Abort ---
        self._aborting = False
        self._abort_busy_text = abort_busy_text
        self.abort_button = QPushButton(abort_text)
        self.abort_button.setToolTip(abort_tooltip)
        self.abort_button.clicked.connect(self._on_abort_clicked)
        if on_abort is not None:
            self.abort_requested.connect(on_abort)
        abort_row = QHBoxLayout()
        abort_row.addStretch(1)
        abort_row.addWidget(self.abort_button)

        # --- Assemble ---
        sep = QFrame()
        sep.setObjectName("hLine")
        sep.setFrameShape(QFrame.Shape.HLine)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(self.header_label)
        layout.addWidget(self.section_label)
        layout.addWidget(sep)
        layout.addWidget(self.progress)
        for w in extra_widgets:
            layout.addWidget(w)
        layout.addWidget(log_group)
        layout.addLayout(abort_row)

    def reject(self) -> None:  # noqa: D401 - Qt override
        """Ignore Esc; the run can only be stopped via Abort."""

    def _on_abort_clicked(self) -> None:
        self._aborting = True
        self.abort_button.setEnabled(False)
        self.abort_button.setText(self._abort_busy_text)
        self.section_label.setText(
            "Abort requested \u2013 stopping\u2026"
        )
        self.abort_requested.emit()

    # ------------------------------------------------------------------
    # Slot
    # ------------------------------------------------------------------
    def on_log(self, formatted: str, raw: str) -> None:
        """Append ``formatted`` to the mini terminal and, if ``raw``
        matches a known phase marker, advance the progress bar.

        Called on the GUI thread via a queued signal connection.
        """
        clean = _ANSI_RE.sub("", formatted)
        self.terminal.appendPlainText(clean)
        # Autoscroll to bottom.
        cursor = self.terminal.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.terminal.setTextCursor(cursor)

        self._on_raw_log(raw)

        # Only later phases can match, so the bar never rewinds;
        # skipped phases are jumped over.
        for idx in range(self._phase_idx + 1, len(self._phases)):
            phase = self._phases[idx]
            if phase.marker in raw:
                self._phase_idx = idx
                self._phase_t0 = time.monotonic()
                self._phase_fraction = None
                self._refresh_time_text()
                if not self._aborting:
                    self.section_label.setText(
                        f"Current phase: {phase.label}")
                break

    def _on_raw_log(self, raw: str) -> None:
        """Hook for subclasses: called with each raw log message
        before the phase table is checked."""

    def set_phase_seconds(self, index: int, seconds: float) -> None:
        """Replace phase ``index``'s expected length (e.g. with the
        run's own estimate once it is logged)."""
        old = self._phases[index]
        self._phases[index] = _Phase(old.marker, old.label, max(float(seconds), 0.0))
        self._phase_starts = [0.0]
        for p in self._phases[:-1]:
            self._phase_starts.append(self._phase_starts[-1] + p.seconds)
        self._total_s = max(self._phase_starts[-1] + self._phases[-1].seconds, 1e-9)
        self._refresh_time_text()

    def set_phase_fraction(self, fraction: float) -> None:
        """Report how much of the current phase is done (0..1), for
        long phases that log their own progress. The bar then follows
        it instead of the clock, never moving back, and the remaining
        time comes from the rate so far."""
        f = min(max(float(fraction), 0.0), 1.0)
        if self._phase_fraction is None or f > self._phase_fraction:
            self._phase_fraction = f
            self._refresh_time_text()

    def _refresh_time_text(self) -> None:
        now = time.monotonic()
        phase = self._phases[self._phase_idx]
        in_phase = now - self._phase_t0
        f = self._phase_fraction
        if f is None:
            phase_done_s = min(in_phase, phase.seconds)
            phase_left_s = max(phase.seconds - in_phase, 0.0)
        else:
            phase_done_s = f * phase.seconds
            phase_left_s = (in_phase * (1.0 - f) / f if f >= 0.02
                            else (1.0 - f) * phase.seconds)
        done_s = self._phase_starts[self._phase_idx] + phase_done_s
        self.progress.setValue(int(100 * done_s / self._total_s))
        text = f"%p%   \u00b7   elapsed {_fmt_duration(now - self._t_start)}"
        if self._phase_idx < len(self._phases) - 1:
            remaining = phase_left_s + (
                self._total_s - self._phase_starts[self._phase_idx]
                - phase.seconds)
            text += f"   \u00b7   ~{_fmt_duration(remaining)} remaining"
        self.progress.setFormat(text)
