"""Resident collector in the system tray (ARCHITECTURE.md §10).

The window is not the runtime. This app has no main window at all: it ticks
`runtime.collect` on a timer so the archive keeps growing, the forward paper
fills keep booking and the ORB alerts keep firing after the desk is closed —
which is the gap §10 names, and the reason a 1h archive went 54 days stale
while a healthy feed sat behind a GUI that had to stay open.

`--headless` runs the same loop with no tray icon, for a console session or a
Task Scheduler task. Both read and write `logs/tray_state.json`, so pausing in
one place survives a restart in the other.

Alert-only: nothing here imports `autotrade` or `broker`. The fills `paper.py`
books are written to a table, never to a venue.

    python tray.py                # live in the tray
    python tray.py --headless     # same loop, no tray, Ctrl-C to stop
    python tray.py --every 10     # minutes between passes
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from PySide6.QtCore import QObject, QRect, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

import config
import desk_evidence
import runtime

TICK_MINUTES = 5
MIN_TICK_MINUTES = 1
FIRST_PASS_DELAY_MS = 1500
STATE_FILE = os.path.join(config.LOG_DIR, "tray_state.json")

# The loop runs faster than the timeframe on purpose: yfinance prints late and
# the ORB break wants catching inside the session. Whether there is anything to
# do is decided inside paper/runtime, not by the timer.


class _PassWorker(QObject):
    """One collection pass off the GUI thread — it does network and SQLite."""

    finished = Signal(dict)

    def __init__(self, alerts=True):
        super().__init__()
        # `--no-alerts` has to travel with the pass. Reading only the tray's
        # own flag, the menu and the state file said "alert check skipped"
        # while every pass still sent Telegram.
        self._alerts = alerts

    def run(self):
        try:
            report = runtime.collect(alerts=self._alerts)
        except Exception as exc:  # noqa: BLE001 - the loop must outlive a pass
            report = {"ts": int(datetime.now(timezone.utc).timestamp()),
                      "errors": [f"collect: {type(exc).__name__}: {exc}"]}
        self.finished.emit(report)


class _ReportWorker(QObject):
    """`python -m harness.report` in a subprocess, same as the desk button."""

    finished = Signal(bool, str)

    def run(self):
        started = time.time()
        ok = False
        detail = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "harness.report", "--json",
                 desk_evidence.REPORT_JSON],
                capture_output=True, text=True, timeout=1800)
            ok = proc.returncode == 0
            detail = ((proc.stdout if ok else proc.stderr or proc.stdout)
                      [-400:]).strip()
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
        print(f"[tray] report build {'ok' if ok else 'failed'} in "
              f"{time.time() - started:.0f}s", flush=True)
        self.finished.emit(ok, detail)


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(state):
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
    except OSError:
        pass


def make_icon():
    """Painted 32px badge — gold on dark, so no asset file ships with this."""
    pix = QPixmap(32, 32)
    pix.fill(QColor("#1c1a17"))
    painter = QPainter(pix)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#a8862c"))
        painter.setPen(QColor("#f6f2ea"))
        painter.drawRoundedRect(QRect(5, 5, 22, 22), 6, 6)
    finally:
        painter.end()
    return QIcon(pix)


def _stop_threads(owner, thread_attr, worker_attr):
    thread = getattr(owner, thread_attr, None)
    if thread is not None:
        thread.quit()
        thread.wait(5000)
    setattr(owner, thread_attr, None)
    setattr(owner, worker_attr, None)


class TrayCollector(QObject):
    """Owns the timer, one pass at a time, and the tray menu."""

    def __init__(self, app, every_min=TICK_MINUTES, alerts=True):
        super().__init__(app)
        self.app = app
        self._every_min = max(MIN_TICK_MINUTES, int(every_min))
        self._alerts = alerts

        state = load_state()
        self._paused = bool(state.get("paused", False))
        self._last = state.get("last_report")
        self._last_bar_ts = state.get("last_bar_ts")

        self._thread = None
        self._worker = None
        self._report_thread = None
        self._report_worker = None

        self.icon = make_icon()
        self.tray = QSystemTrayIcon(self.icon, app)
        self.menu = QMenu()
        self.status_action = self.menu.addAction("starting...")
        self.status_action.setEnabled(False)
        self.menu.addSeparator()
        self.run_action = self.menu.addAction("Collect now")
        self.run_action.triggered.connect(self.run_now)
        self.pause_action = self.menu.addAction("Pause collection")
        self.pause_action.triggered.connect(self.toggle_pause)
        self.menu.addSeparator()
        self.menu.addAction("Open desk", self.open_desk)
        self.menu.addAction("Build report", self.build_report)
        self.menu.addAction("Open logs folder", self.open_logs)
        self.menu.addSeparator()
        self.menu.addAction("Quit collector", self.quit)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._on_activated)
        self._reflect_state()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        # Owned, not `QTimer.singleShot`: a detached single shot cannot be
        # stopped, so a Quit that happened inside the first 1.5 seconds would
        # still start a network pass on a half-torn-down collector.
        self.first_pass = QTimer(self)
        self.first_pass.setSingleShot(True)
        self.first_pass.timeout.connect(self._tick)
        if not self._paused:
            self.timer.start(self._every_min * 60_000)
            self.first_pass.start(FIRST_PASS_DELAY_MS)

    # -- menu state --------------------------------------------------------

    def _on_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.run_now()

    def _status_text(self):
        stale = ((self._last or {}).get("staleness") or {}).get("state", "—")
        if self._paused:
            return f"PAUSED — last pass: archive {stale}"
        if not self._last:
            return f"waiting for first pass (every {self._every_min} min)"
        last = self._last
        errors = last.get("errors") or []
        when = last.get("ts")
        stamp = (datetime.fromtimestamp(when, timezone.utc).strftime("%H:%M")
                 if when else "?")
        text = (f"archive {stale} | booked {last.get('opened', 0)} | pending "
                f"{last.get('pending')} | pass {stamp} UTC")
        if errors:
            text += f" | {len(errors)} error(s)"
        return text

    def _reflect_state(self):
        self.tray.setToolTip("ForexOrb collector — alert-only")
        self.status_action.setText(self._status_text())
        self.pause_action.setText("Resume collection" if self._paused
                                  else "Pause collection")
        self.run_action.setEnabled(not self._paused and self._thread is None)

    # -- the loop ----------------------------------------------------------

    def run_now(self):
        if self._paused:
            self._notify("Collector paused",
                         "Use Resume collection to start again.")
            return
        self._tick()

    def _tick(self):
        if self._thread is not None:
            return  # one pass at a time; a slow feed is not a queue
        self._thread = QThread(self)
        self._worker = _PassWorker(alerts=self._alerts)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_pass)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()
        self._reflect_state()

    def _on_pass(self, report):
        _stop_threads(self, "_thread", "_worker")
        self._last = report
        errors = report.get("errors") or []
        new_bar = report.get("newest_bar_ts") != self._last_bar_ts
        if report.get("opened") or report.get("resolved") or errors:
            print(f"[tray] {runtime.format_line(report)}", flush=True)
        if errors:
            self._notify("Collector error", "; ".join(errors)[:300])
        elif new_bar:
            self._notify(
                "Bars collected",
                f"{report.get('opened')} booked, "
                f"{report.get('resolved')} resolved, "
                f"{report.get('pending')} pending")
        self._last_bar_ts = report.get("newest_bar_ts")
        self._persist()
        self._reflect_state()

    def _persist(self):
        save_state({"paused": self._paused, "every_min": self._every_min,
                    "last_bar_ts": self._last_bar_ts, "alerts": self._alerts,
                    "last_report": self._last})

    def toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self.timer.stop()
            self.first_pass.stop()
        else:
            self.timer.start(self._every_min * 60_000)
            # Resuming means "start again now", not "start again in five
            # minutes", so the catch-up delay is the same one startup uses.
            self.first_pass.start(FIRST_PASS_DELAY_MS)
        self._persist()
        self._reflect_state()

    # -- extras ------------------------------------------------------------

    def open_desk(self):
        subprocess.Popen([sys.executable,
                          os.path.join(os.path.dirname(
                              os.path.abspath(__file__)), "gui.py")])

    def open_logs(self):
        path = os.path.abspath(config.LOG_DIR)
        os.makedirs(path, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", path])

    def build_report(self):
        if self._report_thread is not None:
            self._notify("Report already building",
                         "python -m harness.report is running.")
            return
        self._report_thread = QThread(self)
        self._report_worker = _ReportWorker()
        self._report_worker.moveToThread(self._report_thread)
        self._report_thread.started.connect(self._report_worker.run)
        self._report_worker.finished.connect(self._on_report)
        self._report_thread.finished.connect(self._report_worker.deleteLater)
        self._report_thread.finished.connect(self._report_thread.deleteLater)
        self._report_thread.start()
        self._notify("Building report",
                     "Runs python -m harness.report; the desk's evidence "
                     "panel picks it up from logs/report.json.")

    def _on_report(self, ok, detail):
        _stop_threads(self, "_report_thread", "_report_worker")
        self._notify("Report built" if ok else "Report failed",
                     (detail or "")[-300:])

    def _notify(self, title, body):
        if self.tray.isVisible():
            self.tray.showMessage(title, body, self.icon, 6000)

    def quit(self):
        self.timer.stop()
        self.first_pass.stop()
        _stop_threads(self, "_thread", "_worker")
        _stop_threads(self, "_report_thread", "_report_worker")
        self._persist()
        self.tray.hide()
        self.app.quit()


def headless_loop(every_min, alerts=True):
    """The same passes with no tray, for a console or a scheduled task."""
    every_min = max(MIN_TICK_MINUTES, int(every_min))
    print(f"collector running headless, one pass every {every_min} min "
          "(Ctrl-C to stop)", flush=True)
    while True:
        report = runtime.collect(alerts=alerts)
        print(runtime.format_line(report), flush=True)
        save_state({"paused": False, "every_min": every_min,
                    "last_bar_ts": report.get("newest_bar_ts"),
                    "alerts": alerts, "last_report": report})
        time.sleep(every_min * 60)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ForexOrb resident collector (ARCHITECTURE.md §10). Keeps "
                    "the archive, the forward paper log and the ORB alerts "
                    "running with the desk closed.")
    ap.add_argument("--every", type=int, default=TICK_MINUTES,
                    help=f"minutes between passes (default {TICK_MINUTES})")
    ap.add_argument("--no-alerts", action="store_true",
                    help="archive and book only; send nothing to Telegram")
    ap.add_argument("--headless", action="store_true",
                    help="no tray icon; loop in this terminal")
    args = ap.parse_args(argv)

    if args.headless:
        headless_loop(args.every, alerts=not args.no_alerts)
        return 0

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print("No system tray is available in this session. Run the same loop "
              "in the console with: python tray.py --headless", flush=True)
        return 1
    collector = TrayCollector(app, every_min=args.every,
                              alerts=not args.no_alerts)
    collector.tray.show()
    collector._notify("ForexOrb collector started",
                      "Collecting in the background. Alert-only: nothing is "
                      "sent to a broker.")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
