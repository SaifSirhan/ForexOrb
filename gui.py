"""Read-only desk: alert log, chart, evidence panel, prose-explainer chat.

Left column: alert log table on top, candlestick chart below. Under the
controls sits the evidence panel — the Stage 6 report verdict, archive
staleness, and the per-round-trip cost — so what the measured record says
is on screen next to what the alerts claim. Right column: DeepSeek chat
(ARCHITECTURE.md demotes it to an optional prose-explainer; its bias watch
posts commentary only and wires into nothing).

Viewer only, per §10: nothing here runs the system. Auto-trade controls
are gone — §11 retired the guard chain, and the accepted 2026-12-01
verdict is alert-only.

Runs on PySide6; the chart is a lightweight-charts QtChart embedded via
QtWebEngine. yfinance downloads, the report build, and DeepSeek calls all
run off the GUI thread, so the window never freezes.

  python gui.py
"""

import csv
import os
import subprocess
import sys

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

import chart
import config
import desk_evidence
import events
import monitor
import trade_panel
from chat_panel import ChatPanel
from marketdata import archive

REFRESH_MS = 60_000
NEWS_REFRESH_MS = 300_000

COLUMNS = config.ALERT_HEADER

# Trader palette: green = up/buy, red = down/sell.
BUY_GREEN = "#0a8f4d"
SELL_RED = "#c0223b"

# Marble palette: NYSE-style cream stone with grey veining and brass trim.
MARBLE_BASE = "#efe9df"
MARBLE_PANEL = "#f6f2ea"
MARBLE_VEIN = "#cfc6b8"
MARBLE_DARK = "#b9ae9c"
BRASS = "#a8862c"
BRASS_LIGHT = "#d4af37"

DIRECTION_COLORS = {
    "BREAK_UP": BUY_GREEN,
    "BREAK_DOWN": SELL_RED,
}

# A marble veining texture: soft diagonal streaks over cream stone, drawn as
# a border-image free gradient set so it scales with any widget size.
MARBLE_TEXTURE = (
    "qlineargradient(x1:0, y1:0, x2:1, y2:1, "
    f"stop:0 {MARBLE_BASE}, stop:0.18 {MARBLE_PANEL}, stop:0.34 {MARBLE_VEIN}, "
    f"stop:0.44 {MARBLE_BASE}, stop:0.62 {MARBLE_PANEL}, stop:0.78 {MARBLE_VEIN}, "
    f"stop:0.9 {MARBLE_BASE}, stop:1 {MARBLE_PANEL})"
)

STYLESHEET = f"""
QMainWindow, QWidget {{
    background: {MARBLE_BASE};
    color: #2a2620;
    font-family: 'Georgia', 'Segoe UI', serif;
    font-size: 12px;
}}
#tickerBar {{
    background: {MARBLE_TEXTURE};
    border-bottom: 3px solid {BRASS};
}}
#tickerSymbol {{
    color: #1d3a5f;
    font-size: 21px;
    font-weight: bold;
    letter-spacing: 3px;
}}
#tickerSub {{
    color: #6b6353;
    font-size: 11px;
    letter-spacing: 2px;
}}
#statusLabel {{ color: #6b6353; }}
QPushButton {{
    background: {MARBLE_PANEL};
    color: #2a2620;
    border: 1px solid {MARBLE_DARK};
    padding: 6px 14px;
    letter-spacing: 1px;
}}
QPushButton:hover {{ border-color: {BRASS}; color: {BRASS}; }}
QPushButton:disabled {{ color: #a89f8d; border-color: {MARBLE_VEIN}; }}
#sendButton {{ border-color: {BUY_GREEN}; color: {BUY_GREEN}; }}
#analyzeButton {{ border-color: {BRASS}; color: {BRASS}; }}
#analyzeButton:hover {{ border-color: {BRASS_LIGHT}; color: {BRASS_LIGHT}; }}
#scanButton {{ border-color: {BRASS}; color: {BRASS}; }}
#scanButton:hover {{ border-color: {BRASS_LIGHT}; color: {BRASS_LIGHT}; }}
#manualTradeButton {{ border-color: {BRASS}; color: {BRASS}; }}
#manualTradeButton:hover {{ border-color: {BRASS_LIGHT}; color: {BRASS_LIGHT}; }}
#buildReportButton {{ border-color: {BRASS}; color: {BRASS}; }}
#buildReportButton:hover {{ border-color: {BRASS_LIGHT}; color: {BRASS_LIGHT}; }}
#buildReportButton:disabled {{ color: #a89f8d; border-color: {MARBLE_VEIN}; }}
#evidencePanel {{
    background: {MARBLE_PANEL};
    border: 1px solid {MARBLE_DARK};
    border-left: 3px solid {BRASS};
}}
#evidenceText {{ color: #3a342a; font-size: 12px; }}
QComboBox {{
    background: {MARBLE_PANEL};
    border: 1px solid {MARBLE_DARK};
    padding: 4px 10px;
}}
QComboBox QAbstractItemView {{
    background: {MARBLE_PANEL};
    selection-background-color: {BRASS_LIGHT};
}}
QTableWidget {{
    background: #fbf8f2;
    gridline-color: {MARBLE_VEIN};
    border: 1px solid {MARBLE_DARK};
}}
QHeaderView::section {{
    background: {MARBLE_TEXTURE};
    color: #4a4335;
    border: 0;
    border-right: 1px solid {MARBLE_VEIN};
    padding: 6px;
    letter-spacing: 1px;
}}
QScrollArea#historyScroll {{
    background: #fbf8f2;
    border: 1px solid {MARBLE_DARK};
}}
QFrame#userBubble {{
    background: {MARBLE_BASE};
    border: 1px solid {BRASS};
    border-radius: 8px;
}}
QFrame#assistantBubble {{
    background: {MARBLE_BASE};
    border: 1px solid #d8cfc0;
    border-radius: 8px;
}}
QFrame#errorBubble {{
    background: {MARBLE_BASE};
    border: 1px solid {SELL_RED};
    border-radius: 8px;
}}
QFrame#alertBubble {{
    background: {MARBLE_BASE};
    border: 2px solid {BRASS};
    border-radius: 8px;
}}
QLabel#biasAnnotation {{
    color: #8a8177;
    font-size: 11px;
    border: none;
    padding-top: 2px;
}}
QLabel#newsStrip {{
    color: {BRASS};
    padding: 4px;
    font-size: 12px;
}}
QLabel {{
    color: #2b2b2b;
    font-size: 13px;
}}
QLineEdit {{
    background: #fbf8f2;
    border: 1px solid {MARBLE_DARK};
    padding: 6px;
    color: #2a2620;
}}
QLineEdit:focus {{ border-color: {BRASS}; }}
#panelTitle {{
    color: {BRASS};
    font-weight: bold;
    letter-spacing: 3px;
}}
QSplitter::handle {{ background: {MARBLE_VEIN}; }}
"""


def read_alerts(path):
    """Return (rows, error). rows are lists of strings in header order.

    Malformed rows (wrong field count) are skipped. A missing file yields
    an empty list, not an error.
    """
    if not os.path.exists(path):
        return [], None

    rows = []
    try:
        with open(path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # discard header
            for raw in reader:
                if len(raw) != len(COLUMNS):
                    continue
                rows.append(raw)
    except (OSError, csv.Error) as exc:
        return rows, str(exc)

    return rows, None


class _DownloadWorker(QObject):
    """Fetches candles for `timeframe` off the GUI thread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, timeframe):
        super().__init__()
        self._timeframe = timeframe

    def run(self):
        try:
            df = chart.fetch_candles(self._timeframe)
        except Exception as exc:  # noqa: BLE001 - report, never crash the GUI
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished.emit(df)


class _NewsWorker(QObject):
    """Refreshes events.py context off the GUI thread."""

    finished = Signal(str)

    def run(self):
        try:
            events.refresh_if_stale()
            self.finished.emit(events.context_line())
        except Exception:  # noqa: BLE001 - context is optional, never fatal
            self.finished.emit("")


class _ReportWorker(QObject):
    """Runs the Stage 6 report CLI off the GUI thread, writing report.json.

    Subprocess, not in-process: `python -m harness.report` is the one
    entry point (§10) and the build takes about a minute, so the GUI
    thread stays free either way.
    """

    finished = Signal(bool, str)  # ok, detail

    def run(self):
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "harness.report",
                 "--json", desk_evidence.REPORT_JSON],
                capture_output=True, text=True, timeout=1800)
        except Exception as exc:  # noqa: BLE001 - report, never crash
            self.finished.emit(False, f"{type(exc).__name__}: {exc}")
            return
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            detail = tail[-1] if tail else f"exit {proc.returncode}"
            self.finished.emit(False, detail)
            return
        self.finished.emit(True, proc.stdout.strip().splitlines()[-1]
                           if proc.stdout.strip() else "built")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ForexOrb \u2014 Gold Trading Desk")
        self.resize(1400, 900)

        self._chart_thread = None
        self._chart_worker = None
        self._chart_busy = False
        self._timeframe = chart.TIMEFRAME_DEFAULT
        self._last_close = None

        self._news_thread = None
        self._news_worker = None
        self._news_busy = False

        self._report_thread = None
        self._report_worker = None
        self._report_busy = False

        self.monitor = monitor.Monitor(self)
        self.monitor.scan_complete.connect(self._on_scan_complete)
        self.monitor.scan_failed.connect(self._on_scan_failed)
        self.monitor.bias_changed.connect(self._on_bias_changed)

        # Manual trade panel: modeless, separate from the pipeline. Held so
        # reopening reuses the same window instead of stacking dialogs.
        self.trade_panel = None

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_ticker())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        outer.addWidget(body, stretch=1)

        splitter = QSplitter(Qt.Horizontal)
        body_layout.addWidget(splitter)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        self.refresh()
        self.refresh_chart()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(REFRESH_MS)

        self._news_timer = QTimer(self)
        self._news_timer.timeout.connect(self._refresh_news)
        self._news_timer.start(NEWS_REFRESH_MS)
        QTimer.singleShot(1000, self._refresh_news)

    # -- construction ------------------------------------------------------

    def _build_ticker(self):
        bar = QFrame()
        bar.setObjectName("tickerBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)

        symbol = QLabel(config.DEFAULT_INSTRUMENT)
        symbol.setObjectName("tickerSymbol")
        lay.addWidget(symbol)

        sub = QLabel("GOLD FUTURES \u00b7 COMEX \u00b7 UTC")
        sub.setObjectName("tickerSub")
        lay.addWidget(sub)
        lay.addStretch(1)

        self.manual_btn = QPushButton("MANUAL TRADE")
        self.manual_btn.setObjectName("manualTradeButton")
        self.manual_btn.clicked.connect(self._open_trade_panel)
        lay.addWidget(self.manual_btn)
        return bar

    def _build_left(self):
        left = QWidget()
        layout = QVBoxLayout(left)

        controls = QHBoxLayout()
        self.status = QLabel("")
        self.status.setObjectName("statusLabel")
        controls.addWidget(self.status, stretch=1)

        self.tf_box = QComboBox()
        self.tf_box.addItems(list(chart.TIMEFRAME_ORDER))
        self.tf_box.setCurrentText(self._timeframe)
        self.tf_box.currentTextChanged.connect(self._on_timeframe_changed)
        controls.addWidget(QLabel("TIMEFRAME"))
        controls.addWidget(self.tf_box)

        self.refresh_btn = QPushButton("REFRESH")
        self.refresh_btn.clicked.connect(self.refresh)
        controls.addWidget(self.refresh_btn)

        self.chart_btn = QPushButton("REFRESH CHART")
        self.chart_btn.clicked.connect(self.refresh_chart)
        controls.addWidget(self.chart_btn)

        layout.addLayout(controls)

        scan_row = QHBoxLayout()
        scan_row.addWidget(QLabel("BIAS WATCH"))
        self.scan_box = QComboBox()
        for minutes in monitor.CADENCES:
            self.scan_box.addItem(f"{minutes} min", minutes)
        self.scan_box.setCurrentIndex(
            list(monitor.CADENCES).index(self.monitor.cadence_min)
            if self.monitor.cadence_min in monitor.CADENCES else
            list(monitor.CADENCES).index(monitor.DEFAULT_CADENCE_MIN))
        self.scan_box.currentIndexChanged.connect(self._on_cadence_changed)
        scan_row.addWidget(self.scan_box)

        self.scan_btn = QPushButton("PAUSE" if not self.monitor.paused
                                    else "RESUME")
        self.scan_btn.setObjectName("scanButton")
        self.scan_btn.clicked.connect(self._toggle_scan)
        scan_row.addWidget(self.scan_btn)

        self.scan_status = QLabel("")
        self.scan_status.setObjectName("statusLabel")
        scan_row.addWidget(self.scan_status, stretch=1)
        layout.addLayout(scan_row)

        # Evidence panel: the measured record next to the alerts. §12 item 6
        # handed the alerts-vs-execution call to the user; this is where the
        # numbers that call rests on stay visible.
        panel = QFrame()
        panel.setObjectName("evidencePanel")
        panel_lay = QVBoxLayout(panel)
        panel_lay.setContentsMargins(10, 6, 10, 6)

        title_row = QHBoxLayout()
        title = QLabel("EVIDENCE")
        title.setObjectName("panelTitle")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.build_report_btn = QPushButton("BUILD REPORT")
        self.build_report_btn.setObjectName("buildReportButton")
        self.build_report_btn.clicked.connect(self.build_report)
        title_row.addWidget(self.build_report_btn)
        panel_lay.addLayout(title_row)

        self.evidence = QLabel("")
        self.evidence.setObjectName("evidenceText")
        self.evidence.setWordWrap(True)
        panel_lay.addWidget(self.evidence)
        layout.addWidget(panel)

        self.pricing_label = QLabel("")
        self.pricing_label.setObjectName("statusLabel")
        layout.addWidget(self.pricing_label)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        self.chart_label = QLabel("Loading chart\u2026")
        layout.addWidget(self.chart_label)

        self.chart_holder = QWidget()
        self.chart_layout = QVBoxLayout(self.chart_holder)
        self.chart_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.chart_holder, stretch=2)

        self.qt_chart = chart.build_chart(self.chart_holder, self._timeframe)
        self.chart_view = self.qt_chart.get_webview()
        self.chart_view.setMinimumHeight(320)
        self.chart_layout.addWidget(self.chart_view)
        return left

    def _build_right(self):
        self.chat = ChatPanel(self, context_provider=self._chat_context)
        self.chat.set_chart_view(self.chart_view)
        self.monitor.set_chart_view(self.chart_view)
        self.monitor.set_bias_handler(self._on_bias_change_alert)
        return self.chat

    def _chat_context(self):
        return self._timeframe, self._last_close

    # -- manual trade panel ------------------------------------------------

    def _open_trade_panel(self):
        """Open (or re-raise) the modeless manual trade panel.

        The panel opens its own MT5 connection via broker/bars; it does not
        reuse the auto-trader's and does not route through engine or the
        ledger. Manual is manual.
        """
        if self.trade_panel is None:
            self.trade_panel = trade_panel.TradePanel(self)
        self.trade_panel.show()
        self.trade_panel.raise_()
        self.trade_panel.activateWindow()

    # -- news strip --------------------------------------------------------

    def _refresh_news(self):
        if self._news_busy:
            return
        self._news_busy = True
        self._news_thread = QThread(self)
        self._news_worker = _NewsWorker()
        self._news_worker.moveToThread(self._news_thread)
        self._news_thread.started.connect(self._news_worker.run)
        self._news_worker.finished.connect(self._on_news)
        self._news_thread.start()

    def _on_news(self, text):
        self.chat.set_news_text(text)
        if self._news_thread is not None:
            self._news_thread.quit()
            self._news_thread.wait(2000)
        self._news_thread = None
        self._news_worker = None
        self._news_busy = False

    # -- auto-scan ---------------------------------------------------------

    def _on_cadence_changed(self, index):
        minutes = self.scan_box.itemData(index)
        if minutes is None:
            return
        self.monitor.set_cadence(minutes)

    def _toggle_scan(self):
        if self.monitor.paused:
            self.monitor.start()
            self.scan_btn.setText("PAUSE")
            self.scan_status.setText("scanning")
        else:
            self.monitor.pause()
            self.scan_btn.setText("RESUME")
            self.scan_status.setText("paused")

    def _on_scan_complete(self, row):
        bias = row.get("bias") or "no bias"
        suffix = f" (conf {row.get('confidence')})" if row.get("confidence") \
            else ""
        self.scan_status.setText(f"last scan: {bias}{suffix}")

    def _on_scan_failed(self, message):
        self.scan_status.setText(f"scan failed \u2014 {message}")

    def _on_bias_changed(self, old_bias, new_bias, tf):
        # Commentary only. The DeepSeek watch wires into nothing — §11
        # retired the guard chain and there is no execution path to feed.
        self.scan_status.setText(f"bias {old_bias} \u2192 {new_bias}")

    def _on_bias_change_alert(self, old_bias, new_bias, tf):
        """Post a distinct chat bubble when the bias watcher flips."""
        previous = old_bias if old_bias else "\u2014"
        text = (f"BIAS WATCH \u2014 {tf}\n"
                f"{previous} \u2192 {new_bias}")
        self.chat.add_alert(text)

    # -- evidence panel ----------------------------------------------------

    def _update_evidence(self):
        try:
            stale = archive.staleness()
        except Exception as exc:  # noqa: BLE001 - staleness is informational
            stale = None
            stale_err = f"{type(exc).__name__}: {exc}"
        lines = desk_evidence.verdict_lines(desk_evidence.load_report())
        if stale is None and "stale_err" in locals():
            lines.append(f"archive: unknown \u2014 {stale_err}")
        else:
            lines.append(desk_evidence.staleness_line(stale))
        lines.append(desk_evidence.cost_line())
        lines.append(desk_evidence.MODE_LINE)
        self.evidence.setText("\n".join(lines))

    def build_report(self):
        """Build the Stage 6 report off the GUI thread (about a minute)."""
        if self._report_busy:
            return
        self._report_busy = True
        self.build_report_btn.setEnabled(False)
        self.evidence.setText("building report \u2014 "
                              "python -m harness.report \u2026")

        self._report_thread = QThread(self)
        self._report_worker = _ReportWorker()
        self._report_worker.moveToThread(self._report_thread)
        self._report_thread.started.connect(self._report_worker.run)
        self._report_worker.finished.connect(self._on_report_built)
        self._report_thread.start()

    def _on_report_built(self, ok, detail):
        if self._report_thread is not None:
            self._report_thread.quit()
            self._report_thread.wait(2000)
        self._report_thread = None
        self._report_worker = None
        self._report_busy = False
        self.build_report_btn.setEnabled(True)
        if ok:
            self.chat.add_alert("REPORT BUILT \u2014 logs/report.json")
        else:
            self.chat.add_alert(f"REPORT BUILD FAILED \u2014 {detail}")
        self._update_evidence()

    # -- alerts table ------------------------------------------------------

    def refresh(self):
        _, pricing_text = monitor.pricing_window()
        self.pricing_label.setText(pricing_text)
        self._update_evidence()

        index_col = (COLUMNS.index("direction")
                     if "direction" in COLUMNS else -1)
        rows, error = read_alerts(config.ALERT_CSV)

        self.table.setRowCount(0)
        for row in rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, value in enumerate(row):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if c == index_col and value in DIRECTION_COLORS:
                    item.setForeground(QColor(DIRECTION_COLORS[value]))
                self.table.setItem(r, c, item)

        if rows:
            self.status.setText(f"{len(rows)} alert(s) \u00b7 {config.ALERT_CSV}")
        elif error:
            self.status.setText(f"Error reading {config.ALERT_CSV}: {error}")
        else:
            self.status.setText("No alerts yet")

    # -- chart -------------------------------------------------------------

    def _on_timeframe_changed(self, value):
        self._timeframe = value
        self.monitor.set_timeframe(value)
        self.refresh_chart()

    def refresh_chart(self):
        if self._chart_busy:
            return
        self._chart_busy = True
        self.chart_btn.setEnabled(False)
        self.tf_box.setEnabled(False)
        self.chart_label.setText(
            f"Loading {self._timeframe} chart\u2026")

        self._chart_thread = QThread(self)
        self._chart_worker = _DownloadWorker(self._timeframe)
        self._chart_worker.moveToThread(self._chart_thread)
        self._chart_thread.started.connect(self._chart_worker.run)
        self._chart_worker.finished.connect(self._on_chart_data)
        self._chart_worker.failed.connect(self._on_chart_error)
        self._chart_thread.start()

    def _stop_chart_thread(self):
        if self._chart_thread is not None:
            self._chart_thread.quit()
            self._chart_thread.wait(2000)
        self._chart_thread = None
        self._chart_worker = None
        self._chart_busy = False
        self.chart_btn.setEnabled(True)
        self.tf_box.setEnabled(True)

    def _on_chart_data(self, df):
        try:
            self._last_close = float(df["Close"].iloc[-1])
        except (KeyError, IndexError, ValueError):
            self._last_close = None
        chart.draw_chart(self.qt_chart, df=df)
        self.chart_label.setText(
            f"{config.DEFAULT_INSTRUMENT} \u2014 {self._timeframe} (UTC)")
        self._stop_chart_thread()

    def _on_chart_error(self, message):
        self.chart_label.setText(f"Chart unavailable \u2014 {message}")
        self._stop_chart_thread()

    # -- lifecycle ---------------------------------------------------------

    def closeEvent(self, event):
        if self.trade_panel is not None:
            self.trade_panel.close()
        if self._chart_thread is not None:
            self._chart_thread.quit()
            self._chart_thread.wait(2000)
        if self._report_thread is not None:
            self._report_thread.quit()
            self._report_thread.wait(2000)
        self.monitor.stop()
        self._news_timer.stop()
        if self._news_thread is not None:
            self._news_thread.quit()
            self._news_thread.wait(2000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
