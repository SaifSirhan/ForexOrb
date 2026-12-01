"""Manual trade panel for ForexOrb - MT5 XAUUSD, DEMO ONLY.

A modeless dialog for hand-placed demo orders. It is deliberately separate
from auto-trade: a different module, a different object, different colours,
its own magic number and comment, and it never touches engine.py or the
ledger. No signal evaluation, no paper-trade rows, no guard chain. Manual
is manual.

Hard rules this file obeys:

  - Prices come from MT5 XAUUSD, never from the chart. The chart is
    yfinance GC=F and the two differ by a $5-15 basis; GC=F prices must
    not appear here at all.
  - DEMO only. If account_info().trade_mode != DEMO the panel opens
    read-only with a red banner and the Buy/Sell buttons are disabled.
    broker.send_order() re-checks the mode on its own, so this is a UI
    guard on top of the real one, not a replacement.
  - Every MT5 call (symbol_info, symbol_info_tick, positions_get,
    order_send, history) runs on a QThread. Results come back via signals
    only; no widget is ever touched from a worker.

  panel = TradePanel(parent)
  panel.show()
"""

import json
import os
from datetime import datetime, timezone

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import bars
import broker
import config
import events

STATE_FILE = os.path.join(config.LOG_DIR, "trade_panel_state.json")

# Manual orders carry their own identity so today's manual P&L can be
# separated from anything auto-trade ever placed. Distinct from broker's
# magic (20261009) on purpose: these rows must never be summed together.
MANUAL_MAGIC = 20261010
MANUAL_COMMENT = "forexorb manual"

# Trader palette, shared with gui.py so the two panels read the same.
BUY_GREEN = "#0a8f4d"
SELL_RED = "#c0223b"
WARN_YELLOW = "#b8860b"

# SL/TP prefill distance, in MT5 points. On this broker's XAUUSD one point
# is $0.01, so 50 points is $0.50 - a deliberately tight default the user is
# expected to widen. It is a starting value, not a recommendation.
DEFAULT_LEVEL_POINTS = 50

POLL_MS = 1000
GUARD4_MINUTES = 30

COLUMNS = ["Ticket", "Symbol", "Side", "Volume", "Open", "Current",
           "SL", "TP", "P&L", "Close"]


def _load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError, TypeError):
        return dict(default)


def _save_json(path, data):
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except OSError:
        pass


# -- worker -----------------------------------------------------------------

class _Mt5Worker(QObject):
    """Runs one blocking MT5 operation off the GUI thread.

    The worker imports MetaTrader5 through broker/bars, so the panel never
    imports the package itself. Every result is emitted as a signal; the
    worker holds no widget reference and touches no UI.
    """

    # Snapshot: connection state, symbol, bid/ask/point/digits, positions,
    # today's manual realized P&L, and an optional Guard #4 event.
    snapshot = Signal(dict)
    # Result of a send/modify/close: {ok, kind, reason, retcode, detail}
    acted = Signal(dict)

    def __init__(self, action, params=None):
        super().__init__()
        self._action = action
        self._params = params or {}

    def run(self):
        fn = getattr(self, f"_do_{self._action}", None)
        if fn is None:
            self.acted.emit({"ok": False, "kind": self._action,
                             "reason": f"unknown action {self._action!r}"})
            return
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a worker must never crash
            self.acted.emit({"ok": False, "kind": self._action,
                             "reason": f"{type(exc).__name__}: {exc}"})

    # -- helpers -----------------------------------------------------------

    def _mt5(self):
        """Return (mt5, ok, resolved_symbol). Lazily initialises via broker."""
        mt5 = broker._mt5()
        if mt5 is None:
            return None, False, None
        if not mt5.initialize():
            return None, False, None
        symbol = bars.resolve_symbol(mt5)
        if symbol is not None:
            mt5.symbol_select(symbol, True)
        return mt5, True, symbol

    # -- actions -----------------------------------------------------------

    def _do_snapshot(self):
        mt5, ok, symbol = self._mt5()
        snap = {
            "connected": ok,
            "symbol": symbol,
            "demo": False,
            "mode_name": "",
            "bid": None, "ask": None, "point": None, "digits": 2,
            "positions": [],
            "manual_pnl": 0.0,
            "guard4": None,
        }
        if not ok:
            self.snapshot.emit(snap)
            return

        account = mt5.account_info()
        if account is not None:
            snap["demo"] = account.trade_mode == broker.TRADE_MODE_DEMO
            snap["mode_name"] = broker.TRADE_MODE_NAMES.get(
                account.trade_mode, f"UNKNOWN({account.trade_mode})")

        if symbol is not None:
            info = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if info is not None:
                snap["point"] = info.point
                snap["digits"] = info.digits
            if tick is not None:
                snap["bid"] = tick.bid
                snap["ask"] = tick.ask

            positions = mt5.positions_get(symbol=symbol)
            if positions:
                for p in positions:
                    snap["positions"].append({
                        "ticket": p.ticket,
                        "symbol": p.symbol,
                        "side": "BUY" if p.type == mt5.POSITION_TYPE_BUY
                                else "SELL",
                        # P&L straight from the terminal - never recomputed.
                        "volume": p.volume,
                        "open": p.price_open,
                        "current": p.price_current,
                        "sl": p.sl,
                        "tp": p.tp,
                        "profit": p.profit,
                        "magic": p.magic,
                        "comment": p.comment,
                    })

        snap["manual_pnl"] = self._manual_pnl(mt5, symbol)
        # Guard #4 is a warning here, not a block. events.high_impact_within
        # is pure (in-memory cache) so it is safe to call on the worker.
        snap["guard4"] = events.high_impact_within(GUARD4_MINUTES)
        self.snapshot.emit(snap)

    def _manual_pnl(self, mt5, symbol):
        """Sum today's realized P&L for MANUAL rows only.

        Filtered by magic number so auto-trade deals can never be mixed into
        the manual total. Uses the broker server's day boundary, not UTC:
        history_deals_get(datetime, datetime) compares against deal times as
        the terminal reports them.
        """
        now = datetime.now()
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        deals = mt5.history_deals_get(start, now)
        if not deals:
            return 0.0
        total = 0.0
        for d in deals:
            if getattr(d, "magic", None) != MANUAL_MAGIC:
                continue
            # DEAL_ENTRY_OUT is the closing leg that realizes P&L; the
            # opening leg carries zero. Summing both would double-count.
            if getattr(d, "entry", None) in (mt5.DEAL_ENTRY_OUT,
                                             mt5.DEAL_ENTRY_OUT_BY):
                total += d.profit + d.swap + d.commission
        return total

    def _do_send(self):
        direction = self._params["direction"]
        volume = self._params["volume"]
        sl = self._params.get("sl")
        tp = self._params.get("tp")

        mt5, ok, symbol = self._mt5()
        if not ok or symbol is None:
            self.acted.emit({"ok": False, "kind": "send",
                             "reason": "MT5 not reachable"})
            return

        account = mt5.account_info()
        if account is None or account.trade_mode != broker.TRADE_MODE_DEMO:
            mode = broker.TRADE_MODE_NAMES.get(
                getattr(account, "trade_mode", -1), "UNKNOWN")
            self.acted.emit({"ok": False, "kind": "send", "retcode": None,
                             "reason": f"refused: account is {mode}, not DEMO"})
            return

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            self.acted.emit({"ok": False, "kind": "send",
                             "reason": f"no tick for {symbol}"})
            return

        is_buy = direction == "BUY"
        order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        price = tick.ask if is_buy else tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": float(price),
            "deviation": broker.DEVIATION,
            "magic": MANUAL_MAGIC,
            "comment": MANUAL_COMMENT,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        if sl is not None:
            request["sl"] = float(sl)
        if tp is not None:
            request["tp"] = float(tp)

        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            self.acted.emit({"ok": False, "kind": "send", "reason":
                             f"order_send returned None ({code}, {msg!r})"})
            return
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            self.acted.emit({"ok": False, "kind": "send",
                             "retcode": result.retcode,
                             "reason": f"retcode {result.retcode}",
                             "detail": getattr(result, "comment", "")})
            return

        self.acted.emit({"ok": True, "kind": "send", "retcode": result.retcode,
                         "detail": f"{direction} {volume} {symbol} @ "
                                   f"{result.price:.{3}f}"})

    def _do_close(self):
        ticket = self._params["ticket"]
        mt5, ok, symbol = self._mt5()
        if not ok or symbol is None:
            self.acted.emit({"ok": False, "kind": "close",
                             "reason": "MT5 not reachable"})
            return
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            self.acted.emit({"ok": False, "kind": "close",
                             "reason": f"position {ticket} not found"})
            return
        p = positions[0]
        self._close_position(mt5, p, vol=p.volume, kind="close")

    def _do_close_half(self):
        ticket = self._params["ticket"]
        mt5, ok, symbol = self._mt5()
        if not ok or symbol is None:
            self.acted.emit({"ok": False, "kind": "close_half",
                             "reason": "MT5 not reachable"})
            return
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            self.acted.emit({"ok": False, "kind": "close_half",
                             "reason": f"position {ticket} not found"})
            return
        p = positions[0]
        info = mt5.symbol_info(p.symbol)
        # Respect the broker's lot step: half of 0.01 is not a valid lot.
        vol = p.volume / 2.0
        if info is not None and info.volume_step:
            step = info.volume_step
            vol = max(info.volume_min, round(vol / step) * step)
        if vol >= p.volume:
            self.acted.emit({"ok": False, "kind": "close_half",
                             "reason": f"cannot halve {p.volume} lots"})
            return
        self._close_position(mt5, p, vol=vol, kind="close_half")

    def _do_close_all(self):
        mt5, ok, symbol = self._mt5()
        if not ok or symbol is None:
            self.acted.emit({"ok": False, "kind": "close_all",
                             "reason": "MT5 not reachable"})
            return
        positions = mt5.positions_get(symbol=symbol)
        if not positions:
            self.acted.emit({"ok": False, "kind": "close_all",
                             "reason": "no open positions"})
            return
        results = []
        for p in positions:
            results.append(self._close_position(mt5, p, vol=p.volume,
                                                kind="close_all", emit=False))
        failed = [r for r in results if not r.get("ok")]
        if failed:
            self.acted.emit({"ok": False, "kind": "close_all",
                             "reason": f"{len(failed)} of {len(results)} "
                                       f"failed: {failed[0].get('reason')}"})
        else:
            self.acted.emit({"ok": True, "kind": "close_all",
                             "detail": f"closed {len(results)} position(s)"})

    def _close_position(self, mt5, p, vol, kind, emit=True):
        """Send the opposite-side deal that closes (or reduces) `p`."""
        is_buy = p.type == mt5.POSITION_TYPE_BUY
        order_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(p.symbol)
        if tick is None:
            result = {"ok": False, "kind": kind,
                      "reason": f"no tick for {p.symbol}"}
            if emit:
                self.acted.emit(result)
            return result
        price = tick.bid if is_buy else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": p.symbol,
            "volume": float(vol),
            "type": order_type,
            "position": p.ticket,
            "price": float(price),
            "deviation": broker.DEVIATION,
            "magic": MANUAL_MAGIC,
            "comment": MANUAL_COMMENT,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            out = {"ok": False, "kind": kind,
                   "reason": f"order_send returned None ({code}, {msg!r})"}
            if emit:
                self.acted.emit(out)
            return out
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            out = {"ok": False, "kind": kind, "retcode": result.retcode,
                   "reason": f"retcode {result.retcode}",
                   "detail": getattr(result, "comment", "")}
            if emit:
                self.acted.emit(out)
            return out
        out = {"ok": True, "kind": kind,
               "detail": f"closed {vol} of {p.ticket}"}
        if emit:
            self.acted.emit(out)
        return out

    def _do_modify(self):
        ticket = self._params["ticket"]
        sl = self._params.get("sl")
        tp = self._params.get("tp")
        mt5, ok, symbol = self._mt5()
        if not ok or symbol is None:
            self.acted.emit({"ok": False, "kind": "modify",
                             "reason": "MT5 not reachable"})
            return
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            self.acted.emit({"ok": False, "kind": "modify",
                             "reason": f"position {ticket} not found"})
            return
        p = positions[0]
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": p.symbol,
            "position": p.ticket,
            "sl": float(sl if sl is not None else p.sl),
            "tp": float(tp if tp is not None else p.tp),
        }
        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            self.acted.emit({"ok": False, "kind": "modify",
                             "reason": f"order_send returned None "
                                       f"({code}, {msg!r})"})
            return
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            self.acted.emit({"ok": False, "kind": "modify",
                             "retcode": result.retcode,
                             "reason": f"retcode {result.retcode}"})
            return
        self.acted.emit({"ok": True, "kind": "modify",
                         "detail": f"SL/TP set on {ticket}"})


# -- panel ------------------------------------------------------------------

class TradePanel(QDialog):
    """Modeless manual-trade dialog for the DEMO gold account."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manual Trade \u2014 MT5 XAUUSD (DEMO)")
        self.setModal(False)
        self.resize(600, 500)

        self._state = _load_json(STATE_FILE, {})
        self._connected = False
        self._demo = False
        self._symbol = None
        self._point = None
        self._digits = 2
        self._bid = None
        self._ask = None

        self._thread = None
        self._worker = None
        self._busy = False       # a send/modify/close is in flight
        self._snapping = False   # a snapshot is in flight

        self._build()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(POLL_MS)
        self._poll()

    # -- construction ------------------------------------------------------

    def _build(self):
        root = QVBoxLayout(self)

        self.banner = QLabel("")
        self.banner.setObjectName("tpBanner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        root.addWidget(self.banner)

        root.addWidget(self._build_top())
        root.addWidget(self._build_entry())
        root.addWidget(self._build_positions(), stretch=1)
        root.addWidget(self._build_footer())

        self.setStyleSheet(self._stylesheet())
        self._apply_geometry()

    def _build_top(self):
        frame = QFrame()
        frame.setObjectName("tpTop")
        grid = QGridLayout(frame)
        grid.setContentsMargins(10, 8, 10, 8)

        self.conn_dot = QLabel("\u25cf")
        self.conn_dot.setObjectName("tpDotOff")
        grid.addWidget(self.conn_dot, 0, 0)

        self.conn_label = QLabel("not connected")
        grid.addWidget(self.conn_label, 0, 1)

        self.retry_btn = QPushButton("Retry")
        self.retry_btn.clicked.connect(self._poll)
        grid.addWidget(self.retry_btn, 0, 2)

        self.sym_label = QLabel("\u2014")
        self.sym_label.setObjectName("tpSymbol")
        grid.addWidget(self.sym_label, 0, 3, alignment=Qt.AlignRight)

        self.bid_label = QLabel("Bid \u2014")
        self.ask_label = QLabel("Ask \u2014")
        self.spread_label = QLabel("Spread \u2014")
        for i, w in enumerate((self.bid_label, self.ask_label,
                               self.spread_label)):
            grid.addWidget(w, 1, i * 2, 1, 2)
        return frame

    def _build_entry(self):
        frame = QFrame()
        frame.setObjectName("tpEntry")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(10, 8, 10, 8)

        row = QHBoxLayout()
        self.buy_btn = QPushButton("BUY")
        self.buy_btn.setObjectName("tpBuy")
        self.buy_btn.clicked.connect(lambda: self._send("BUY"))
        row.addWidget(self.buy_btn)

        self.sell_btn = QPushButton("SELL")
        self.sell_btn.setObjectName("tpSell")
        self.sell_btn.clicked.connect(lambda: self._send("SELL"))
        row.addWidget(self.sell_btn)

        row.addWidget(QLabel("Volume"))
        self.vol = QDoubleSpinBox()
        self.vol.setDecimals(2)
        self.vol.setMinimum(0.01)
        self.vol.setMaximum(1.0)
        self.vol.setSingleStep(0.01)
        self.vol.setValue(0.01)
        row.addWidget(self.vol)
        row.addStretch(1)
        outer.addLayout(row)

        levels = QHBoxLayout()
        levels.addWidget(QLabel("SL"))
        self.sl = QDoubleSpinBox()
        self.sl.setDecimals(2)
        self.sl.setRange(0.0, 1_000_000.0)
        self.sl.setSpecialValueText("\u2014")
        levels.addWidget(self.sl)

        levels.addWidget(QLabel("TP"))
        self.tp = QDoubleSpinBox()
        self.tp.setDecimals(2)
        self.tp.setRange(0.0, 1_000_000.0)
        self.tp.setSpecialValueText("\u2014")
        levels.addWidget(self.tp)

        self.clear_levels = QPushButton("\u00d7")
        self.clear_levels.setFixedWidth(28)
        self.clear_levels.setToolTip("Clear SL and TP")
        self.clear_levels.clicked.connect(self._clear_levels)
        levels.addWidget(self.clear_levels)
        levels.addStretch(1)
        outer.addLayout(levels)

        self.confirm = QCheckBox("Confirm each manual order")
        self.confirm.setChecked(bool(self._state.get("confirm", True)))
        self.confirm.toggled.connect(self._save_state)
        outer.addWidget(self.confirm)

        self.error = QLabel("")
        self.error.setObjectName("tpError")
        self.error.setWordWrap(True)
        outer.addWidget(self.error)
        return frame

    def _build_positions(self):
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        return self.table

    def _build_footer(self):
        frame = QFrame()
        frame.setObjectName("tpFooter")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(10, 6, 10, 6)

        self.pnl_label = QLabel("Today's manual realized P&L: \u2014")
        lay.addWidget(self.pnl_label)

        note = QLabel("Manual demo orders. Not connected to auto-trade.")
        note.setObjectName("tpMuted")
        lay.addWidget(note)
        return frame

    def _stylesheet(self):
        return f"""
        QDialog {{ background: #f6f2ea; color: #2a2620;
                   font-family: 'Segoe UI', sans-serif; font-size: 12px; }}
        QFrame#tpTop, QFrame#tpEntry, QFrame#tpFooter {{
            background: #efe9df; border: 1px solid #cfc6b8; }}
        QLabel#tpSymbol {{ color: #1d3a5f; font-size: 17px; font-weight: bold;
                           letter-spacing: 2px; }}
        QLabel#tpMuted {{ color: #6b6353; font-size: 11px; }}
        QLabel#tpError {{ color: {SELL_RED}; font-size: 11px; }}
        QLabel#tpDotOn {{ color: {BUY_GREEN}; font-size: 16px; }}
        QLabel#tpDotOff {{ color: {SELL_RED}; font-size: 16px; }}
        QLabel#tpBannerWarn {{ color: #4a3a00; background: #fdf3cf;
                               border: 1px solid {WARN_YELLOW}; padding: 6px; }}
        QLabel#tpBannerRed {{ color: #ffffff; background: {SELL_RED};
                              border: 1px solid #7a1425; padding: 6px;
                              font-weight: bold; }}
        QPushButton {{ background: #f6f2ea; border: 1px solid #b9ae9c;
                       padding: 6px 14px; }}
        QPushButton:hover {{ border-color: #a8862c; color: #a8862c; }}
        QPushButton:disabled {{ color: #a89f8d; border-color: #cfc6b8; }}
        QPushButton#tpBuy {{ color: {BUY_GREEN}; border-color: {BUY_GREEN};
                             font-weight: bold; }}
        QPushButton#tpSell {{ color: {SELL_RED}; border-color: {SELL_RED};
                              font-weight: bold; }}
        QTableWidget {{ background: #fbf8f2; gridline-color: #cfc6b8;
                        border: 1px solid #b9ae9c; }}
        QHeaderView::section {{ background: #efe9df; color: #4a4335;
                                border: 0; border-right: 1px solid #cfc6b8;
                                padding: 5px; }}
        """

    # -- geometry persistence ---------------------------------------------

    def _apply_geometry(self):
        g = self._state.get("geometry")
        if isinstance(g, list) and len(g) == 4:
            self.setGeometry(*[int(v) for v in g])

    def _save_geometry(self):
        self._state["geometry"] = [self.x(), self.y(), self.width(),
                                   self.height()]
        _save_json(STATE_FILE, self._state)

    def _save_state(self):
        self._state["confirm"] = self.confirm.isChecked()
        _save_json(STATE_FILE, self._state)

    # -- polling -----------------------------------------------------------

    def _poll(self):
        """Snapshot the terminal, unless a worker is already running.

        One worker slot only: a snapshot must never replace a send that is
        mid-flight, or _stop_worker would kill the thread inside order_send
        and the order would be lost with no result delivered.
        """
        if self._snapping or self._busy:
            return
        self._snapping = True
        self._run_worker("snapshot")

    def _run_worker(self, action, params=None, for_send=False):
        """Start a worker for `action`. Exactly one worker runs at a time.

        A send is refused outright while anything else is in flight (the
        buttons are disabled anyway, but the 1s timer can still fire); a
        snapshot is skipped while a send is in flight. Overlap is what makes
        a send's result get delivered to a dead worker.
        """
        if self._thread is not None:
            return
        if for_send and self._busy:
            return
        if for_send:
            self._busy = True
            self._set_buttons_enabled(False)

        self._thread = QThread(self)
        self._worker = _Mt5Worker(action, params)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.snapshot.connect(self._on_snapshot)
        self._worker.acted.connect(self._on_acted)
        self._thread.start()

    def _stop_worker(self):
        """Tear down the worker. The worker is always already finished."""
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None

    def _on_snapshot(self, snap):
        self._snapping = False
        self._stop_worker()

        self._connected = snap["connected"]
        self._demo = snap["demo"]
        self._symbol = snap["symbol"]
        self._point = snap["point"]
        self._digits = snap["digits"]
        self._bid = snap["bid"]
        self._ask = snap["ask"]

        if self._connected:
            self.conn_dot.setObjectName("tpDotOn")
            self.conn_label.setText(
                f"connected \u2014 {snap['mode_name'] or 'account'}")
            self.retry_btn.setEnabled(False)
        else:
            self.conn_dot.setObjectName("tpDotOff")
            self.conn_label.setText("not connected")
            self.retry_btn.setEnabled(True)
        # Re-polish so the objectName swap repaints the dot colour.
        self.conn_dot.style().unpolish(self.conn_dot)
        self.conn_dot.style().polish(self.conn_dot)

        sym = self._symbol or "\u2014"
        self.sym_label.setText(sym)

        d = self._digits
        self.bid_label.setText("Bid \u2014" if self._bid is None
                               else f"Bid {self._bid:.{d}f}")
        self.ask_label.setText("Ask \u2014" if self._ask is None
                               else f"Ask {self._ask:.{d}f}")
        if self._bid is not None and self._ask is not None and self._point:
            pts = (self._ask - self._bid) / self._point
            self.spread_label.setText(f"Spread {pts:.0f} pts")
        else:
            self.spread_label.setText("Spread \u2014")

        self._prefill_levels()
        self._fill_positions(snap["positions"])

        pnl = snap["manual_pnl"]
        color = BUY_GREEN if pnl >= 0 else SELL_RED
        self.pnl_label.setText(
            f"Today's manual realized P&L: {pnl:+.2f} USD")
        self.pnl_label.setStyleSheet(f"color: {color};")

        self._update_banners(snap)

    def _update_banners(self, snap):
        if self._connected and not self._demo:
            self._show_banner(
                f"READ-ONLY \u2014 account mode is {snap['mode_name']}, not "
                f"DEMO. Buy/Sell disabled.", red=True)
        else:
            g4 = snap.get("guard4")
            if g4 is not None:
                self._show_banner(
                    f"{g4['event']} in {g4['minutes']:.0f} min \u2014 high "
                    f"impact.", red=False)
            else:
                self.banner.hide()

        read_only = self._connected and not self._demo
        self._set_buttons_enabled(not read_only and not self._busy)

    def _show_banner(self, text, red):
        self.banner.setObjectName("tpBannerRed" if red else "tpBannerWarn")
        self.banner.setText(text)
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner.show()

    def _set_buttons_enabled(self, enabled):
        self.buy_btn.setEnabled(enabled)
        self.sell_btn.setEnabled(enabled)

    def _prefill_levels(self):
        """Prefill SL/TP with current price +/- DEFAULT_LEVEL_POINTS."""
        if self._bid is None or self._ask is None or not self._point:
            return
        # Only prefill fields the user has not typed into (zeroed).
        if self.sl.value() == 0.0:
            self.sl.setValue(round((self._bid - DEFAULT_LEVEL_POINTS
                                    * self._point), self._digits))
        if self.tp.value() == 0.0:
            self.tp.setValue(round((self._ask + DEFAULT_LEVEL_POINTS
                                    * self._point), self._digits))

    def _clear_levels(self):
        self.sl.setValue(0.0)
        self.tp.setValue(0.0)

    # -- positions table ---------------------------------------------------

    def _fill_positions(self, positions):
        self.table.setRowCount(0)
        for p in positions:
            r = self.table.rowCount()
            self.table.insertRow(r)
            d = self._digits
            cells = [
                str(p["ticket"]), p["symbol"], p["side"],
                f"{p['volume']:.2f}",
                f"{p['open']:.{d}f}", f"{p['current']:.{d}f}",
                f"{p['sl']:.{d}f}" if p["sl"] else "\u2014",
                f"{p['tp']:.{d}f}" if p["tp"] else "\u2014",
                # The broker's own number, straight through.
                f"{p['profit']:+.2f}",
            ]
            for c, val in enumerate(cells):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if c == 2:
                    item.setForeground(QColor(BUY_GREEN if val == "BUY"
                                              else SELL_RED))
                if c == 8:
                    item.setForeground(QColor(BUY_GREEN if p["profit"] >= 0
                                              else SELL_RED))
                self.table.setItem(r, c, item)

            close_btn = QPushButton("Close")
            close_btn.setObjectName("tpClose")
            close_btn.clicked.connect(
                lambda _=False, t=p["ticket"]: self._close(t))
            self.table.setCellWidget(r, len(COLUMNS) - 1, close_btn)

    # -- context menu ------------------------------------------------------

    def _context_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        ticket_item = self.table.item(row, 0)
        if ticket_item is None:
            return
        ticket = int(ticket_item.text())

        menu = QMenu(self)
        act_modify = menu.addAction("Modify SL/TP")
        act_half = menu.addAction("Close half")
        menu.addSeparator()
        act_all = menu.addAction("Close all")

        chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
        if chosen is act_modify:
            self._modify(ticket)
        elif chosen is act_half:
            self._run_worker("close_half", {"ticket": ticket}, for_send=True)
        elif chosen is act_all:
            self._run_worker("close_all", {}, for_send=True)

    def _modify(self, ticket):
        """Prompt for new SL/TP, then send TRADE_ACTION_SLTP."""
        from PySide6.QtWidgets import QInputDialog
        d = self._digits
        cur_sl = self.sl.value()
        cur_tp = self.tp.value()
        sl, ok = QInputDialog.getDouble(
            self, "Modify SL", "Stop loss price (0 = leave):",
            cur_sl, 0.0, 1_000_000.0, d)
        if not ok:
            return
        tp, ok = QInputDialog.getDouble(
            self, "Modify TP", "Take profit price (0 = leave):",
            cur_tp, 0.0, 1_000_000.0, d)
        if not ok:
            return
        self._run_worker("modify", {"ticket": ticket,
                                    "sl": sl if sl else None,
                                    "tp": tp if tp else None}, for_send=True)

    # -- actions -----------------------------------------------------------

    def _close(self, ticket):
        self._run_worker("close", {"ticket": ticket}, for_send=True)

    def _send(self, direction):
        if not self._connected or not self._demo:
            return
        vol = self.vol.value()
        sl = self.sl.value() or None
        tp = self.tp.value() or None

        if self.confirm.isChecked():
            level_text = (f"\nSL {sl:.2f}  TP {tp:.2f}"
                          if (sl or tp) else "\nNo SL/TP")
            reply = QMessageBox.question(
                self, "Confirm manual order",
                f"Send {direction} {vol:.2f} {self._symbol or ''}?"
                f"{level_text}\n\nDEMO account. This is a real order on the "
                f"demo server.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return

        self.error.setText("")
        self._run_worker("send", {"direction": direction, "volume": vol,
                                  "sl": sl, "tp": tp}, for_send=True)

    def _on_acted(self, result):
        self._busy = False
        self._stop_worker()

        if not result.get("ok"):
            retcode = result.get("retcode")
            prefix = f"[{retcode}] " if retcode is not None else ""
            detail = result.get("detail") or ""
            self.error.setText(f"{prefix}{result.get('reason', 'failed')} "
                               f"{detail}".strip())
        else:
            self.error.setText("")
        self._set_buttons_enabled(self._connected and self._demo)
        # Pull fresh state immediately so the table reflects the change.
        self._poll()

    # -- lifecycle ---------------------------------------------------------

    def closeEvent(self, event):
        self._save_geometry()
        self._timer.stop()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        super().closeEvent(event)

    def moveEvent(self, event):
        super().moveEvent(event)
