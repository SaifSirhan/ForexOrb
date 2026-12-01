"""Auto-trade guard chain for ForexOrb (Phase 6).

DEMO ONLY. Default OFF. This module decides whether a monitor bias change
is allowed to place an order, and it is the only thing that calls
broker.send_order(). It never bypasses broker's own demo re-check.

Five guards, evaluated in order. ALL must pass to trade:

  1. Demo account. account_info().trade_mode must be DEMO. If it is not, the
     toggle refuses, logs, and DISABLES ITSELF for the session.
  2. Conviction. Bias confidence must be >= 4. A NEUTRAL/LEAN read never
     trades; only the actionable LONG/SHORT tiers with high confidence.
  3. Ledger edge. The paper ledger must show a positive net edge over at
     least 30 trades. This is the guard that says "the strategy has not
     been proven" and on current evidence it refuses. Do NOT weaken it.
  4. Event blackout. No high-impact event within 30 minutes (events.py).
  5. Daily loss limit. Once the day's realised loss reaches 2 x BASE_UNIT,
     trading stops for the rest of the day.

State lives in logs/autotrade_state.json: the toggle, per-day realised P&L,
and the day it belongs to. A new UTC day resets the daily loss counter.

Order volume is the ledger's confidence-tier size table, same as the paper
simulation, so the demo account trades the exact size the ledger modelled.
"""

import json
import os
import time
from datetime import datetime, timezone

from PySide6.QtCore import QObject, Signal

import broker
import config
import events
import ledger
import store

STATE_FILE = os.path.join(config.LOG_DIR, "autotrade_state.json")

MIN_CONFIDENCE = 4
EVENT_BLACKOUT_MIN = 30
DAILY_LOSS_LIMIT = 2.0 * ledger.BASE_UNIT

GUARD_DEMO = "demo account"
GUARD_CONFIDENCE = "confidence >= 4"
GUARD_EDGE = "ledger positive expectancy (n >= 60, both halves)"
GUARD_EVENT = "no high-impact event within 30 min"
GUARD_LOSS = "daily loss limit not hit"


# -- pure guard evaluation -------------------------------------------------

def ledger_edge_ok(symbol=None, tf=None, min_trades=ledger.MIN_TRADES):
    """True only if the ledger's own verdict is YES for ONE symbol/timeframe.

    Reuses ledger.edge_verdict so guard #3 and the Phase 5 report can never
    disagree: the gating criterion is per-trade expectancy - the bootstrap
    95% CI on mean net P&L per trade must sit entirely above zero on the
    full sample AND on each time-ordered half. Win rate is a secondary
    readout in the report only; it does not gate, because a low-win-rate /
    high-payoff system can be net profitable and a win-rate gate would
    wrongly reject it.

    Guard #3 measures one instrument on one timeframe. Summing P&L across
    symbols or timeframes measures a portfolio that was never traded and can
    average a real edge away against a losing pairing. `symbol` and `tf` must
    both be given; without them the guard refuses rather than guessing which
    pairing is meant.

    Only trades whose pattern prior was informative (prior_status IS NULL)
    are counted. Signals whose pattern had no measurable prior, or one whose
    Wilson interval straddles 50%, are observation rows: they were never
    evidence about the strategy and including them lets noise dilute the
    only sample this guard is supposed to judge. The excluded counts are
    reported alongside so the size of that exclusion is never hidden.

    The P&L rows are ordered by (exit_ts, id) before the verdict, because
    the expectancy criterion splits the sequence into time-ordered halves;
    without a deterministic order "first half" has no meaning and the verdict
    would not be reproducible. Fewer than the minimum rows, halves too small,
    an unknown pairing, or an unreadable table also returns False - an
    unproven strategy must not auto-trade.
    """
    if not symbol or not tf:
        return False, "no symbol/tf pairing given to measure"
    try:
        with store.connect() as conn:
            # Fail closed on a stale cost model, exactly like Guard #4's
            # calendar check. If any row was priced under a different
            # HALF_SPREAD/SLIPPAGE, its P&L is not comparable to the current
            # fill model and the verdict it would produce is fiction. Refuse
            # rather than auto-refresh: a human decides when to re-run the
            # ledger, because a silent resim is itself a surprise.
            want = ledger.cost_model_version()
            stale = conn.execute(
                "SELECT COUNT(*) AS n FROM trades "
                "WHERE symbol = ? AND tf = ? "
                "AND (cost_version IS NULL OR cost_version != ?)",
                (symbol, tf, want)).fetchone()
            if int(stale["n"] or 0) > 0:
                return (False,
                        f"{symbol} {tf}: stale cost model ({int(stale['n'])} "
                        f"rows not at {want}) \u2014 re-run ledger.py --report "
                        f"to refresh trades")
            rows = conn.execute(
                "SELECT pnl FROM trades WHERE symbol = ? AND tf = ? "
                "AND prior_status IS NULL "
                "ORDER BY exit_ts ASC, id ASC",
                (symbol, tf)).fetchall()
            # The excluded breakdown must come from the UNFILTERED set: the
            # query above sees only the counted rows, so a SUM over its own
            # rows can never report what was dropped.
            tot = conn.execute(
                "SELECT COUNT(*) AS n_all, "
                "SUM(CASE WHEN prior_status = 'no_prior' THEN 1 ELSE 0 END) "
                "  AS n_no_prior, "
                "SUM(CASE WHEN prior_status = 'ci_straddles' THEN 1 ELSE 0 "
                "END) AS n_straddles "
                "FROM trades WHERE symbol = ? AND tf = ?",
                (symbol, tf)).fetchone()
        pnls = [r["pnl"] for r in rows if r["pnl"] is not None]
        n = len(pnls)
        n_no_prior = int(tot["n_no_prior"] or 0)
        n_straddles = int(tot["n_straddles"] or 0)
        n_all = int(tot["n_all"] or 0)
    except Exception as exc:  # noqa: BLE001 - a DB error must not pass a guard
        return False, f"ledger unreadable: {exc}"

    tag = f"{symbol} {tf}"
    excluded = n_all - n
    counts = (f"[counted {n}, excluded {excluded} "
              f"({n_no_prior} no_prior / {n_straddles} ci_straddles), "
              f"of {n_all}]")
    if n < min_trades:
        return False, f"{tag}: only {n} counted trades (< {min_trades}) {counts}"

    label, detail = ledger.expectancy_verdict(pnls, min_trades=min_trades)
    if label == "YES":
        return True, f"{tag}: {detail} {counts}"
    return False, f"{tag}: {label} - {detail} {counts}"


def check_guards(direction, confidence, bias, day_loss, symbol=None, tf=None,
                 now=None):
    """Evaluate all five guards. Returns (allowed, [(guard, ok, detail)]).

    Pure apart from reading the account, the events cache and the ledger -
    it places no order and mutates no state. The GUI and the tests both use
    this so the decision is identical in both.

    `symbol`/`tf` scope guard #3 to one pairing; without them it refuses.
    """
    results = []

    ok, detail = broker.ensure_demo()
    results.append((GUARD_DEMO, ok, detail))

    conf_ok = isinstance(confidence, int) and confidence >= MIN_CONFIDENCE
    conf_detail = (f"confidence {confidence}" if conf_ok
                   else f"confidence {confidence} < {MIN_CONFIDENCE}")
    results.append((GUARD_CONFIDENCE, conf_ok, conf_detail))

    edge_ok, edge_detail = ledger_edge_ok(symbol=symbol, tf=tf)
    results.append((GUARD_EDGE, edge_ok, edge_detail))

    ev_ok = events.calendar_available()
    if not ev_ok:
        results.append((GUARD_EVENT, False,
                        "calendar unavailable \u2014 guard 4 cannot evaluate"))
    else:
        imminent = events.high_impact_within(EVENT_BLACKOUT_MIN, now=now)
        event_ok = imminent is None
        event_detail = ("no high-impact event in window" if event_ok
                        else f"{imminent['event']} in "
                             f"{imminent['minutes']:.0f} min")
        results.append((GUARD_EVENT, event_ok, event_detail))

    loss_ok = day_loss < DAILY_LOSS_LIMIT
    loss_detail = (f"day loss {day_loss:.2f} < {DAILY_LOSS_LIMIT:.2f}"
                   if loss_ok
                   else f"day loss {day_loss:.2f} >= limit "
                        f"{DAILY_LOSS_LIMIT:.2f}")
    results.append((GUARD_LOSS, loss_ok, loss_detail))

    allowed = all(ok for _g, ok, _d in results)
    return allowed, results


def _today(now=None):
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d")


# -- persistent state ------------------------------------------------------

def _load_state():
    """Read the toggle + daily loss. Corrupt/missing -> OFF, this day, 0."""
    default = {"enabled": False, "day": _today(), "day_loss": 0.0}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError):
        return default

    state = {
        "enabled": bool(data.get("enabled", False)),
        "day": str(data.get("day") or _today()),
        "day_loss": float(data.get("day_loss") or 0.0),
    }
    # A new UTC day resets the realised loss.
    if state["day"] != _today():
        state["day"] = _today()
        state["day_loss"] = 0.0
    return state


def _save_state(state):
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
    except OSError:
        pass


# -- controller ------------------------------------------------------------

class AutoTrader(QObject):
    """Owns the auto-trade toggle and the order path.

    Signals
      traded(dict)        - an order was placed; carries the broker result
      refused(str, list)  - a guard blocked the trade; (reason, guard table)
      disabled(str)       - the toggle turned itself off; carries the reason
      state_changed(dict) - the persisted state changed
    """

    traded = Signal(dict)
    refused = Signal(str, list)
    disabled = Signal(str)
    state_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = _load_state()

    # -- state -------------------------------------------------------------

    @property
    def enabled(self):
        return self._state["enabled"]

    @property
    def day_loss(self):
        return self._state["day_loss"]

    def enable(self):
        """Turn the toggle on without trading. Guards still gate each order."""
        self._state["enabled"] = True
        _save_state(self._state)
        self.state_changed.emit(dict(self._state))

    def disable(self, reason=""):
        """Turn the toggle off. `reason` is surfaced to the GUI when given."""
        was = self._state["enabled"]
        self._state["enabled"] = False
        _save_state(self._state)
        self.state_changed.emit(dict(self._state))
        if was and reason:
            self.disabled.emit(reason)

    def record_pnl(self, pnl):
        """Add realised P&L to today's running loss and persist it."""
        self._state["day_loss"] = self._state["day_loss"] + float(pnl)
        _save_state(self._state)
        self.state_changed.emit(dict(self._state))

    # -- order path --------------------------------------------------------

    def maybe_trade(self, direction, confidence, bias, symbol=None, tf=None,
                    size=None):
        """Run the guards and, if all pass, send one demo order.

        Returns the broker result dict on a trade, or None when refused.
        Never raises: broker.send_order is already exception-free, and the
        guard chain swallows its own reads.

        `symbol`/`tf` identify the pairing guard #3 measures. Omitting them
        makes guard #3 refuse, by design.
        """
        if not self._state["enabled"]:
            return None

        allowed, table = check_guards(direction, confidence, bias,
                                      self._state["day_loss"],
                                      symbol=symbol, tf=tf)

        if not allowed:
            failed = [g for g, ok, _d in table if not ok]
            reason = "blocked by: " + ", ".join(failed)
            self.refused.emit(reason, [list(r) for r in table])
            # Guard #1 failing means the account is not a demo at all: that
            # is not a transient block, so the toggle disables for the day.
            if GUARD_DEMO in failed:
                self.disable("account is not a demo account; auto-trade off")
            return None

        volume = float(size) if size is not None else \
            ledger.SIZE_BY_CONFIDENCE.get(confidence, ledger.BASE_UNIT)

        result = broker.send_order(direction, volume)
        if not result.get("ok"):
            self.refused.emit(f"order failed: {result.get('reason')}",
                              [list(r) for r in table])
            return None

        self.traded.emit(result)
        return result

    def stop(self, reason="kill switch"):
        """STOP button: disable the toggle and close the terminal."""
        self.disable(reason)
        broker.shutdown()
