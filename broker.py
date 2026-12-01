"""MetaTrader 5 order plumbing for ForexOrb (Phase 6).

DEMO ONLY. This module can place real orders, so every path that could send
one re-checks the account is a demo account first. The check is not a
formality in the UI layer: submit() refuses on its own if the connected
account is not trade_mode == DEMO, so no caller can bypass it.

Nothing here runs at import time. The terminal is initialised lazily on the
first submit() or shutdown(), and the connection is owned by this module.

  broker.ensure_demo()            -> (ok, message)
  broker.account_summary()        -> dict | None
  broker.send_order(direction, size) -> dict result (never raises)
  broker.shutdown()               -> closes the terminal connection
"""

import time

# MT5 account trade modes.
TRADE_MODE_DEMO = 0
TRADE_MODE_CONTEST = 1
TRADE_MODE_REAL = 2

TRADE_MODE_NAMES = {
    TRADE_MODE_DEMO: "DEMO",
    TRADE_MODE_CONTEST: "CONTEST",
    TRADE_MODE_REAL: "REAL",
}

# Deviation tolerated on the filling price, in points. Gold has wide ticks;
# this is large enough to fill on a normal spread without chasing.
DEVIATION = 20

_initialised = False


class BrokerError(RuntimeError):
    """Raised when an order cannot be sent. Callers treat absence as failure."""


def _mt5():
    """Import MetaTrader5 lazily, or None if unavailable."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return None
    return mt5


def _ensure_initialised():
    """Initialise the MT5 terminal once. Returns (mt5, ok, message)."""
    global _initialised
    mt5 = _mt5()
    if mt5 is None:
        return None, False, "MetaTrader5 package is not installed"

    if _initialised:
        return mt5, True, "connected"

    if not mt5.initialize():
        code, message = mt5.last_error()
        return None, False, f"mt5.initialize() failed: ({code}, {message!r})"

    _initialised = True
    return mt5, True, "connected"


def account_summary():
    """Return a dict describing the account, or None if unreachable."""
    mt5, ok, _msg = _ensure_initialised()
    if not ok:
        return None
    account = mt5.account_info()
    if account is None:
        return None
    mode = account.trade_mode
    return {
        "login": account.login,
        "server": account.server,
        "currency": account.currency,
        "balance": account.balance,
        "equity": account.equity,
        "trade_mode": mode,
        "mode_name": TRADE_MODE_NAMES.get(mode, f"UNKNOWN({mode})"),
    }


def ensure_demo():
    """Confirm the terminal is connected to a DEMO account.

    Returns (ok: bool, message: str). Any non-demo mode, or an unreachable
    terminal, returns (False, reason).
    """
    summary = account_summary()
    if summary is None:
        return False, "MetaTrader 5 terminal not reachable"
    if summary["trade_mode"] != TRADE_MODE_DEMO:
        return False, (f"account {summary['login']} is "
                       f"{summary['mode_name']}, not DEMO")
    return True, f"demo account {summary['login']} @ {summary['server']}"


def _resolve_symbol(mt5):
    """Find the broker's gold symbol, or None."""
    import bars
    symbol = bars.resolve_symbol(mt5)
    if symbol is None:
        return None
    if not mt5.symbol_select(symbol, True):
        return None
    return symbol


def market_prices():
    """Current gold tick as {bid, ask, mid, digits, symbol}, or None.

    Read-only companion to send_order, so callers that need the live market
    (e.g. the Telegram executor's absurd-entry check) do not have to reach
    into the MetaTrader5 module themselves.
    """
    mt5, ok, _msg = _ensure_initialised()
    if not ok:
        return None
    symbol = _resolve_symbol(mt5)
    if symbol is None:
        return None
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None
    info = mt5.symbol_info(symbol)
    bid = float(tick.bid)
    ask = float(tick.ask)
    return {
        "symbol": symbol,
        "bid": bid,
        "ask": ask,
        "mid": (bid + ask) / 2.0,
        "digits": info.digits if info is not None else 2,
    }


def send_order(direction, size, sl=None, tp=None):
    """Place a market order on the DEMO account. Never raises.

    `direction` is "LONG" or "SHORT"; `size` is a lot volume (from the
    ledger's tier table). Returns a dict {ok, ...} describing what happened.

    `sl` and `tp` are optional absolute price levels. When None they are
    omitted from the request entirely, so the existing callers that pass
    only (direction, size) are unaffected; when given they ride along as the
    broker's own stop/target on the filled position.

    Re-checks trade_mode == DEMO immediately before order_send, so a
    terminal that switched accounts between the guard chain and this call
    cannot slip a live order through.
    """
    direction = (direction or "").upper()
    if direction not in ("LONG", "SHORT"):
        return {"ok": False, "reason": f"invalid direction {direction!r}"}

    mt5, ok, message = _ensure_initialised()
    if not ok:
        return {"ok": False, "reason": message}

    account = mt5.account_info()
    if account is None:
        return {"ok": False, "reason": "no account logged in"}
    if account.trade_mode != TRADE_MODE_DEMO:
        return {"ok": False,
                "reason": f"refused: account is "
                          f"{TRADE_MODE_NAMES.get(account.trade_mode)}"}

    symbol = _resolve_symbol(mt5)
    if symbol is None:
        return {"ok": False, "reason": "no gold symbol found"}

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return {"ok": False, "reason": f"no tick for {symbol}"}

    order_type = (mt5.ORDER_TYPE_BUY if direction == "LONG"
                  else mt5.ORDER_TYPE_SELL)
    price = tick.ask if direction == "LONG" else tick.bid

    info = mt5.symbol_info(symbol)
    digits = info.digits if info is not None else 2
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(size),
        "type": order_type,
        "price": float(price),
        "deviation": DEVIATION,
        "magic": 20261009,
        "comment": "forexorb phase6",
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
        return {"ok": False, "reason": f"order_send returned None ({code}, {msg!r})"}

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"ok": False,
                "reason": f"retcode {result.retcode}",
                "retcode": result.retcode}

    return {
        "ok": True,
        "symbol": symbol,
        "direction": direction,
        "volume": float(size),
        "price": float(result.price if result.price else price),
        "order_id": result.order,
        "ts": int(time.time()),
        "digits": digits,
    }


def shutdown():
    """Close the terminal connection. Safe to call more than once."""
    global _initialised
    mt5 = _mt5()
    if mt5 is not None and _initialised:
        try:
            mt5.shutdown()
        except Exception:  # noqa: BLE001 - shutdown must never raise
            pass
    _initialised = False
