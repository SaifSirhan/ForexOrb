"""Bar fetching for ForexOrb: MT5 first, yfinance fallback, SQLite in front.

Every consumer (chart, alerter, backtest, auto-scan) reads bars through
fetch(). The returned frame keeps the contract chart.fetch_candles already
guarantees, so swapping the source underneath changes nothing downstream:

  - a tz-aware UTC DatetimeIndex
  - columns Open / High / Low / Close
  - rows with a NaN Close dropped
  - sorted ascending by time

MT5 is preferred because it is the same instrument the demo account trades.
yfinance (GC=F futures) is the fallback and a *different* instrument: spot
XAUUSD and GC=F differ by a basis of roughly $5-15 and their bars do not
align. Do not mix them inside one strategy comparison.

Peers are fetched from yfinance directly under their own tickers; only spot
gold is remapped, because yfinance has no reliable XAUUSD=X series. The
registry in config.py owns that mapping, so this module no longer hardcodes
GC=F.

  frames = fetch("XAUUSD", "15m", 500)
"""

import time as _time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

import config
import store

# Timeframe definitions live in config.TIMEFRAMES. This module used to keep
# its own copy (TIMEFRAMES, MAX_PERIOD, DEFAULT_TIMEFRAME) and chart.py kept
# a third, with two different defaults; the registry removed the disagreement.
# The MT5 constant is resolved by name through config.mt5_const_name so
# importing this module still does not require MetaTrader5 to be installed.

# Cached per-process so we probe the broker offset once, not per call.
_broker_offset = None


class BarSourceError(RuntimeError):
    """Both MT5 and yfinance failed to produce bars."""


def _mt5():
    """Import MetaTrader5 lazily, or return None if unavailable."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return None
    return mt5


def mt5_available():
    """True if the MetaTrader5 package imports and a terminal answers."""
    mt5 = _mt5()
    if mt5 is None:
        return False
    if not mt5.initialize():
        return False
    return True


def resolve_symbol(mt5, preferred=None):
    """Find the broker's gold symbol name.

    Brokers decorate symbol names (XAUUSD, XAUUSD.m, XAUUSDm, GOLD, ...), so
    the name cannot be hardcoded. Preference order: an exact match on
    `preferred`, then any visible symbol whose name starts with XAU, then one
    containing GOLD. Returns None when nothing matches.
    """
    if preferred:
        info = mt5.symbol_info(preferred)
        if info is not None:
            return preferred

    symbols = mt5.symbols_get()
    if not symbols:
        return None

    names = [s.name for s in symbols]
    for pattern in ("XAU", "GOLD"):
        for name in names:
            if name.upper().startswith(pattern):
                return name
    for name in names:
        if "GOLD" in name.upper():
            return name
    return None


def probe_broker_offset(mt5, timeframe="H1"):
    """Measure the broker server's UTC offset in seconds, from live data.

    MT5 timestamps bars in the *server* timezone (commonly UTC+2/+3, and it
    shifts with DST), but reports the latest bar's time as if it were UTC.
    Hardcoding +2 or +3 silently misaligns every bar by an hour or two.

    The robust trick: the newest bar's open time is at most one bar-length
    old. Compare the reported server clock against the true UTC clock and
    snap the difference to the nearest whole hour. That yields the offset
    without trusting a timezone string.
    """
    global _broker_offset
    if _broker_offset is not None:
        return _broker_offset

    tf_const = getattr(mt5, f"TIMEFRAME_{timeframe}", mt5.TIMEFRAME_H1)
    rates = mt5.copy_rates_from_pos(resolve_symbol(mt5) or "XAUUSD",
                                    tf_const, 0, 1)
    if rates is None or len(rates) == 0:
        _broker_offset = 0
        return _broker_offset

    server_now = int(rates[0]["time"])
    utc_now = int(_time.time())
    # Snap to the nearest whole hour: sub-hour skew is feed latency, not tz.
    hours = round((server_now - utc_now) / 3600.0)
    _broker_offset = int(hours * 3600)
    return _broker_offset


def _fetch_mt5(symbol, tf, n):
    """Fetch `n` bars from MT5 as a UTC-indexed OHLC frame, or None."""
    mt5 = _mt5()
    if mt5 is None or not mt5.initialize():
        return None

    try:
        tf_const = getattr(mt5, config.mt5_const_name(tf))
    except (AttributeError, config.UnknownTimeframe):
        return None

    resolved = resolve_symbol(mt5, preferred=symbol)
    if resolved is None:
        return None
    if not mt5.symbol_select(resolved, True):
        return None

    rates = mt5.copy_rates_from_pos(resolved, tf_const, 0, int(n))
    if rates is None or len(rates) == 0:
        return None

    offset = probe_broker_offset(mt5)
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"] - offset, unit="s", utc=True)
    df = df.set_index("time").rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close",
        "tick_volume": "Volume",
    })
    if tf == "4h":
        df = _resample_4h(df)
    # `resolved` is the broker's own name for the instrument, which is not
    # always the name the caller asked for (XAUUSD.m, GOLD, ...).
    return _normalise(df[["Open", "High", "Low", "Close", "Volume"]]), resolved


def _fetch_yfinance(symbol, tf, n, period=None):
    """Fetch `symbol` from yfinance, resolved through the registry.

    Returns (frame, ticker_that_supplied_it). Raises UnknownInstrument for a
    name the registry does not know, rather than fetching something else.
    """
    interval, default_period = config.yf_args(tf)
    # Resolve through the registry rather than hardcoding one ticker. Asking
    # for a peer used to silently fetch the target instrument and file the
    # rows under the peer's name, which is worse than failing: the archive
    # looked healthy and every cross-asset feature would have been garbage.
    # A spot XAUUSD request resolves to GC=F and is stored under GC=F.
    yf_symbol = config.yf_symbol(symbol)

    df = yf.Ticker(yf_symbol).history(period=period or default_period,
                                      interval=interval, auto_adjust=False)
    if df is None or df.empty:
        return None

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "time"

    if tf == "4h":
        df = _resample_4h(df)
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume")
            if c in df.columns]
    # yf_symbol, not the requested symbol: a caller asking for XAUUSD must
    # not have GC=F futures rows filed under XAUUSD. Spot and futures
    # differ by a basis of several dollars and their bars do not align.
    return _normalise(df[keep]), yf_symbol


def _resample_4h(df):
    """Aggregate 1h candles into 4h bars, labelled at the window open."""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    out = df.resample("4h", label="left", closed="left").agg(agg)
    return out.dropna(subset=["Close"])


def _normalise(df):
    """Apply the shared frame contract: UTC index, OHLC, no NaN closes."""
    if df is None or df.empty:
        return None

    df = df.copy()
    df = df[df["Close"].notna()]
    if df.empty:
        return None
    df = df.sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "time"
    return df


def fetch(symbol="XAUUSD", tf=None, n=500, prefer="mt5",
          persist=True, period=None):
    """Return bars for (symbol, tf) as a UTC-indexed OHLC frame.

    Tries MT5 first (unless prefer="yfinance"), then yfinance. Rows are
    upserted into SQLite when `persist` is set. Raises BarSourceError only
    when both sources come back empty.

    `tf` defaults to config.DEFAULT_TIMEFRAME. `period` overrides the
    yfinance lookback window (see config.yf_max_period); `n` is the
    equivalent request for MT5. Ask for both when the caller needs history
    rather than a chart.

    Rows are stored under the instrument that actually supplied them (the
    broker's own symbol name, or GC=F for the yfinance fallback), so spot
    and futures history can never be merged into one series.

    Set prefer="yfinance" to force the futures feed, or "auto" to fall back
    silently. Network calls block: run off the GUI thread.
    """
    tf = tf or config.DEFAULT_TIMEFRAME
    df, instrument = None, symbol
    if prefer == "mt5":
        try:
            got = _fetch_mt5(symbol, tf, n)
        except Exception:  # noqa: BLE001 - fall through to the fallback
            got = None
        if got is not None:
            df, instrument = got

    if df is None:
        try:
            got = _fetch_yfinance(symbol, tf, n, period=period)
        except Exception as exc:  # noqa: BLE001
            raise BarSourceError(
                f"MT5 and yfinance both failed for {symbol} {tf}: {exc}"
            ) from exc
        if got is not None:
            df, instrument = got

    if df is None:
        raise BarSourceError(f"no bars for {symbol} {tf} from any source")

    if persist:
        _persist(instrument, tf, df)
    return df


def _persist(symbol, tf, df):
    """Upsert a frame into the bars table. Failures are non-fatal."""
    try:
        rows = [
            (int(ts.timestamp()), r.Open, r.High, r.Low, r.Close,
             getattr(r, "Volume", 0.0))
            for ts, r in df.iterrows()
        ]
        with store.connect() as conn:
            store.upsert_bars(conn, symbol, tf, rows)
    except Exception:  # noqa: BLE001 - the DB must never break a fetch
        pass
