"""Append-only bar archive (ARCHITECTURE.md section 6).

Why this exists: yfinance's intraday lookback is capped (60 days of 15m, 730
of 1h), so history cannot be recovered later by asking harder. The bars table
stopped growing on 2026-10-08 while the feed was live the whole time - the
loop was absent, not the data. Stage 2 starts collecting immediately because
every day not collected is a day no future stage can buy back.

Reads last_ts per (symbol, tf), asks for no more than the gap, and upserts.
The frame contract from bars.py is preserved untouched, and rows are filed
under the instrument that supplied them so spot gold and GC=F futures can
never merge into one series across their $5-15 basis.
"""

import math
from datetime import datetime, timezone

import bars
import config
import store
from marketdata import schedule

# Extra days requested beyond the measured gap, so a bar that closed seconds
# ago and any provider-side rounding cannot leave a one-bar hole.
_BUFFER_DAYS = 2


def gap_days(last_ts, now):
    """Whole days between the newest stored bar and `now`."""
    if last_ts is None:
        return None
    newest = datetime.fromtimestamp(int(last_ts), timezone.utc)
    return max(0.0, (now - newest).total_seconds() / 86400.0)


def request_period(tf, last_ts, now):
    """Smallest yfinance period that reaches the gap, never past the cap.

    Daily bars take "max": history is cheap and the cap is not a concern.
    """
    if tf == "1D":
        return "max"

    cap = config.yf_max_period(tf)
    if last_ts is None:
        return cap

    needed = int(math.ceil(gap_days(last_ts, now) + _BUFFER_DAYS))
    if cap.endswith("d"):
        return f"{min(max(needed, 2), int(cap[:-1]))}d"
    if cap.endswith("mo"):
        return f"{min(max(int(needed / 30), 1), int(cap[:-2]))}mo"
    return cap          # "max"


def sync(symbol=None, tf=None, conn=None, now=None, fetch=None):
    """Bring (symbol, tf) up to date. Never raises.

    `fetch` defaults to bars.fetch and takes the same kwargs, which is what
    lets the tests exercise the whole path without a network. A failure is
    reported in the returned dict because this runs unattended, and a
    traceback in a scheduled task is indistinguishable from no task at all.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or config.DEFAULT_TIMEFRAME
    now = now or datetime.now(timezone.utc)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()

    out = {"symbol": symbol, "tf": tf, "n_before": 0, "n_after": 0,
           "added": 0, "last_ts": None, "gap_days": None,
           "lost_days": 0.0, "skipped": None, "error": None}
    try:
        try:
            config.instrument(symbol)
        except config.UnknownInstrument as exc:
            out["skipped"] = "unregistered instrument"
            out["error"] = str(exc)
            return out

        span = store.bar_span(conn, symbol, tf)
        out["n_before"] = span["n"]
        out["last_ts"] = span["last_ts"]
        out["gap_days"] = gap_days(span["last_ts"], now)

        period = request_period(tf, span["last_ts"], now)
        cap = config.yf_max_period(tf)
        cap_days = int(cap[:-1]) if cap.endswith("d") else None
        if cap_days is not None and out["gap_days"] is not None:
            # Everything older than the cap is unreachable now. Report the
            # size of the hole rather than letting it look like a full series.
            out["lost_days"] = round(max(0.0, out["gap_days"] - cap_days), 1)

        fetcher = fetch or bars.fetch
        try:
            df = fetcher(symbol=symbol, tf=tf, n=_count(tf, period),
                         prefer="yfinance", period=period,
                         persist=False)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            out["error"] = f"{type(exc).__name__}: {exc}"
            return out

        if df is None or not len(df):
            out["skipped"] = "no rows returned"
            return out

        rows = [
            (int(ts.timestamp()), r.Open, r.High, r.Low, r.Close,
             getattr(r, "Volume", 0.0))
            for ts, r in df.iterrows()
        ]
        store.upsert_bars(conn, symbol, tf, rows)
        after = store.bar_span(conn, symbol, tf)
        # Counted from the row span, not from upsert_bars' return value: that
        # returns how many rows were submitted (store.py:234), so an
        # overlapping re-run would report a full "added" every time and the
        # archive would look like it was growing when it was rewriting.
        out["added"] = after["n"] - span["n"]
        out["n_after"] = after["n"]
        out["last_ts"] = after["last_ts"]
        return out
    finally:
        if own_conn:
            conn.close()


def _count(tf, period):
    """Bar count to request from MT5 for the same window.

    Kept as a helper rather than a constant: archive runs are yfinance-only
    today (MT5's initialize() fails auth), but the n argument must stay
    coherent with `period` for when MT5 works, or the first MT5-backed run
    silently pulls a chart-sized window and reports a gap as filled.
    """
    minutes = config.tf_minutes(tf)
    if period == "max":
        return 5000
    if period.endswith("mo"):
        days = int(period[:-2]) * 30
    elif period.endswith("d"):
        days = int(period[:-1])
    else:                                   # "5d" style or weekly forms
        days = 5
    # Trading hours are ~23 of 24; the extra bar of slack costs nothing.
    return int(days * 23 * 60 / minutes) + 1


def sync_all(tfs=None, symbols=None, conn=None, now=None, fetch=None):
    """Sync every (instrument, tf) pair. Returns one dict per pair.

    Peers are included on purpose: their history is just as time-gated as the
    target's and archiving them now costs nothing, while a cross-asset feature
    built in stage 5 cannot be backfilled later.
    """
    now = now or datetime.now(timezone.utc)
    tfs = tfs or [config.DEFAULT_TIMEFRAME]
    symbols = symbols or (config.TARGETS + config.PEERS)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()
    try:
        return [sync(symbol=s, tf=tf, conn=conn, now=now, fetch=fetch)
                for tf in tfs for s in symbols]
    finally:
        if own_conn:
            conn.close()


# Bars we tolerate missing before calling the archive dead. One late bar is
# provider latency; two means nothing is driving the fetch, which is exactly
# how the project sat on 54-day-old data with a healthy feed.
_STALENESS_MULTIPLIER = 2


def staleness(symbol=None, tf=None, conn=None, now=None):
    """How far behind the newest bar is, measured from when the market last owed us one.

    The anchor is what makes this usable rather than decorative. Against the
    wall clock, every weekend and every 21:00 rollover reads DEGRADED, and a
    gate that cries on Saturday is a gate that gets switched off.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or config.DEFAULT_TIMEFRAME
    now = now or datetime.now(timezone.utc)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()
    try:
        span = store.bar_span(conn, symbol, tf)
    finally:
        if own_conn:
            conn.close()

    threshold = config.tf_seconds(tf) * _STALENESS_MULTIPLIER
    anchor = schedule.expected_anchor(tf, now)
    out = {"state": "EMPTY", "age_seconds": None, "threshold": threshold,
           "last_ts": span["last_ts"],
           "anchor": anchor.strftime("%Y-%m-%d %H:%M UTC"),
           "why": "no bars stored"}

    if span["last_ts"] is None:
        return out

    last_dt = datetime.fromtimestamp(int(span["last_ts"]), timezone.utc)
    age = int((anchor - last_dt).total_seconds())
    out["age_seconds"] = max(0, age)
    if age > threshold:
        out["state"] = "DEGRADED"
        out["why"] = (f"newest bar is {age / 3600:.1f} h behind the anchor; "
                      f"limit is {threshold / 3600:.1f} h")
    else:
        out["state"] = "FRESH"
        out["why"] = f"newest bar within {threshold / 3600:.1f} h"
    return out


def can_alert(symbol=None, tf=None, conn=None, now=None):
    """(ok, why). Every refusal names the age, so the log says what is wrong.

    Silence is what let 54 days of stale data look like a working system.
    """
    info = staleness(symbol=symbol, tf=tf, conn=conn, now=now)
    ok = info["state"] == "FRESH"
    return ok, f"{info['state']}: {info['why']}"
