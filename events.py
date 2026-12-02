"""Macro calendar + DXY/10Y context for gold.

Supplies the news strip and the chat context line. One fetch cycle
(refresh_if_stale) pulls the next week of US macro events and the latest
DXY / 10-year yield quotes, then caches them in memory; the SQLite news
table is the durable fallback when the network is down.

Provider chain for the calendar, first success wins:

    biquote  -> Finnhub -> (cached news table) -> empty

biquote is asked first because it needs no key and is the branch that
answers on this install. Finnhub needs FINNHUB_API_KEY and returns 403
here whatever the key holds, so it is the fallback: it only earns a
request when biquote is absent, empty or failing. A failed provider is
skipped with one warning and the chain continues; a key-less install is
not an error while some keyless provider can still answer.

The context line injected into the chat is built from that cache, so the
send path never blocks on the network:

    Next: CPI in 2h14m (high). DXY 104.2 down, 10Y 4.18% down.

DXY/10Y come from yfinance (DX-Y.NYB, ^TNX) with a Finnhub quote fallback;
bars.py is not used because it is hardwired to GC=F.

Run network calls off the GUI thread; refresh_if_stale never raises.
"""

import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

import config
import store

load_dotenv()  # FINNHUB_API_KEY / DEEPSEEK_API_KEY live in .env only

FETCH_INTERVAL_MIN = 30

# Calendar event names that matter for gold. Matched case-insensitively on
# word boundaries (see _gold_relevant), so "Nonfarm Payrolls" hits
# "Nonfarm" but "Federal Budget Balance" no longer hits "Fed".
GOLD_RELEVANT = {"CPI", "NFP", "Nonfarm", "FOMC", "Fed", "PCE", "GDP",
                 "PPI", "Unemployment"}

CALENDAR_URL = "https://finnhub.io/api/v1/calendar/economic"
QUOTE_URL = "https://finnhub.io/api/v1/quote"
REQUEST_TIMEOUT = 20

# How far ahead the calendar is fetched. This is deliberately wider than the
# guard's 30-minute blackout: most days have no gold-relevant event within
# 24h, so a 24h fetch would come back empty and leave calendar_available()
# unevaluable, failing guard #4 closed even though the calendar was working.
# A week of lookahead means availability tracks "we have a fresh calendar",
# while high_impact_within() still only blocks on the events actually near.
CALENDAR_WINDOW_HOURS = 24 * 7

# biquote REST client (optional dependency). Base URL is overridable for
# tests only; never points anywhere but the public API otherwise.
BIQUOTE_BASE_URL = "https://biquote.io"
# biquote's default page size is 200 and it silently truncates a window to
# that. A 45-day US query came back with exactly 200 rows and NFP missing;
# the same query at 1000 returned 438 rows including Nonfarm Payrolls. Any
# request that can cut off an important event must ask for a large page.
BIQUOTE_LIMIT = 1000

_calendar_events = []      # [{ts, event, importance, actual, forecast}]
_dxy = None                # {"value": float, "dir": "up"|"down"|"flat"}
_teny = None               # same shape, value in percent
_last_calendar_fetch = 0.0
# Epoch seconds of the last refresh that produced at least one parsed event.
# 0.0 means no calendar data has ever been obtained this process. Used by
# calendar_available() so guard #4 can fail closed instead of silently
# passing on an empty cache.
_last_good_calendar_at = 0.0
_loaded_from_db = False

_IMPACT_WORDS = {3: "high", 2: "medium", 1: "low"}
_IMPACT_NUMBERS = {"high": 3, "medium": 2, "med": 2, "low": 1}


def _log(msg):
    print(f"[events] {msg}")


_warned = set()


def _log_once(msg):
    """Repeat-suppressing warning for a provider that fails identically.

    The Finnhub calendar answers HTTP 403 on this install whatever the key
    is, every call, forever. One line per distinct message keeps it visible
    without filling the console the desk runs in.
    """
    if msg in _warned:
        return
    _warned.add(msg)
    _log(msg)


def _gold_relevant(name):
    """True if `name` contains a GOLD_RELEVANT keyword as a whole word.

    Word boundaries, not substrings: the earlier substring test let
    "Federal Budget Balance" through on the keyword "Fed", and biquote's
    catalogue names many such non-events. "(?!\\w)" is used instead of \\b
    so a trailing plural/suffix ("Feds") still fails while an acronym
    followed by a digit or space matches.
    """
    if not name:
        return False
    for keyword in GOLD_RELEVANT:
        if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", name, re.I):
            return True
    return False


def fetch_calendar():
    """US gold-relevant macro events over the fetch window, soonest first.

    Raises on missing key or HTTP error; callers decide how to fall back.
    Never logs the key or the full request URL.
    """
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        raise RuntimeError("FINNHUB_API_KEY not set")

    now = datetime.now(timezone.utc)
    window_end = now + timedelta(hours=CALENDAR_WINDOW_HOURS)
    resp = requests.get(
        CALENDAR_URL,
        params={
            "from": now.strftime("%Y-%m-%d"),
            "to": window_end.strftime("%Y-%m-%d"),
            "token": key,
        },
        timeout=REQUEST_TIMEOUT,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"calendar HTTP {resp.status_code}")

    out = []
    for row in (resp.json().get("economicCalendar") or []):
        if row.get("country") != "US":
            continue
        name = str(row.get("event") or "")
        if not _gold_relevant(name):
            continue
        raw_time = row.get("time")
        if not raw_time:
            continue
        try:
            ts = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
        except ValueError:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if not (now <= ts <= window_end):
            continue
        impact_raw = str(row.get("impact") or "").lower()
        out.append({
            "ts": ts,
            "event": name,
            "importance": _IMPACT_NUMBERS.get(impact_raw, 2),
            "actual": str(row.get("actual")) if row.get("actual") else None,
            "forecast": (str(row.get("estimate"))
                         if row.get("estimate") else None),
        })
    out.sort(key=lambda e: e["ts"])
    return out


def _biquote_client():
    """A Biquote client, or None when the optional package is absent.

    Imported lazily so a missing biquote is a skipped provider, not an
    import-time crash for the whole module.
    """
    try:
        from biquote import Biquote
    except ImportError:
        return None
    try:
        return Biquote(base_url=BIQUOTE_BASE_URL, timeout=REQUEST_TIMEOUT)
    except Exception:  # noqa: BLE001 - a bad client is just no provider
        return None


def fetch_calendar_biquote():
    """US gold-relevant events over the fetch window from biquote, soonest.

    Raises on any failure (missing package, HTTP error, bad payload) so
    refresh_if_stale can move on to the next provider. No key is involved,
    so there is nothing to redact from the URL.

    Event dicts are the same 5-key shape the Finnhub branch returns, with
    `ts` a tz-aware UTC datetime and `importance` the internal 1/2/3 int.
    """
    client = _biquote_client()
    if client is None:
        raise RuntimeError("biquote not installed")

    now = datetime.now(timezone.utc)
    window_end = now + timedelta(hours=CALENDAR_WINDOW_HOURS)
    # No `importance` filter: the API takes a single value, not a list
    # ("high,medium,low" is a 400), and filtering at the API would leave
    # each response to compete against the 200-row page cap separately.
    # One unfiltered page is cheaper and loses nothing - _gold_relevant
    # below is the filter, applied client-side.
    rows = client.calendar(
        countries="US",
        limit=BIQUOTE_LIMIT,
        **{"from": now.strftime("%Y-%m-%d"),
           "to": window_end.strftime("%Y-%m-%d")},
    )
    if not isinstance(rows, list):
        raise RuntimeError("biquote calendar: unexpected payload")

    out = []
    for row in rows:
        if row.get("countryCode") != "US":
            continue
        name = str(row.get("name") or "")
        if not _gold_relevant(name):
            continue
        raw_time = row.get("time")
        if not raw_time:
            continue
        try:
            # biquote returns "2026-10-08T12:30:00Z"; fromisoformat rejects
            # the bare Z before Python 3.11's leniency, so normalise it.
            ts = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
        except ValueError:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if not (now <= ts <= window_end):
            continue
        impact = str(row.get("importance") or "").lower()
        actual = row.get("actual")
        forecast = row.get("forecast")
        out.append({
            "ts": ts,
            "event": name,
            "importance": _IMPACT_NUMBERS.get(impact, 2),
            # biquote yields native numbers; the Finnhub branch yields
            # strings. Coerce to str so both providers produce one shape.
            "actual": None if actual is None else str(actual),
            "forecast": None if forecast is None else str(forecast),
        })
    out.sort(key=lambda e: e["ts"])
    return out


def fetch_calendar_any():
    """First provider in the chain to return a non-empty list wins.

    Tries the keyless biquote first, then the keyed Finnhub, so a working
    biquote costs no Finnhub request at all. Returns [] when every
    provider is unavailable (no package + no key) or returns nothing - the
    caller treats that as "keep the cache" rather than an error. Never
    raises; one warning per failing provider.
    """
    providers = (("biquote", fetch_calendar_biquote),
                 ("finnhub", fetch_calendar))
    for label, fetch in providers:
        try:
            events = fetch()
        except Exception as exc:  # noqa: BLE001 - try the next provider
            _log_once(f"{label} calendar unavailable: {exc}")
            continue
        if events:
            return events
        _log_once(f"{label} calendar returned no events")
    return []


def _fetch_quote(yf_symbol, scale=1.0):
    """Latest value + direction from yfinance. None on any failure."""
    try:
        import yfinance as yf
        hist = yf.Ticker(yf_symbol).history(period="5d", interval="1h")
        if hist is None or len(hist) < 2:
            return None
        closes = hist["Close"].dropna()
        if len(closes) < 2:
            return None
        value = float(closes.iloc[-1]) * scale
        prev = float(closes.iloc[-2]) * scale
        eps = max(abs(value) * 1e-4, 1e-6)
        direction = ("up" if value > prev + eps
                     else "down" if value < prev - eps else "flat")
        return {"value": value, "dir": direction}
    except Exception:  # noqa: BLE001 - quotes are best-effort context
        return None


def _fetch_quote_finnhub(symbol):
    """Fallback quote from Finnhub. None on missing key or any failure."""
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        return None
    try:
        resp = requests.get(
            QUOTE_URL,
            params={"symbol": symbol, "token": key},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        current, prev_close = data.get("c"), data.get("pc")
        if not current or not prev_close:
            return None
        value = float(current)
        eps = max(abs(value) * 1e-4, 1e-6)
        direction = ("up" if value > float(prev_close) + eps
                     else "down" if value < float(prev_close) - eps
                     else "flat")
        return {"value": value, "dir": direction}
    except Exception:  # noqa: BLE001
        return None


def fetch_dxy():
    """Latest US Dollar Index. yfinance first, Finnhub fallback."""
    return _fetch_quote("DX-Y.NYB") or _fetch_quote_finnhub("DXY")


def fetch_10y():
    """Latest 10-year Treasury yield in percent. ^TNX is already in percent."""
    return _fetch_quote("^TNX") or _fetch_quote_finnhub("^TNX")


def refresh_if_stale():
    """Refresh the cache when the last fetch is older than the interval.

    Returns True when a fetch ran, False when the call was inside the window.

    Never raises. The calendar is fetched through fetch_calendar_any(),
    which walks the provider chain (biquote -> Finnhub) and needs no
    particular key: on this install the keyless biquote answers and
    populates the cache, so the unentitled Finnhub branch is not called.

    When every provider comes back empty the in-memory cache is replaced
    with the last rows saved in the news table; if that is empty too, the
    calendar half of the context line stays blank until a fetch succeeds.
    `_last_good_calendar_at` is stamped on ANY non-empty result, whichever
    provider produced it, so calendar_available() does not depend on one
    vendor.
    """
    global _calendar_events, _dxy, _teny, _last_calendar_fetch
    global _last_good_calendar_at

    now = time.time()
    # The interval is the whole reason this function exists, and it is read
    # here, not only written. The desk calls it on a 5-minute timer: ungated,
    # every one of those calls paid for a doomed Finnhub request and printed
    # its warning. Stamping before fetching also keeps a slow or failing
    # provider from being retried on every call within the window.
    if now - _last_calendar_fetch < FETCH_INTERVAL_MIN * 60:
        return False
    _last_calendar_fetch = now

    events = fetch_calendar_any()
    if events:
        _calendar_events = events
        _save_calendar(events)
        _last_good_calendar_at = now
    else:
        _calendar_events = _load_cached()

    _dxy = fetch_dxy()
    _teny = fetch_10y()
    return True


def calendar_available():
    """True only if a recent refresh produced at least one parsed event.

    Guard #4's fail-closed check. Provider-agnostic: it does not care which
    provider answered (Finnhub, biquote, either), only that some non-empty
    result landed recently. Returns False when no fetch has ever succeeded,
    when every provider was unavailable (no key AND no keyless provider),
    or when the last good fetch is older than FETCH_INTERVAL_MIN * 2
    minutes. An empty or stale calendar means the guard cannot be
    evaluated, and an unevaluable guard must not wave trades through.
    """
    if _last_good_calendar_at <= 0.0:
        return False
    age = time.time() - _last_good_calendar_at
    return age <= FETCH_INTERVAL_MIN * 2 * 60


def _save_calendar(events):
    """Persist fetched events so a later offline run still has context."""
    try:
        now = int(time.time())
        rows = [(int(e["ts"].timestamp()), e["event"], e["importance"],
                 e["actual"], e["forecast"], None) for e in events]
        with store.connect() as conn:
            store.upsert_news(conn, rows)
    except Exception:  # noqa: BLE001 - the DB must never break refresh
        pass


def _load_cached():
    """Gold-relevant events still in the future from the news table."""
    try:
        now = int(time.time())
        with store.connect() as conn:
            cur = conn.execute(
                "SELECT ts, event, importance, actual, forecast"
                " FROM news WHERE ts >= ? AND importance >= 2"
                " ORDER BY ts ASC",
                (now,),
            )
            return [
                {"ts": datetime.fromtimestamp(r["ts"], timezone.utc),
                 "event": r["event"], "importance": r["importance"],
                 "actual": r["actual"], "forecast": r["forecast"]}
                for r in cur.fetchall()
            ]
    except Exception:  # noqa: BLE001
        return []


def _fmt_countdown(seconds):
    minutes = max(0, int(seconds // 60))
    if minutes >= 60:
        return f"{minutes // 60}h{minutes % 60:02d}m"
    return f"{minutes}m"


def context_line():
    """One-line context for the chat/system strip. Pure: never networks."""
    global _loaded_from_db
    if not _calendar_events and not _loaded_from_db:
        # Prime from the DB once so the first send after startup already
        # has context even before the GUI timer's first refresh lands.
        _loaded_from_db = True
        _calendar_events.extend(_load_cached())

    parts = []
    now = datetime.now(timezone.utc)
    upcoming = [e for e in _calendar_events if e["ts"] >= now]
    if upcoming:
        nxt = min(upcoming, key=lambda e: e["ts"])
        parts.append(
            f"Next: {nxt['event']} in "
            f"{_fmt_countdown((nxt['ts'] - now).total_seconds())} "
            f"({_IMPACT_WORDS.get(nxt['importance'], 'medium')})"
        )
    if _dxy:
        parts.append(f"DXY {_dxy['value']:.1f} {_dxy['dir']}")
    if _teny:
        parts.append(f"10Y {_teny['value']:.2f}% {_teny['dir']}")
    return ". ".join(parts) + ("." if parts else "")


def high_impact_within(minutes, now=None):
    """Nearest importance-3 event within `minutes` from now, or None.

    Pure: reads the in-memory cache (primed from the news table on first
    call), never networks. Returns {ts, event, minutes} when a high-impact
    event is imminent, else None.

    CAUTION: an empty calendar (no key, or a provider that returned nothing)
    yields None here, which callers treat as "no known event" and therefore
    do NOT block on. Guard #4 means "no *known* high-impact event"; it cannot
    protect against a calendar that was never received.
    """
    global _loaded_from_db
    if not _calendar_events and not _loaded_from_db:
        _loaded_from_db = True
        _calendar_events.extend(_load_cached())

    now = now or datetime.now(timezone.utc)
    horizon = now + timedelta(minutes=int(minutes))
    soon = [e for e in _calendar_events
            if e.get("importance", 0) >= 3 and now <= e["ts"] <= horizon]
    if not soon:
        return None
    nxt = min(soon, key=lambda e: e["ts"])
    return {
        "ts": nxt["ts"],
        "event": nxt["event"],
        "minutes": (nxt["ts"] - now).total_seconds() / 60.0,
    }
