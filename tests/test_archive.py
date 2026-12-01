"""Archive growth and gap accounting (Stage 2).

No network and no shared database: sync() takes an injected fetcher and an
injected connection, so a run on a machine with a live feed and a run in CI
exercise the same code.
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import config  # noqa: E402
import store  # noqa: E402
from marketdata import archive  # noqa: E402


def _frame(start, n, minutes=60, base=4000.0):
    """A contract-valid frame: UTC index, OHLC, no NaN closes."""
    idx = pd.date_range(start, periods=n, freq=f"{minutes}min", tz="UTC")
    px = [base + i for i in range(n)]
    return pd.DataFrame(
        {"Open": px, "High": [p + 0.5 for p in px],
         "Low": [p - 0.5 for p in px], "Close": px,
         "Volume": [1.0] * n}, index=idx)


def _db():
    """A throwaway DB with the real schema applied."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return store.connect(path), path


def _cleanup(path):
    try:
        os.remove(path)
    except OSError:
        pass


NOW = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


# -- period planning -------------------------------------------------------

def test_cold_start_asks_for_the_deepest_window():
    """The first run must take everything the provider allows, because that
    history is unreachable later: a 60-day cap does not grow backwards."""
    assert archive.request_period("15m", None, NOW) == "60d"
    assert archive.request_period("1h", None, NOW) == "730d"


def test_warm_start_asks_only_for_the_gap():
    last = int((NOW - timedelta(days=3)).timestamp())
    got = archive.request_period("1h", last, NOW)
    assert got.endswith("d")
    assert int(got[:-1]) <= 10, got       # gap + buffer, not 730


def test_period_never_exceeds_the_provider_cap():
    last = int((NOW - timedelta(days=900)).timestamp())
    assert archive.request_period("15m", last, NOW) == "60d"


def test_daily_uses_max():
    assert archive.request_period("1D", None, NOW) == "max"


# -- sync ------------------------------------------------------------------

def test_sync_writes_bars_and_reports_the_span():
    conn, path = _db()
    try:
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        assert got["error"] is None, got
        assert got["added"] == 24, got
        assert got["n_after"] == 24
        assert got["last_ts"] is not None
        span = store.bar_span(conn, "GC=F", "1h")
        assert span["n"] == 24
    finally:
        conn.close()
        _cleanup(path)


def test_sync_is_idempotent():
    """Re-running over an overlapping window must not duplicate or grow."""
    conn, path = _db()
    try:
        first = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                             fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        second = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                              fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        assert first["added"] == 24
        assert second["added"] == 0, second
        assert second["n_after"] == 24
    finally:
        conn.close()
        _cleanup(path)


def test_sync_appends_only_new_bars():
    conn, path = _db()
    try:
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        # Same tail plus 6 new bars.
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 30))
        assert got["added"] == 6, got
        assert got["n_after"] == 30
    finally:
        conn.close()
        _cleanup(path)


def test_sync_reports_unrecoverable_loss():
    """A gap wider than the provider's cap is permanently gone. Saying so is
    the difference between a hole and a mystery."""
    conn, path = _db()
    try:
        old = NOW - timedelta(days=400)
        archive.sync("GC=F", "15m", conn=conn, now=old,
                     fetch=lambda **kw: _frame(str(old.date()) + " 00:00", 4,
                                               minutes=15))
        # Rows exist, but the newest one is 400 days behind the cap's reach.
        got = archive.sync("GC=F", "15m", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 4,
                                                     minutes=15))
        assert got["gap_days"] > 380, got
        assert got["lost_days"] > 300, got
    finally:
        conn.close()
        _cleanup(path)


def test_sync_swallows_fetch_failure():
    """The archive runs unattended. A provider outage is a reported skip, not
    a traceback in a scheduled task."""
    conn, path = _db()

    def _boom(**kw):
        raise RuntimeError("yfinance is down")

    try:
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW, fetch=_boom)
        assert got["added"] == 0
        assert "yfinance is down" in got["error"], got
    finally:
        conn.close()
        _cleanup(path)


def test_sync_rejects_an_unregistered_instrument():
    conn, path = _db()
    try:
        got = archive.sync("BTCUSD", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30", 3))
        assert got["skipped"] == "unregistered instrument", got
        assert got["added"] == 0
    finally:
        conn.close()
        _cleanup(path)


# -- staleness gate --------------------------------------------------------

def test_fresh_archive_allows_alerts():
    """Bars at 06:00/07:00/08:00 against a 09:00 anchor: one bar late, inside
    the two-interval tolerance."""
    conn, path = _db()
    try:
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame("2026-12-01 06:00", 3))
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert ok, why
    finally:
        conn.close()
        _cleanup(path)


def test_two_intervals_old_degrades():
    """The threshold is deliberately 2x, not 1x: one late bar is feed latency,
    two is the loop being dead."""
    conn, path = _db()
    try:
        old = NOW - timedelta(hours=5)
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame(old.strftime("%Y-%m-%d %H:%M"), 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "DEGRADED", info
        assert info["threshold"] == 7200, info
    finally:
        conn.close()
        _cleanup(path)


def test_empty_database_degrades():
    conn, path = _db()
    try:
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "EMPTY", info
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert not ok
        assert why, "a refusal must always explain itself"
    finally:
        conn.close()
        _cleanup(path)


def test_weekend_does_not_read_as_stale():
    """The bug the anchor exists to prevent: over a Sunday, age must be
    measured from Friday's close, not from the wall clock. Without this the
    gate fires every weekend and gets switched off, which is how the original
    failure stayed invisible."""
    conn, path = _db()
    friday = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
    sunday = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    try:
        archive.sync("GC=F", "1h", conn=conn, now=friday,
                     fetch=lambda **kw: _frame("2026-12-04 17:00", 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=sunday)
        assert info["state"] == "FRESH", (
            f"weekend read as {info['state']} at age "
            f"{info['age_seconds']}s against threshold {info['threshold']}s")
    finally:
        conn.close()
        _cleanup(path)


def test_the_real_outage_shape_is_caught():
    """The recorded failure: 54 days old. The gate must name the age in the
    units a human acts on, not just say DEGRADED."""
    conn, path = _db()
    try:
        old = NOW - timedelta(days=54)
        archive.sync("GC=F", "1h", conn=conn, now=old,
                     fetch=lambda **kw: _frame((old - timedelta(hours=2))
                                               .strftime("%Y-%m-%d %H:%M"), 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "DEGRADED", info
        assert info["age_seconds"] > 53 * 86400, info
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert not ok
        # The refusal quotes the same number the dict reports, in hours.
        assert f"{info['age_seconds'] / 3600:.1f}" in why, why
    finally:
        conn.close()
        _cleanup(path)


# -- closed bars only ------------------------------------------------------

def test_sync_never_stores_a_forming_bar():
    """bars.fetch returns the still-forming candle as its last row - that is
    why forex_alert.fetch_h1 drops one row every run. An append-only archive
    cannot keep it: a partial bar is indistinguishable from a closed one to a
    reader, and if this is the last run before the feed dies, nothing ever
    corrects it. Measured 2026-12-01: the seeded 1h/4h/1D series each ended on
    a bar that had not closed yet.
    """
    conn, path = _db()
    at = datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc)
    try:
        # Bars opening 08:00, 09:00, 10:00 against a 10:30 clock: only the
        # first two have closed.
        got = archive.sync("GC=F", "1h", conn=conn, now=at,
                           fetch=lambda **kw: _frame("2026-12-01 08:00", 3))
        want = [int(datetime(2026, 12, 1, h, 0, tzinfo=timezone.utc)
                    .timestamp()) for h in (8, 9)]
        have = [r["ts"] for r in conn.execute(
            "SELECT ts FROM bars WHERE tf = '1h' ORDER BY ts").fetchall()]
        assert have == want, have
        assert got["added"] == 2, got
        assert got["n_after"] == 2, got
    finally:
        conn.close()
        _cleanup(path)


def test_daily_waits_for_the_next_session():
    """The daily label does not sit where the arithmetic assumes. Measured
    2026-12-01 04:31 UTC: the newest 1D row was stamped 2026-11-30 05:00, so
    `ts + 1 day` declared it closed 31 minutes ago - yet its low was 3613.1,
    which is the 02:00 UTC low of the session still printing. yfinance stamps
    a futures daily bar at exchange midnight and the session runs hours past
    it, so for 1D the only reliable proof of closure is that the feed has
    moved on to a later bar. Daily history is uncapped ("max"), so trailing
    by one session costs nothing that cannot be fetched back.
    """
    conn, path = _db()
    at = datetime(2026, 12, 1, 5, 30, tzinfo=timezone.utc)
    try:
        # Two daily bars, 11-29 and 11-30, against a 11-30 + 24 h clock: the
        # arithmetic rule would accept both. 11-30 is the forming session.
        got = archive.sync("GC=F", "1D", conn=conn, now=at,
                           fetch=lambda **kw: _frame("2026-11-29", 2,
                                                     minutes=1440))
        have = [r["ts"] for r in conn.execute(
            "SELECT ts FROM bars WHERE tf = '1D' ORDER BY ts").fetchall()]
        assert have == [int(datetime(2026, 11, 29, tzinfo=timezone.utc)
                            .timestamp())], have
        assert got["added"] == 1, got
    finally:
        conn.close()
        _cleanup(path)


def test_sync_reports_when_nothing_has_closed():
    """A short timeframe fetched seconds after a bar opens has no closed bar
    to offer. That is a skip, not an error and not a silent zero."""
    conn, path = _db()
    at = datetime(2026, 12, 1, 10, 0, 30, tzinfo=timezone.utc)
    try:
        got = archive.sync("GC=F", "1h", conn=conn, now=at,
                           fetch=lambda **kw: _frame("2026-12-01 10:00", 1))
        assert got["added"] == 0, got
        assert got["skipped"] == "no closed bars in window", got
        assert got["error"] is None, got
    finally:
        conn.close()
        _cleanup(path)


def test_spot_label_files_rows_under_the_feed_that_supplied_them():
    """XAUUSD has no reliable yfinance feed: the registry serves it from GC=F.
    Writing those rows under the XAUUSD key would mint a second gold series
    that is byte-identical to GC=F and reads like spot, so a stage-5 basis
    feature would find a $0 basis where the real one is $5-15. config.feeds()
    exists for the same reason in the alerter."""
    conn, path = _db()
    try:
        got = archive.sync("XAUUSD", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        assert got["symbol"] == "GC=F", got
        assert store.bar_span(conn, "XAUUSD", "1h")["n"] == 0
        assert store.bar_span(conn, "GC=F", "1h")["n"] == 24
    finally:
        conn.close()
        _cleanup(path)


def test_sync_all_fetches_each_market_once():
    """Targets are resolved to feeds, not labels: GC=F and XAUUSD are one
    market, and two series for one feed is the duplication the registry
    exists to prevent. Peers are all distinct tickers."""
    conn, path = _db()
    seen = []

    def _spy(**kw):
        seen.append((kw["symbol"], kw["tf"]))
        return _frame("2026-11-30 00:00", 3)

    want = {(feed, "1h") for feed in config.feeds() + config.PEERS}
    try:
        rows = archive.sync_all(tfs=["1h"], conn=conn, now=NOW, fetch=_spy)
        assert set(seen) == want, (set(seen) ^ want)
        assert len(rows) == len(seen)
    finally:
        conn.close()
        _cleanup(path)


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"[PASS] {name}", flush=True)

    print(f"\n{passed}/{len(tests)} passed", flush=True)
    if failed:
        print("failures:", flush=True)
        for name, exc in failed:
            print(f"  - {name}: {exc}", flush=True)
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
