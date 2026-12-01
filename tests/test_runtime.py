"""The headless collection pass (ARCHITECTURE.md §10).

Every external contact in a pass is injected: the fetcher, the alert check and
the database. The pass runs unattended for days, so what matters is not that it
fetches — it is that one dead step cannot take the other three down with it, and
that the failure is legible in the report instead of lost in a traceback.
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
import runtime  # noqa: E402
import store  # noqa: E402

SYMBOL = "GC=F"
TF = "1h"
START = datetime(2026, 1, 5, 0, tzinfo=timezone.utc)


def _db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return store.connect(path), path


def _state_path():
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    return path


def _seed(conn, n, *, start=START, drift=1.0):
    rows = []
    for i in range(n):
        ts = int((start + timedelta(hours=i)).timestamp())
        close = 4000.0 + drift * i
        rows.append((ts, close - drift, close + 0.5, close - 0.5, close, 10))
    return store.upsert_bars(conn, SYMBOL, TF, rows)


def _no_sync(**_kw):
    return []


def _sync(*_a, **_kw):
    return [{"symbol": SYMBOL, "tf": TF, "added": 7},
            {"symbol": "EURUSD=X", "tf": "1h", "added": 2}]


def _boom(**_kw):
    raise RuntimeError("feed is down")


# -- the pass --------------------------------------------------------------

def test_collect_adds_whatever_the_sync_reports():
    conn, path = _db()
    state_path = _state_path()
    try:
        report = runtime.collect(SYMBOL, TF, sync=_sync, conn=conn,
                                 state_path=state_path, alerts=False,
                                 now=START)
        assert report["added"] == 9, report
        # A thin archive is a separate step's complaint; the sync must be clean.
        assert [e for e in report["errors"] if e.startswith("sync")] == [], \
            report["errors"]
        assert report["alerts"] == "skipped"
        assert report["ts"] == int(START.timestamp())
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_collect_names_the_default_timeframes_when_none_are_given():
    conn, path = _db()
    state_path = _state_path()
    seen = {}

    def spy(tfs):
        seen["tfs"] = list(tfs)
        return []

    try:
        report = runtime.collect(SYMBOL, TF, sync=spy, conn=conn,
                                 state_path=state_path, alerts=False,
                                 now=START)
        # The alert timeframe and the paper timeframe both have to grow, and a
        # caller asking for 5m must not silently stop syncing 1h.
        assert config.DEFAULT_TIMEFRAME in seen["tfs"], seen
        assert TF in seen["tfs"], seen
        assert report["tfs"] == seen["tfs"]
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_collect_reports_a_per_symbol_sync_error_and_keeps_going():
    conn, path = _db()
    state_path = _state_path()
    try:
        def partial(**_kw):
            return [{"symbol": SYMBOL, "tf": TF, "added": 3},
                    {"symbol": "EURUSD=X", "tf": "1h", "added": 0,
                     "error": "too many requests"}]

        report = runtime.collect(SYMBOL, TF, sync=partial, conn=conn,
                                 state_path=state_path, alerts=False,
                                 now=START)
        assert report["added"] == 3
        sync_errs = [e for e in report["errors"] if e.startswith("sync ")]
        assert len(sync_errs) == 1, report["errors"]
        assert "too many requests" in sync_errs[0]
        assert "EURUSD=X" in sync_errs[0]
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_a_dead_sync_does_not_stop_the_rest_of_the_pass():
    conn, path = _db()
    state_path = _state_path()
    _seed(conn, 2100)
    try:
        report = runtime.collect(SYMBOL, TF, sync=_boom, conn=conn,
                                 state_path=state_path, alerts=False,
                                 now=START)
        assert any(err.startswith("sync: RuntimeError: feed is down")
                   for err in report["errors"]), report["errors"]
        # The archive was already seeded, so the paper step still ran.
        assert report["bars"] == 2100, report
        assert report["staleness"] is not None, report
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_a_thin_archive_fails_the_paper_step_without_raising():
    conn, path = _db()
    state_path = _state_path()
    _seed(conn, 50)
    try:
        report = runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                                 state_path=state_path, alerts=False,
                                 now=START)
        assert any(err.startswith("paper: ValueError") and "need 2000" in err
                   for err in report["errors"]), report["errors"]
        assert report["opened"] == 0
        assert report["bars"] is None
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_collect_books_the_forward_fills_it_synced():
    conn, path = _db()
    state_path = _state_path()
    _seed(conn, 2100)
    # No alert log: the paper rungs alone must be countable exactly.
    kw = dict(sync=_no_sync, conn=conn, state_path=state_path, alerts=False,
              alert_csv="no/such.csv")
    try:
        first = runtime.collect(SYMBOL, TF, now=START, **kw)
        assert first["refitted"] is True, first
        assert first["errors"] == [], first
        assert first["newest_bar_ts"] == int(
            (START + timedelta(hours=2099)).timestamp())
        # The pick fitted on these bars, so nothing printed yet is booked.
        assert first["opened"] == 0, first

        _seed(conn, 2112)
        second = runtime.collect(SYMBOL, TF, now=START + timedelta(hours=12),
                                 **kw)
        assert second["refitted"] is False, second
        # Bars 2100..2110 are decision bars (2111 is newest); the frozen pick
        # may add timing rows on top, so the base count is a floor.
        assert second["opened"] >= 2 * 11, second
        assert second["pending"] == second["opened"], second
        assert second["resolved"] == 0, second

        # Only up to 20 hours later: still inside the daily refit window, and
        # the newest rows are still inside their 12-bar horizon.
        _seed(conn, 2118)
        third = runtime.collect(SYMBOL, TF, now=START + timedelta(hours=20),
                                **kw)
        assert third["refitted"] is False, third
        assert third["resolved"] > 0, third
        assert third["pending"] > 0, third
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_collect_books_the_alert_rung_from_the_log_it_is_given():
    conn, path = _db()
    state_path = _state_path()
    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    _seed(conn, 2100)
    try:
        runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                        state_path=state_path, alerts=False,
                        alert_csv=csv_path, now=START)
        _seed(conn, 2112)
        stamp = (START + timedelta(hours=2105)).strftime("%Y-%m-%d %H:%M:%S")
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            fh.write(",".join(config.ALERT_HEADER) + "\n")
            fh.write(f"{stamp},{SYMBOL},BREAK_UP,4210.2,4166.4,438.0,4217.9\n")
        second = runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                                 state_path=state_path, alerts=False,
                                 alert_csv=csv_path,
                                 now=START + timedelta(hours=12))
        rows = conn.execute(
            "SELECT rung, side, bar_ts FROM paper_fills WHERE rung = 'alert'"
        ).fetchall()
        assert len(rows) == 1, [dict(r) for r in rows]
        assert rows[0]["side"] == "LONG", dict(rows[0])
        assert rows[0]["bar_ts"] == int((START + timedelta(hours=2105))
                                        .timestamp())
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)
        os.remove(csv_path)


def test_an_alert_failure_is_recorded_not_raised():
    conn, path = _db()
    state_path = _state_path()
    calls = []

    def failing_check():
        calls.append(1)
        raise OSError("telegram blocked")

    try:
        report = runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                                 state_path=state_path, alert_check=failing_check,
                                 now=START)
        assert calls == [1]
        assert report["alerts"] == "failed"
        assert any(err.startswith("alerts: OSError: telegram blocked")
                   for err in report["errors"]), report["errors"]
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_alerts_run_when_asked_and_skip_when_not():
    conn, path = _db()
    state_path = _state_path()
    calls = []

    def ok_check():
        calls.append(1)

    try:
        on = runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                             state_path=state_path, alerts=True,
                             alert_check=ok_check, now=START)
        assert on["alerts"] == "ran"
        assert [e for e in on["errors"] if e.startswith("alerts:")] == [], \
            on["errors"]
        off = runtime.collect(SYMBOL, TF, sync=_no_sync, conn=conn,
                              state_path=state_path, alerts=False,
                              alert_check=ok_check, now=START)
        assert off["alerts"] == "skipped"
        assert calls == [1], "alerts=False must not call the check"
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_collect_never_leaves_the_database_it_was_given_closed():
    conn, path = _db()
    state_path = _state_path()
    try:
        runtime.collect(SYMBOL, TF, sync=_boom, conn=conn,
                        state_path=state_path, alerts=False, now=START)
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


# -- reading it ------------------------------------------------------------

def test_format_line_shows_the_gate_and_the_counts():
    line = runtime.format_line({
        "ts": int(START.timestamp()), "bars": 2100, "added": 9, "opened": 2,
        "resolved": 4, "pending": 11, "alerts": "ran",
        "staleness": {"state": "FRESH"}, "errors": []})
    assert line.startswith("00:00:00 |"), line
    for piece in ("archive FRESH", "bars 2100", "+9 synced", "2 booked",
                  "4 resolved", "pending 11", "alerts ran"):
        assert piece in line, (piece, line)
    assert "error" not in line, line


def test_format_line_carries_the_errors_and_stays_one_line():
    line = runtime.format_line({
        "ts": int(START.timestamp()), "bars": None, "added": 0, "opened": 0,
        "resolved": 0, "pending": None, "alerts": "failed", "staleness": None,
        "errors": ["sync: RuntimeError: feed is down",
                   "alerts: OSError: telegram blocked", "paper: x"]})
    assert "\n" not in line
    assert "3 error(s)" in line, line
    # The first two are named in full; the line is a status row, not a log.
    assert "feed is down" in line and "telegram blocked" in line, line
    assert "paper: x" not in line, line
    assert "| archive ? |" in line, line


def test_format_line_survives_an_empty_report():
    assert runtime.format_line({"ts": int(START.timestamp())})


def test_main_exit_code_follows_the_pass_errors():
    # A Task Scheduler task with no exit code is indistinguishable from one
    # that never ran, so the CLI has to report what the pass reported. Patched
    # rather than real: a test must not sync the live archive.
    real = runtime.collect
    try:
        runtime.collect = lambda **_kw: {
            "ts": int(START.timestamp()), "errors": ["sync: boom"]}
        assert runtime.main(["--no-alerts"]) == 1
        runtime.collect = lambda **_kw: {
            "ts": int(START.timestamp()), "errors": []}
        assert runtime.main(["--no-alerts"]) == 0
    finally:
        runtime.collect = real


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
