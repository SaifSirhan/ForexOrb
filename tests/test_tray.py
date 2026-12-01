"""The resident collector shell (ARCHITECTURE.md §10).

Offscreen Qt, a temp state file and a stubbed `runtime.collect`: what is under
test is the shell — that a pass really crosses the thread boundary, that pausing
stops the loop, that the state survives a restart. The pass itself belongs to
`tests/test_runtime.py`, and the collector's whole point is that it runs that
same function on a timer instead of inside a window.

The worker thread is driven with `processEvents()` and a deadline rather than a
fixed sleep: the signal has to arrive through the event loop or the wiring is not
being proven.
"""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

import tray  # noqa: E402


def _state_file():
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.remove(path)          # tray.load_state tolerates a missing file
    return path


def _app():
    return QApplication.instance() or QApplication([])


def _collector(**over):
    """A TrayCollector whose passes are stubbed and whose state is temporary."""
    app = _app()
    real_state, real_collect = tray.STATE_FILE, tray.runtime.collect
    path = _state_file()
    calls = []

    def fake_collect(**kw):
        calls.append(kw)
        return dict(over.get("report", {}), ts=int(datetime.now(
            timezone.utc).timestamp()), errors=[], opened=1, resolved=0,
            pending=3, newest_bar_ts=1_700_000_000,
            staleness={"state": "FRESH"})

    tray.STATE_FILE = path
    tray.runtime.collect = fake_collect
    collector = tray.TrayCollector(app, every_min=over.get("every_min", 1),
                                   alerts=over.get("alerts", True))
    collector._calls = calls
    collector._cleanup = (real_state, real_collect, path)
    return collector


def _release(collector):
    real_state, real_collect, path = collector._cleanup
    tray.STATE_FILE = real_state
    tray.runtime.collect = real_collect
    collector.timer.stop()
    collector.first_pass.stop()
    try:
        os.remove(path)
    except OSError:
        pass


def _drain(collector, attr="_thread", timeout=15.0):
    """Pump the event loop until the worker's signal has been delivered."""
    app = _app()
    deadline = time.time() + timeout
    while getattr(collector, attr) is not None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    return getattr(collector, attr) is None


# -- state -----------------------------------------------------------------

def test_state_round_trips_and_tolerates_a_missing_or_corrupt_file():
    real_state = tray.STATE_FILE
    path = _state_file()
    tray.STATE_FILE = path
    try:
        assert tray.load_state() == {}
        tray.save_state({"paused": True, "every_min": 7})
        assert tray.load_state() == {"paused": True, "every_min": 7}
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        assert tray.load_state() == {}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([1, 2], fh)
        assert tray.load_state() == {}      # a list is not a state dict
    finally:
        tray.STATE_FILE = real_state
        try:
            os.remove(path)
        except OSError:
            pass


def test_a_restart_inherits_the_pause_from_the_state_file():
    app = _app()
    path = _state_file()
    real_state = tray.STATE_FILE
    tray.STATE_FILE = path
    try:
        tray.save_state({"paused": True, "every_min": 2,
                         "last_report": {"ts": 1, "opened": 0,
                                         "staleness": {"state": "STALE"}}})
        collector = tray.TrayCollector(app, every_min=5)
        assert collector._paused is True
        assert collector.timer.isActive() is False
        # The menu text is the only feedback a tray user gets.
        assert collector.pause_action.text() == "Resume collection"
        assert collector.run_action.isEnabled() is False
        assert "PAUSED" in collector.status_action.text()
        assert "STALE" in collector.status_action.text()
        collector.timer.stop()
        collector.deleteLater()
    finally:
        tray.STATE_FILE = real_state
        try:
            os.remove(path)
        except OSError:
            pass


# -- the loop --------------------------------------------------------------

def test_a_tick_runs_off_the_gui_thread_and_reports_back():
    collector = _collector()
    try:
        assert collector._thread is None
        collector.run_now()
        # The pass is on another thread, so it is still running here.
        assert collector._thread is not None
        assert collector.run_action.isEnabled() is False
        assert _drain(collector), "the worker never reported back"
        assert len(collector._calls) == 1, collector._calls
        assert collector._last["opened"] == 1, collector._last
        assert collector.run_action.isEnabled() is True
        assert "booked 1" in collector.status_action.text()
        assert "pending 3" in collector.status_action.text()
    finally:
        _release(collector)


def _in_flight(collector, timeout=10.0):
    """Wait until the worker thread has actually called the stub."""
    deadline = time.time() + timeout
    while not collector._calls and time.time() < deadline:
        time.sleep(0.01)
    return len(collector._calls)


def test_a_second_click_during_a_pass_does_not_queue_another():
    collector = _collector()
    try:
        def slow(**_kw):
            collector._calls.append(1)
            time.sleep(0.4)             # still running when the 2nd click lands
            return {"ts": 1, "errors": [], "opened": 0, "resolved": 0,
                    "pending": 0, "newest_bar_ts": 2,
                    "staleness": {"state": "FRESH"}}

        tray.runtime.collect = slow
        collector._tick()
        assert _in_flight(collector), "the worker never started a pass"
        collector._tick()
        assert len(collector._calls) == 1, "a second pass queued while busy"
        assert _drain(collector)
        assert len(collector._calls) == 1, collector._calls
    finally:
        _release(collector)


def test_a_failing_pass_is_reported_and_the_loop_survives():
    collector = _collector()
    try:
        def broken(**_kw):
            raise RuntimeError("no network")

        tray.runtime.collect = broken
        collector._tick()
        assert _drain(collector)
        assert collector._last["errors"], collector._last
        assert "collect: RuntimeError: no network" in \
            collector._last["errors"][0]
        assert "1 error(s)" in collector.status_action.text()
        # Still schedulable: one dead pass must not end the resident process.
        assert collector.timer.isActive() is True
        assert collector.run_action.isEnabled() is True
    finally:
        _release(collector)


def test_only_a_new_bar_or_a_problem_makes_noise():
    collector = _collector()
    try:
        seen = []
        collector._notify = lambda title, body: seen.append(title)
        collector._on_pass({"ts": 1, "errors": [], "opened": 0,
                            "resolved": 0, "pending": 0,
                            "newest_bar_ts": 100,
                            "staleness": {"state": "FRESH"}})
        assert seen == ["Bars collected"], seen
        collector._on_pass({"ts": 2, "errors": [], "opened": 0,
                            "resolved": 0, "pending": 0,
                            "newest_bar_ts": 100,
                            "staleness": {"state": "FRESH"}})
        assert seen == ["Bars collected"], "the same bar announced twice"
        collector._on_pass({"ts": 3, "errors": [], "opened": 0,
                            "resolved": 1, "pending": 0,
                            "newest_bar_ts": 100,
                            "staleness": {"state": "FRESH"}})
        assert len(seen) == 1, "a resolution is not something to interrupt for"
        collector._on_pass({"ts": 4, "errors": ["sync: boom"], "opened": 0,
                            "resolved": 0, "pending": 0,
                            "newest_bar_ts": 100,
                            "staleness": {"state": "FRESH"}})
        assert seen[-1] == "Collector error", seen
    finally:
        _release(collector)


def test_pause_stops_the_timer_and_resuming_restarts_it():
    collector = _collector()
    try:
        assert collector.timer.isActive() is True
        collector.toggle_pause()
        assert collector.timer.isActive() is False
        assert collector.first_pass.isActive() is False
        assert collector.pause_action.text() == "Resume collection"
        collector.run_now()
        assert collector._calls == [], "a paused collector still collected"
        assert collector._thread is None
        collector.toggle_pause()
        assert collector.timer.isActive() is True
        # Resuming arms the same short catch-up delay the startup uses.
        assert collector.first_pass.isActive() is True
        assert collector.first_pass.interval() == tray.FIRST_PASS_DELAY_MS
        assert collector.pause_action.text() == "Pause collection"
        assert collector._paused is False
        saved = tray.load_state()
        assert saved["paused"] is False
        assert "every_min" in saved
    finally:
        _release(collector)


def test_a_pass_starts_without_waiting_for_the_first_tick():
    collector = _collector()
    try:
        assert collector.first_pass.isSingleShot() is True
        assert collector.first_pass.interval() == tray.FIRST_PASS_DELAY_MS
        assert collector.first_pass.isActive() is True
        assert collector.timer.interval() == tray.MIN_TICK_MINUTES * 60_000
    finally:
        _release(collector)


def test_the_pass_interval_is_clamped_to_a_minute():
    collector = _collector(every_min=0)
    try:
        assert collector._every_min == tray.MIN_TICK_MINUTES
        assert collector.timer.interval() == tray.MIN_TICK_MINUTES * 60_000
    finally:
        _release(collector)


def test_quitting_persists_and_stops_the_timer():
    collector = _collector()
    path = collector._cleanup[2]
    try:
        collector._tick()
        assert _drain(collector)
        collector.quit()
        assert collector.timer.isActive() is False
        assert collector._thread is None
        assert collector._report_thread is None
        with open(path, "r", encoding="utf-8") as fh:
            saved = json.load(fh)
        assert saved["last_report"]["opened"] == 1, saved
        assert saved["paused"] is False
    finally:
        real_state, real_collect, _ = collector._cleanup
        tray.STATE_FILE = real_state
        tray.runtime.collect = real_collect
        try:
            os.remove(path)
        except OSError:
            pass


def test_the_headless_loop_is_the_same_collect_call():
    # --headless must not become a second implementation of the pass.
    import inspect

    src = inspect.getsource(tray.headless_loop)
    assert "runtime.collect(" in src, src
    assert "alerts=alerts" in src, src
    assert "save_state(" in src, src
    assert "subprocess" not in src, src


def test_the_alerts_flag_reaches_the_pass():
    """`--no-alerts` is a promise about Telegram, not a menu label."""
    collector = _collector(alerts=False)
    try:
        collector._tick()
        assert _drain(collector)
        assert collector._calls, "the stub recorded no pass"
        assert collector._calls[0].get("alerts") is False, collector._calls
    finally:
        _release(collector)


def test_the_collector_is_alert_only():
    """§12 item 6: the resident process may send a message, never an order."""
    import inspect

    src = inspect.getsource(tray)
    for banned in ("import autotrade", "import broker", "mt5", "order_send"):
        assert banned not in src, banned


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    app = _app()
    del app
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
