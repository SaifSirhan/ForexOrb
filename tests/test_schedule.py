"""Market-hours tests for the staleness anchor (Stage 2).

The weekend case is the reason this module exists: a gate that measures age
against the wall clock reports DEGRADED every Saturday and gets switched off.

These tests were written against forex_alert.all_markets_closed before it moved
(the probe is in the commit history), so they pin the behaviour being carried
over rather than a schedule invented here. One deliberate correction versus the
plan: the Sunday reopen is 22:00, not 21:00, because the daily 21:00-22:00
rollover closes every day including Sunday. The alerter has always behaved this
way; a test asserting 21:30 was inconsistent with the code being moved.
"""

import os
import sys
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from marketdata import schedule  # noqa: E402


def _dt(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_weekday_session_is_open():
    assert schedule.is_market_open(_dt(2026, 12, 1, 8, 30))


def test_daily_rollover_is_closed():
    """21:00-22:00 UTC: bars at or past 21:00 belong to the next day's range."""
    assert not schedule.is_market_open(_dt(2026, 12, 1, 21, 0))
    assert not schedule.is_market_open(_dt(2026, 12, 1, 21, 45))
    assert schedule.is_market_open(_dt(2026, 12, 1, 22, 0))


def test_weekend_is_closed():
    assert not schedule.is_market_open(_dt(2026, 12, 5, 12, 0))   # Sat
    assert not schedule.is_market_open(_dt(2026, 12, 6, 12, 0))   # Sun midday


def test_sunday_reopens_after_the_rollover_hour():
    assert not schedule.is_market_open(_dt(2026, 12, 6, 21, 30))
    assert schedule.is_market_open(_dt(2026, 12, 6, 22, 0))


def test_friday_evening_closes():
    assert not schedule.is_market_open(_dt(2026, 12, 4, 21, 30))


def test_naive_datetime_is_rejected():
    """Assuming local time would shift the weekend boundary by hours."""
    try:
        schedule.is_market_open(datetime(2026, 12, 1, 8, 30))
    except ValueError:
        return
    raise AssertionError("a naive datetime was accepted as UTC")


def test_anchor_over_a_weekend_stays_on_friday():
    """Saturday 03:00: the newest bar anyone could expect closed Friday 21:00.
    Anchor must not be 'Saturday 03:00', or a healthy archive looks stale."""
    sat = _dt(2026, 12, 5, 3, 0)
    got = schedule.last_open_minute(sat)
    assert got == _dt(2026, 12, 4, 20, 59), got


def test_anchor_is_the_same_minute_when_already_open():
    now = _dt(2026, 12, 1, 8, 30)
    assert schedule.last_open_minute(now) == now


def test_expected_anchor_snaps_to_the_timeframe_boundary():
    """A 15m bar opening 08:45 is not knowable until 09:00, so mid-bar the
    anchor is the last boundary that has closed."""
    mid = _dt(2026, 12, 1, 8, 52)
    assert schedule.expected_anchor("15m", mid) == _dt(2026, 12, 1, 8, 45)
    assert schedule.expected_anchor("1h", mid) == _dt(2026, 12, 1, 8, 0)


def test_forex_alert_no_longer_owns_the_schedule():
    """Two copies of the session model is the bug pattern this whole plan is
    removing; the alerter must import, not reimplement."""
    import forex_alert
    assert not hasattr(forex_alert, "all_markets_closed")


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
