"""When the gold market is trading, and what bar we should have by now.

Moved out of forex_alert.py, which was the only holder of this knowledge
despite the whole project needing it: the daemon must fire on bar close, the
staleness gate must not cry weekend, and the timing features in stage 5 are
built on exactly this structure.

The schedule is the one the alerter already used (Sunday reopen at 22:00 UTC,
Friday 21:00 close, daily 21:00-22:00 rollover closed). It is a model of the
feed's behaviour, not a broker spec: CME has its own holidays and maintenance
pauses, and a bar missing because of one is legitimate. That is why the gate
tolerates two intervals rather than one.
"""

from datetime import timedelta, timezone

import config


# Bars opening at or after 21:00 UTC belong to the next trading day's Asian
# range, so the hour before the day boundary is dead time.
ROLLOVER_START_HOUR = 21
ROLLOVER_END_HOUR = 22

# Longest stretch we will walk back looking for an open minute: enough to
# cross a long weekend with room to spare.
_MAX_BACKFILL = timedelta(days=5)


def _as_utc(dt):
    """Return `dt` in UTC, rejecting a naive one rather than guessing."""
    if dt.tzinfo is None:
        raise ValueError("needs a tz-aware UTC datetime")
    if dt.tzinfo != timezone.utc:
        return dt.astimezone(timezone.utc)
    return dt


def is_market_open(dt):
    """True when a bar could be printing at `dt` (tz-aware, UTC).

    Naive input is rejected rather than assumed UTC: every caller in this
    project passes aware datetimes and a silent local-time read would shift
    the whole weekend boundary.
    """
    dt = _as_utc(dt)

    weekday = dt.weekday()              # Mon=0 .. Sun=6
    if weekday == 5:                    # Saturday, all day
        return False
    if weekday == 6 and dt.hour < ROLLOVER_START_HOUR:   # Sunday until reopen
        return False
    if weekday == 4 and dt.hour >= ROLLOVER_START_HOUR:  # Friday close
        return False
    if ROLLOVER_START_HOUR <= dt.hour < ROLLOVER_END_HOUR:
        return False
    return True


def last_open_minute(now):
    """Most recent UTC minute at or before `now` when the market was open.

    The staleness anchor. Without it a weekend always reads stale, and a gate
    that is wrong every Saturday is a gate that gets disabled.

    Walks back a minute at a time, which is exact and cheap: worst case a
    weekend is a few thousand iterations of pure arithmetic.
    """
    now = _as_utc(now)

    t = now.replace(second=0, microsecond=0)
    limit = t - _MAX_BACKFILL
    while t >= limit:
        if is_market_open(t):
            return t
        t -= timedelta(minutes=1)
    # A closure longer than _MAX_BACKFILL (exchange halt, extended holiday).
    # Returning `now` makes the archive look as old as it really is, which is
    # the honest answer: we cannot say what the market owed us.
    return now.replace(second=0, microsecond=0)


def expected_anchor(tf, now):
    """The newest bar-open time that should already have closed.

    Snapping the anchor down to a timeframe boundary stops a mid-bar read
    from counting the bar still forming as a missing one.
    """
    anchor = last_open_minute(now)
    step = timedelta(minutes=config.tf_minutes(tf))
    midnight = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    buckets = int((anchor - midnight).total_seconds() // step.total_seconds())
    return midnight + step * buckets
