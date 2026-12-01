"""Calendar shape of the bar: when it is, in trading terms (ARCHITECTURE.md §12 item 5).

This is the family §3 already proved carries structure — hourly gold has real
time-of-day behaviour, Tuesday at +12h measured t=7.70 — so it is the control
group, not a candidate. Every feature here reads the timestamp and nothing else:
`lookback` is 0 for the whole family, which is what lets `harness.splits` buy an
embargo from the price features alone.

Boundaries come from `config` and `marketdata.schedule`, never from a literal in
this file. The 00-05 Asian window was Stage 0's hardcoded assumption and it is
the reason the units were wrong for a month; a second copy of those numbers is
the same bug with better formatting.
"""

import numpy as np
import pandas as pd

import config
from features import base

from marketdata import schedule


def _hours(frame):
    return frame.index.hour


def _hour(frame):
    return pd.Series(_hours(frame).astype(float), index=frame.index)


def _weekday(frame):
    return pd.Series(frame.index.weekday.astype(float), index=frame.index)


def _asian(frame):
    h = _hours(frame)
    return pd.Series((h >= config.ASIAN_START_HOUR) & (h < config.ASIAN_END_HOUR),
                     index=frame.index)


def _london(frame):
    h = _hours(frame)
    return pd.Series((h >= config.LONDON_OPEN_HOUR) & (h < config.SESSION_END_HOUR),
                     index=frame.index)


def _into_london(frame):
    """Hours since the London open, negative while counting down to it, NaN once
    the session has closed.

    Bars from SESSION_END_HOUR on belong to the next day's Asian range, so there
    is no such thing as being 17 hours into a session that has finished. NaN
    keeps that honest; a wrapped number would turn a session feature into a
    time-of-day tautology.
    """
    h = _hours(frame).astype(float)
    defined = h < config.SESSION_END_HOUR
    return pd.Series(np.where(defined, h - config.LONDON_OPEN_HOUR, np.nan),
                     index=frame.index)


def _rollover(frame):
    h = _hours(frame)
    return pd.Series((h >= schedule.ROLLOVER_START_HOUR) & (h < schedule.ROLLOVER_END_HOUR),
                     index=frame.index)


base.register(_hour, name="hour", family="timing", lookback=0, unit="utc_hour")
base.register(_weekday, name="weekday", family="timing", lookback=0, unit="0=mon")
base.register(_asian, name="is_asian_window", family="timing", lookback=0, unit="bool")
base.register(_london, name="is_london_window", family="timing", lookback=0, unit="bool")
base.register(_into_london, name="hours_into_london", family="timing", lookback=0,
              unit="hours")
base.register(_rollover, name="is_rollover", family="timing", lookback=0, unit="bool")
