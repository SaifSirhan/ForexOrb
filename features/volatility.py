"""Volatility features (ARCHITECTURE.md §12 item 5, the second-proven family).

§3 measured a 2.5x spread in gold's hour-to-hour volatility, which is why a fixed
point target was the wrong instrument and why ATR scaling exists at all. These
features are how a model gets to see that spread.

Two rules the family obeys:

**One ATR.** `atr14` calls `ledger.atr` per bar rather than vectorising its own
average. At 14k bars that is ~200k float ops, and in exchange the feature cannot
drift from the definition that prices every label and every trade. A second ATR
implementation would be a second fill model wearing a different hat.

**Points, never pips.** `asian_width` and `bar_range` are in price units. §2's
contradiction came from dividing by `tick_usd` in one layer and not another; a
feature that inflates gold ranges ~1000x would poison the model it feeds.
"""

import numpy as np
import pandas as pd

import config
import ledger
from features import base

VOL_WINDOW = 12


def _arrays(frame):
    return (frame["High"].to_numpy(), frame["Low"].to_numpy(),
            frame["Close"].to_numpy())


def _atr14(frame):
    h, l, c = _arrays(frame)
    period = ledger.ATR_PERIOD
    vals = np.full(len(frame), np.nan)
    for i in range(period, len(frame)):
        vals[i] = ledger.atr(h, l, c, i, period)
    return pd.Series(vals, index=frame.index)


def _bar_range(frame):
    return (frame["High"] - frame["Low"]).astype(float)


def _realised_vol(frame):
    """Sample std of the last VOL_WINDOW one-bar log returns, ending at i."""
    return np.log(frame["Close"]).diff().rolling(VOL_WINDOW).std(ddof=1)


def _asian_window(frame):
    """(high, low) of the completed [ASIAN_START, ASIAN_END) window of each day.

    Every row of a UTC date gets the same pair, which is only sound because the
    caller emits from ASIAN_END on: by then the window has printed in full. A
    date whose Asian session is *incomplete* yields NaN, not the range of the
    bars that happened to survive — a 1-bar "Asian range" measured 5x narrower
    than the real one and was the shape of the bug this guard exists for. A
    half-open range is not the Asian range, and at 02:00 the market does not
    know it yet.
    """
    hours = frame.index.hour
    asian = (hours >= config.ASIAN_START_HOUR) & (hours < config.ASIAN_END_HOUR)
    day = frame.index.normalize()
    masked_high = frame["High"].where(asian)
    masked_low = frame["Low"].where(asian)
    hi = masked_high.groupby(day).transform("max")
    lo = masked_low.groupby(day).transform("min")
    printed = masked_high.groupby(day).transform("count")
    complete = printed == (config.ASIAN_END_HOUR - config.ASIAN_START_HOUR)
    return hi.where(complete), lo.where(complete)


def _asian_valid(frame):
    hours = frame.index.hour
    return (hours >= config.ASIAN_END_HOUR) & (hours < config.SESSION_END_HOUR)


def _asian_width(frame):
    hi, lo = _asian_window(frame)
    return pd.Series(np.where(_asian_valid(frame), hi - lo, np.nan), index=frame.index)


def _asian_position(frame):
    """Where the close sits in the Asian range: 0 = the low, 1 = the high.

    Deliberately **not clipped**. A 23:00 close 7 range-widths above the Asian
    high is the breakout itself, and §3's whole timing story is that breakout;
    squashing it to 1.0 throws away the size of the move to protect a tidy
    range. Measured on the pinned slice: -7.33 to +13.95.

    A zero-width range has no position. Returning 0.0 there would read as "at
    the bottom of the range" — a breakout signal manufactured out of a flat day.
    """
    hi, lo = _asian_window(frame)
    width = hi - lo
    valid = _asian_valid(frame) & (width > 0)
    pos = (frame["Close"] - lo) / width.where(width > 0)
    return pd.Series(np.where(valid, pos, np.nan), index=frame.index)


def _gap_bars(frame):
    """Missing 1h bars between this one and the previous actual bar.

    §6: gaps beyond the expected interval are legitimate (weekends, halts) but a
    feature must never interpolate across one silently. This column is that
    refusal made visible — a 69-bar hole travels with the row instead of being
    smoothed into the neighbouring value.
    """
    stamps = pd.Series(frame.index, index=frame.index)
    hours = stamps.diff().dt.total_seconds() / 3600.0
    return (hours - 1).astype(float)


# The Asian range is read by a bar at SESSION_END_HOUR-1 as far back as
# ASIAN_START_HOUR, so that distance is the family's real dependency window.
ASIAN_LOOKBACK = config.SESSION_END_HOUR - config.ASIAN_START_HOUR - 1

base.register(_atr14, name="atr14", family="volatility", lookback=ledger.ATR_PERIOD,
              unit="usd")
base.register(_bar_range, name="bar_range", family="volatility", lookback=0, unit="usd")
base.register(_realised_vol, name="realised_vol12", family="volatility",
              lookback=VOL_WINDOW, unit="log_return")
base.register(_asian_width, name="asian_width", family="volatility",
              lookback=ASIAN_LOOKBACK, unit="usd")
base.register(_asian_position, name="asian_position", family="volatility",
              lookback=ASIAN_LOOKBACK, unit="range_widths")
base.register(_gap_bars, name="gap_bars", family="volatility", lookback=1, unit="bars")
