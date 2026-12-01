"""Momentum features (ARCHITECTURE.md §5, third family in the layering).

Every number here looks backward. `labels/triple_barrier.py` owns the forward
view — the return that decides whether a signal was right — and a feature that
read it would turn the whole out-of-sample apparatus into a tautology. That
division is enforced by name, not by convention: `tests/test_features.py` fails
if any registered feature starts with `fwd_`, `next_` or `future_`.

Trend context already exists in this codebase as `patterns.TREND_LOOKBACK`, the
10-bar comparison that classifies up/down for pattern detection. Reusing the
constant rather than inventing a second window means the feature and the
pattern engine agree about what "recent trend" means.
"""

import numpy as np
import pandas as pd

import patterns
from features import base

DIST_WINDOW = 24


def _ret(n):
    def fn(frame):
        return np.log(frame["Close"]) - np.log(frame["Close"].shift(n))
    fn.__name__ = f"ret{n}"
    return fn


def _dist_high(frame):
    """Close minus the highest close of the *prior* DIST_WINDOW bars.

    Positive means this bar cleared the lookback on its own. The current bar is
    excluded on purpose: including it makes the statistic zero whenever it is a
    new high, which is the exact case worth measuring.
    """
    return frame["Close"] - frame["Close"].rolling(DIST_WINDOW).max().shift(1)


def _dist_low(frame):
    return frame["Close"] - frame["Close"].rolling(DIST_WINDOW).min().shift(1)


def _trend_slope(frame):
    """OLS slope of close over the last TREND_LOOKBACK bars, ending at i."""
    k = patterns.TREND_LOOKBACK
    x = np.arange(k, dtype=float)
    xc = x - x.mean()
    denom = float((xc * xc).sum())
    return frame["Close"].rolling(k).apply(
        lambda y: float(np.dot(xc, y - y.mean()) / denom), raw=True)


for _n in (1, 4, 12, 24):
    base.register(_ret(_n), name=f"ret{_n}", family="momentum", lookback=_n,
                  unit="log_return")

base.register(_dist_high, name="dist_high24", family="momentum",
              lookback=DIST_WINDOW, unit="usd")
base.register(_dist_low, name="dist_low24", family="momentum",
              lookback=DIST_WINDOW, unit="usd")

# A window of k bars ending at i reaches back k-1 positions, not k. The gate in
# Task 6 proves the number by requiring NaN at lookback-1 and a value at
# lookback, so a rounded-up claim fails instead of quietly widening the embargo.
base.register(_trend_slope, name="trend_slope10", family="momentum",
              lookback=patterns.TREND_LOOKBACK - 1, unit="usd_per_bar")
