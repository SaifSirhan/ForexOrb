"""The bucket grid §3 measured: 24 open hours + 5 weekdays.

A bucket is a candidate population, nothing more. Which of them survive the
noise is `correction.py`'s question, not this module's.

Forward returns come from labels.forward_returns so there is exactly one
definition of the sign and one arithmetic (log of close-to-close), and the
warmup/tail masking matches backtest.base_rates: rows
[WARMUP, n - horizon) are the evaluable ones.
"""

import numpy as np

from harness import candidates
from labels import triple_barrier as tb
from patterns import WARMUP


def forward(closes, horizon):
    """log(c[i+horizon] / c[i]) aligned on bar i, NaN where unknowable."""
    return tb.forward_returns(np.asarray(closes, dtype=float),
                              horizons=(horizon,))[horizon]


def bucket_masks(index, *, warmup=WARMUP, n=None):
    """(key, boolean mask) per bucket, warmup rows already excluded.

    The masks themselves live in `harness.candidates`, so §3's grid and Stage
    6's report populations cannot drift into two different definitions of
    "hour 21". The keys and the warmup rule are the record.
    """
    return candidates.timing_masks(index, warmup=warmup, n=n)


def grid_stats(closes, index, horizon, *, warmup=WARMUP):
    """One row per bucket with the naive and the overlap-corrected t-stat.

    The unmeasurable tail is dropped by construction: the last `horizon` bars
    have no forward return yet, so their NaN falls out before the count. That
    is why hour 21 holds 171 rows against 2813 for a whole weekday and why §3
    calls the largest apparent edge the emptiest bucket.
    """
    from harness import metrics

    closes = np.asarray(closes, dtype=float)
    fwd = forward(closes, horizon)
    rows = []
    for key, mask in bucket_masks(index, warmup=warmup, n=len(closes)):
        vals = fwd[mask]
        vals = vals[~np.isnan(vals)]
        if vals.size < 2:
            rows.append({"key": key, "n": int(vals.size), "mean": float("nan"),
                         "mean_bps": float("nan"), "t_naive": float("nan"),
                         "p_naive": float("nan"), "t_nw": float("nan"),
                         "p_nw": float("nan"), "eff_n": int(vals.size),
                         "hit_rate": float("nan")})
            continue
        s = metrics.fast_stats(vals, horizon=horizon)
        rows.append({"key": key, "n": s["n"], "mean": s["mean"],
                     "mean_bps": s["mean"] * 1e4, "t_naive": s["t_naive"],
                     "p_naive": s["p_naive"], "t_nw": s["t_nw"],
                     "p_nw": s["p_nw"], "eff_n": s["eff_n"],
                     "hit_rate": s["hit_rate"]})
    return rows
