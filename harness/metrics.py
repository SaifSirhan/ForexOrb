"""Statistics that stay honest when the windows overlap (ARCHITECTURE.md §7).

§3's first trap: a 12-bar forward return on hourly bars shares 11 of its 12
bars with the row before it. n is then a fiction and every naive t-stat is
inflated by roughly sqrt(horizon). Two corrections are reported side by side
with the naive number, never instead of it:

  Newey-West   - Bartlett-kernel HAC standard error, lags = horizon - 1.
  block CI     - circular moving-block bootstrap, block length = horizon, so
                 each resample keeps the within-window dependence intact.

The iid interval is `ledger.expectancy_interval` itself, imported rather than
rewritten: Guard #3's live verdict and this research tool must not end up
with two bootstrap implementations that disagree by a seed.
"""

import math

import numpy as np
from scipy import stats as sps

from ledger import expectancy_interval as iid_mean_ci  # noqa: F401  (re-export on purpose)

Z_95 = 1.959964

# Cap on how many bootstrap indices are materialised at once. A 13,735-row
# series with block=12 needs 1,145 blocks per resample, and asking for all
# 2,000 resamples at once is a gigabyte-sized temporary for a number that is
# then reduced to a mean.
_MAX_BLOCK_CELLS = 4_000_000


def _clean(vals):
    a = np.asarray(vals, dtype=float).ravel()
    return a[~np.isnan(a)]


def effective_n(n, overlap):
    """Independent sample size once each observation shares `overlap` bars."""
    return max(1, int(n // max(1, overlap)))


def hit_rate(vals):
    """Share of strictly-positive outcomes. A zero is a miss."""
    a = _clean(vals)
    return float((a > 0).mean()) if a.size else 0.0


def profit_factor(vals):
    """Gross wins / gross losses, with the ledger's inf/0 conventions."""
    a = _clean(vals)
    win = float(a[a > 0].sum())
    loss = float(-a[a <= 0].sum())
    if loss > 0:
        return win / loss
    return float("inf") if win > 0 else 0.0


def max_drawdown(vals):
    """Peak-to-trough of the cumulative P&L walk, in the series' own units."""
    equity = peak = dd = 0.0
    for v in _clean(vals):
        equity += float(v)
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    return dd


def newey_west_se(vals, lags):
    """HAC standard error of the mean and the lag count actually used."""
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    x = a - a.mean()
    total = float((x * x).sum()) / n
    used = min(int(lags), n - 1)
    for k in range(1, used + 1):
        weight = 1.0 - k / (used + 1.0)
        total += 2.0 * weight * (float((x[k:] * x[:-k]).sum()) / n)
    return math.sqrt(max(total, 0.0) / n), used


def block_mean_ci(vals, *, block, n_boot=2000, seed=0):
    """Circular moving-block bootstrap CI for the mean.

    Blocks start at any index and wrap around, so every observation is
    resampled with equal probability and each block keeps `block` consecutive
    bars of dependence. Seeded, so a report's interval is reproducible.
    """
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    length = max(1, min(int(block), n))
    n_blocks = math.ceil(n / length)
    rng = np.random.default_rng(seed)
    offset = np.arange(length)[None, None, :]
    means = np.empty(n_boot, dtype=float)
    step = max(1, int(_MAX_BLOCK_CELLS // (length * n_blocks)))
    for lo in range(0, n_boot, step):
        hi = min(n_boot, lo + step)
        starts = rng.integers(0, n, size=(hi - lo, n_blocks, 1))
        idx = (starts + offset) % n
        means[lo:hi] = a[idx].reshape(hi - lo, -1)[:, :n].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def fast_stats(vals, *, horizon=1, lags=None):
    """Location, spread and both t-statistics for one candidate population.

    No bootstrap here: this runs over the whole bucket grid, and 29
    bootstraps would cost seconds for numbers nobody reads in a table.
    """
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    se_naive = sd / math.sqrt(n)
    t_naive = mean / se_naive if se_naive > 0 else 0.0
    used = (horizon - 1) if lags is None else int(lags)
    if used <= 0:
        # Zero lags means the Bartlett sum is just gamma_0, which is the
        # population variance where naive uses the sample one. Reporting two
        # numbers that differ by sqrt(n/(n-1)) would read like a correction,
        # so with no overlap the naive SE *is* the HAC SE. Say that exactly.
        se_nw, lags_used = se_naive, 0
    else:
        se_nw, lags_used = newey_west_se(a, used)
    t_nw = mean / se_nw if se_nw > 0 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se_naive": se_naive,
        "t_naive": float(t_naive),
        "p_naive": float(2 * sps.t.sf(abs(t_naive), n - 1)),
        "lags": lags_used,
        "se_nw": se_nw,
        "t_nw": float(t_nw),
        "p_nw": float(2 * sps.t.sf(abs(t_nw), n - 1)),
        "eff_n": effective_n(n, horizon),
        "hit_rate": hit_rate(a),
    }


def summary(vals, *, horizon=1, n_boot=2000, seed=0, iid=True):
    """fast_stats plus both confidence intervals and the trade-curve shape.

    `iid=False` skips the ledger's percentile interval: it is a Python loop
    and a whole grid of buckets pays seconds per row for an interval nothing
    in the grid's judgement reads. The block interval and the Newey-West
    statistics carry the uncertainty story; a single candidate that deserves
    the full-precision iid interval calls this with `iid=True`.
    """
    a = _clean(vals)
    out = dict(fast_stats(a, horizon=horizon))
    out.update({
        "total": float(a.sum()),
        "profit_factor": profit_factor(a),
        "max_drawdown": max_drawdown(a),
        "ci_iid": (iid_mean_ci(a.tolist(), n_boot=n_boot, seed=seed)
                   if iid else (float("nan"), float("nan"))),
        "ci_block": block_mean_ci(a, block=max(1, horizon),
                                  n_boot=n_boot, seed=seed),
        "n_boot": n_boot,
        "seed": seed,
    })
    return out
