"""Multiple-comparison correction (ARCHITECTURE.md §7, §3 trap 3).

§3 measured 29 buckets and found 3 / 6 / 6 clearing p<0.05 at horizons 1 / 4
/ 12 against ~1.5 expected by chance alone. Selecting those winners and
banking them is how a grid search manufactures a false discovery: with 29
independent tests at 5% you expect 1.45 of them to pass while the model has
no edge at all.

Two floors are reported for every grid:
  benjamini_hochberg  - FDR across the whole grid; the primary correction.
  bonferroni_t_floor  - the |t| a bucket must clear to survive a family-wise
                        correction. Sharper than BH for a single candidate,
                        and it is what a report reads out loud.
"""

import numpy as np
from scipy import stats as sps


def expected_false_positives(m, alpha=0.05):
    """How many buckets pass by chance when nothing has an edge."""
    if m < 0:
        raise ValueError(f"m must be >= 0, got {m}")
    return m * alpha


def benjamini_hochberg(pvals, alpha=0.05):
    """Step-up FDR control. Returns adjusted q-values and the decision set.

    q-values are forced monotone in p by scanning from the largest p
    downwards, which is what makes "q <= alpha" equal to the step-up rule
    rather than a per-row comparison.
    """
    p = np.asarray(pvals, dtype=float)
    m = p.size
    if m == 0:
        return {"m": 0, "alpha": alpha, "qvalues": [], "rejected": [],
                "n_rejected": 0, "max_rank": 0}
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(f"p-values must be in 0..1, got {p.min()}..{p.max()}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in 0..1, got {alpha}")

    order = np.argsort(p, kind="stable")
    rank_of = np.empty(m, dtype=int)
    rank_of[order] = np.arange(1, m + 1)
    q = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m, 0, -1):
        i = int(order[rank - 1])
        running = min(running, float(p[i]) * m / rank)
        q[i] = running

    rejected = q <= alpha
    passed = [int(rank_of[i]) for i in range(m) if rejected[i]]
    return {
        "m": m,
        "alpha": alpha,
        "qvalues": [float(x) for x in q],
        "rejected": [bool(x) for x in rejected],
        "n_rejected": int(rejected.sum()),
        "max_rank": max(passed) if passed else 0,
    }


def bonferroni_t_floor(m, df, alpha=0.05):
    """Two-sided |t| a single bucket must clear to survive m tests."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    return float(sps.t.ppf(1.0 - alpha / (2.0 * m), df))


def correct_grid(rows, p_key="p_naive", alpha=0.05, min_n=200):
    """Judge a grid.grid_stats table as a family, not as 29 separate stories.

    Each row carries its own Bonferroni |t| floor, because the degrees of
    freedom differ by bucket: the 21:00 rollover bar needs a far larger
    statistic than a 2,813-row weekday bucket to claim the same thing. A
    single grid-wide floor would quietly forgive the thin buckets, which is
    exactly how §3 trap 2 survived.

    Thin buckets are named, never averaged away: `thin_survivors` lists the
    rows that clear BH while sitting under `min_n` observations.
    """
    usable = [r for r in rows if not np.isnan(r.get(p_key, float("nan")))]
    m = len(usable)
    out = benjamini_hochberg([r[p_key] for r in usable], alpha=alpha)
    t_key = "t_naive" if p_key == "p_naive" else "t_nw"
    scored = []
    for i, row in enumerate(usable):
        floor = bonferroni_t_floor(m, max(1, row["n"] - 1), alpha) if m else float("nan")
        scored.append({**row, "qvalue": out["qvalues"][i], "t_floor": floor,
                       "clears_bh": bool(out["rejected"][i]),
                       "clears_floor": bool(abs(row[t_key]) > floor)})
    survivors = [r for r in scored if r["clears_bh"]]
    return {
        "m": m,
        "alpha": alpha,
        "p_key": p_key,
        "t_key": t_key,
        "naive_clear": sum(1 for r in usable if r[p_key] < alpha),
        "bh_clear": len(survivors),
        "floor_clear": sum(1 for r in scored if r["clears_floor"]),
        "expected_false_positives": expected_false_positives(m, alpha),
        "survivors": survivors,
        "thin_survivors": [r["key"] for r in survivors if r["n"] < min_n],
        "rows": scored,
    }
