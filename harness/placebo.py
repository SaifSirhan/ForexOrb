"""Random-label placebo test (ARCHITECTURE.md §7, §13).

Re-run the identical grid on bucket memberships shuffled between bars, so
the buckets keep their sizes but any real time-of-day structure is destroyed.
If the permuted grid still produces survivors at the rate the real one does,
the survivors come from the pipeline, not from the market: the cheapest leak
detector available, and the one that cannot be argued with.
"""

import numpy as np

from harness import correction, metrics


def permute_groups(group_ids, *, seed=0):
    """Shuffle which bucket each row belongs to, preserving bucket sizes."""
    ids = np.asarray(group_ids)
    return np.random.default_rng(seed).permutation(ids)


def _permuted_rows(values, group_ids, seed, horizon):
    """One permuted grid, in the shape `correct_grid` consumes."""
    perm = permute_groups(group_ids, seed=seed)
    rows = []
    for b in np.unique(perm):
        vals_b = values[perm == b]
        if vals_b.size < 2:
            continue
        s = metrics.fast_stats(vals_b, horizon=horizon)
        rows.append({"key": f"bucket {b}", "n": s["n"], "mean": s["mean"],
                     "mean_bps": s["mean"] * 1e4, "t_naive": s["t_naive"],
                     "p_naive": s["p_naive"], "t_nw": s["t_nw"],
                     "p_nw": s["p_nw"], "eff_n": s["eff_n"]})
    return rows


def _prepared(values, group_ids):
    values = np.asarray(values, dtype=float)
    ids = np.asarray(group_ids)
    keep = (ids >= 0) & ~np.isnan(values)
    vals, base_ids = values[keep], ids[keep]
    if base_ids.size == 0 or int(base_ids.max()) + 1 < 2:
        raise ValueError(
            f"need >= 2 buckets, got {int(base_ids.max()) + 1 if base_ids.size else 0}")
    return vals, base_ids


def survivor_counts(values, group_ids, *, horizon=1, alpha=0.05,
                    n_perm=200, seed=0):
    """BH survivor count for `n_perm` permuted assignments.

    Deterministic for a given seed: a report that says "the placebo was clean"
    has to be re-runnable, or the claim is a vibe.
    """
    vals, base_ids = _prepared(values, group_ids)
    return [correction.correct_grid(_permuted_rows(vals, base_ids, seed + i,
                                                   horizon), alpha=alpha)["bh_clear"]
            for i in range(int(n_perm))]


def max_abs_t(values, group_ids, *, horizon=1, n_perm=200, seed=0):
    """Largest |t| anywhere in each permuted grid.

    The blunt half of the placebo: survivor counts depend on how many buckets
    happen to pass BH, whereas this asks whether permutation can reproduce the
    strongest statistic the real grid produced. A pipeline that leaks cannot
    answer no.
    """
    vals, base_ids = _prepared(values, group_ids)
    out = []
    for i in range(int(n_perm)):
        rows = _permuted_rows(vals, base_ids, seed + i, horizon)
        out.append(max(abs(r["t_naive"]) for r in rows))
    return out


def max_t_pvalue(real_max_t, perm_max_ts):
    """Calibrated permutation p-value for a max-|t| statistic.

    (1 + #{perm >= real}) / (1 + n_perm): the real grid counts as one more draw
    from the same null, so the value can never be exactly zero and 25
    permutations cannot claim more resolution than they have. This is a
    family-wise answer for the whole grid, which is what BH is not - and it is
    the honest way to compare a planted effect against the best lucky bucket
    permutation found, since permutation moves the elevated rows around
    instead of destroying them.
    """
    perm = list(perm_max_ts)
    if not perm:
        raise ValueError("need at least one permuted statistic")
    hits = sum(1 for x in perm if x >= real_max_t)
    return (1 + hits) / (1 + len(perm))


def verdict(real_survivors, counts, *, m_buckets, alpha=0.05):
    """Is the pipeline able to tell a real grid from a shuffled one?

    A grid with no real survivors can never be called clean: `top >= 0` always
    holds, so the verdict is "noise", which is the truth - there is nothing in
    that grid for the pipeline to have distinguished.
    """
    if not len(counts):
        return "insufficient", "no permutations were run"
    top = int(max(counts))
    mean = float(np.mean(counts))
    floor = correction.expected_false_positives(m_buckets, alpha)
    if top >= real_survivors:
        return "noise", (f"permuted grid reached {top} survivors vs "
                         f"{real_survivors} real (chance floor {floor:.1f})")
    if mean > floor + 1.5:
        return "inflated", (f"permuted grid averages {mean:.2f} survivors, "
                            f"chance floor is {floor:.1f} - the pipeline "
                            f"over-rejects")
    return "clean", (f"permuted grid max {top} < {real_survivors} real; "
                     f"mean {mean:.2f} vs floor {floor:.1f}")
