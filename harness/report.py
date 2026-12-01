"""The ranked after-cost report (ARCHITECTURE.md §7).

This module joins `candidates` (what is tested) and `economics` (what a
population earned after the spread) and answers the only question §7 asks of
each candidate: does it survive *corrected* significance — Benjamini-Hochberg
over the whole declared primary family on the Newey-West p-value, the
per-row Bonferroni |t| floor, and a placebo that re-scores every population on
a shifted label — and what does it add over the §9 baseline rungs?

It recommends; it does not decide and it does not place an order. The decision
between alerts and execution is §12 item 6 and it belongs to the human; the
`DECISION EVIDENCE` block exists so that decision can be made on numbers
instead of on preference.
"""

import numpy as np

from harness import candidates, correction, placebo, splits
import features.base


def _pool_mean(chunks):
    """Mean of pooled per-fold test-block values; NaN when nothing pooled."""
    if not chunks:
        return float("nan")
    pooled = np.concatenate(chunks)
    return float(pooled.mean()) if pooled.size else float("nan")


def ladder(bank, pops, *, side, horizon, folds=5, min_train=2000,
           embargo=None):
    """The §9 rung 0-2 yardstick on purged walk-forward folds.

    Every population's honest comparison is not "did it make money" but "did
    it beat what the pipeline already knows without it": rung 0 does nothing,
    rung 1 trades the training-majority direction of this side, rung 2 picks
    the best-scoring ladder-eligible population *on the training prefix only*
    and carries it into the test block. `incremental` is rung 2's OOS mean
    minus rung 1's — the number a Stage 7 candidate must clear.

    Only `candidates.ladder_eligible` populations can be picked: tercile tiers
    are computed from whole-window quantiles, so their membership is decided
    after the fact and a rung-2 pick that used one would be leakage by
    construction.

    The folded bank nets must include the cost of being wrong about direction:
    rung 1 scores its chosen direction with that side's own net array (built
    mirrored by `economics.label_bank`), never by negating this side's net,
    which would credit the flip with the round trip it actually pays.
    """
    horizon = int(horizon)
    opposite = "SHORT" if side == "LONG" else "LONG"
    for need in ((side, horizon), (opposite, horizon)):
        if need not in bank:
            raise KeyError(
                f"label bank missing {need}; build it with "
                f"economics.label_bank(..., sides=('LONG','SHORT'), "
                f"horizons=({horizon},))")
    if embargo is None:
        embargo = int(features.base.max_lookback())
    lab = bank[(side, horizon)]
    net = np.asarray(lab["net"], dtype=float)
    net_flip = np.asarray(bank[(opposite, horizon)]["net"], dtype=float)
    n = net.size
    fs = splits.walk_forward(n, min_train=min_train, folds=int(folds),
                             purge=horizon, embargo=int(embargo))
    usable_net = ~np.isnan(net)

    eligible = candidates.ladder_eligible(pops)
    by_key = {key: np.asarray(mask, dtype=bool) for key, mask, _ in eligible}

    dirs, picks = [], []
    rung1_chunks, rung2_chunks = [], []
    pop_chunks = {key: [] for key, _, _ in pops}
    for f in fs:
        train = np.zeros(n, dtype=bool)
        train[f["train"]] = True
        test = np.zeros(n, dtype=bool)
        test[f["test"]] = True

        tr_signs = net[train & usable_net]
        pos = int((tr_signs > 0).sum())
        neg = int((tr_signs < 0).sum())
        direction = side if pos >= neg else opposite
        dirs.append(direction)
        dnet = net if direction == side else net_flip
        rung1_chunks.append(dnet[test & ~np.isnan(dnet)])

        best, best_mean = None, None
        for key in by_key:
            v = net[train & usable_net & by_key[key]]
            if not v.size:
                continue
            mean = float(v.mean())
            if best_mean is None or mean > best_mean:
                best, best_mean = key, mean
        picks.append(best)
        if best is not None:
            rung2_chunks.append(net[test & usable_net & by_key[best]])

        for key, mask, _ in pops:
            m = np.asarray(mask, dtype=bool)
            pop_chunks[key].append(net[test & usable_net & m])

    rung1_oos = _pool_mean(rung1_chunks)
    rung2_oos = _pool_mean(rung2_chunks)
    oos_means = {key: _pool_mean(chunks) for key, chunks in pop_chunks.items()}
    incremental = {key: (m - rung2_oos if not (np.isnan(m) or np.isnan(rung2_oos))
                         else float("nan")) for key, m in oos_means.items()}
    return {
        "side": side,
        "horizon": horizon,
        "folds": int(folds),
        "min_train": int(min_train),
        "purge": horizon,
        "embargo": int(embargo),
        "n": n,
        "rung0_do_nothing": 0.0,
        "rung1_base_rate": {"direction_by_fold": dirs,
                            "oos_mean_net_usd": rung1_oos},
        "rung2_best_timing": {"pick_by_fold": picks,
                              "oos_mean_net_usd": rung2_oos},
        "oos_means": oos_means,
        "incremental": incremental,
        "fold_lines": [splits.describe(f) for f in fs],
        "folds": fs,
    }


def _grid_rows(rows):
    """The columns `correction.correct_grid` consumes, keyed by row."""
    return [{"key": r["key"], "n": r["n"],
             "p_naive": r["p_naive"], "t_naive": r["t_naive"],
             "p_nw": r["p_nw"], "t_nw": r["t_nw"]} for r in rows]


def judge(rows, *, rescore, alpha=0.05, min_n=200, n_perm=200, seed=0):
    """Corrected significance for the declared primary family, plus placebo.

    `rows` is the flat list `economics.rows_for` produced; it is annotated in
    place with `judged`, `qvalue`, `t_floor`, `clears_bh`, `clears_floor`.
    `rescore(perm_seed)` must return rows in the same order, scored against a
    label whose alignment with the populations has been destroyed (the report's
    implementation cycle-spins the net array; the tests substitute noise).

    BH runs on `p_nw`, not on the naive p: Stage 5 measured that on 12-bar
    overlapping labels a shuffled grid averages 3.23 BH survivors against a
    0.30 chance floor — twelvefold over-rejection — so a report that scored
    naive p would be printing §3 trap 1 as a finding. Exploratory rows and
    rows without a usable p-value are excluded from `m` before any q-value is
    computed, never after.
    """
    usable = [i for i, r in enumerate(rows)
              if r["primary"] and not np.isnan(r["p_nw"])]
    out = correction.correct_grid([_grid_rows([rows[i]])[0] for i in usable],
                                  p_key="p_nw", alpha=alpha, min_n=min_n)
    for pos, i in enumerate(usable):
        scored = out["rows"][pos]
        rows[i].update({
            "judged": True,
            "qvalue": scored["qvalue"],
            "t_floor": scored["t_floor"],
            "clears_bh": scored["clears_bh"],
            "clears_floor": scored["clears_floor"],
        })
    for r in rows:
        if "judged" not in r:
            r.update({"judged": False, "qvalue": None, "t_floor": None,
                      "clears_bh": False, "clears_floor": False})

    counts, perm_max_ts = [], []
    usable_set = set(usable)
    real_max_t = max((abs(r["t_nw"]) for i, r in enumerate(rows)
                      if i in usable_set), default=0.0)
    for p in range(int(n_perm)):
        prows = [r for r in rescore(seed + p) if r["primary"]]
        cout = correction.correct_grid(_grid_rows(prows), p_key="p_nw",
                                       alpha=alpha, min_n=min_n)
        counts.append(cout["bh_clear"])
        perm_max_ts.append(max((abs(r["t_nw"]) for r in prows
                                if not np.isnan(r["t_nw"])), default=0.0))

    why = "no permutations were run"
    if counts:
        verdict_str, why = placebo.verdict(out["bh_clear"], counts,
                                           m_buckets=out["m"], alpha=alpha)
    return {
        "m_primary": out["m"],
        "m_exploratory": sum(1 for r in rows
                             if not r["primary"] and not np.isnan(r["p_nw"])),
        "naive_clear": out["naive_clear"],
        "bh_clear": out["bh_clear"],
        "floor_clear": out["floor_clear"],
        "expected_false_positives": out["expected_false_positives"],
        "thin_survivors": out["thin_survivors"],
        "placebo": {
            "n_perm": int(n_perm),
            "seed": int(seed),
            "survivor_max": int(max(counts)) if counts else None,
            "survivor_mean": (float(np.mean(counts)) if counts else None),
            "real_max_t": real_max_t,
            "perm_max_t_best": max(perm_max_ts) if perm_max_ts else None,
            "max_t_p": placebo.max_t_pvalue(real_max_t, perm_max_ts),
            "verdict": verdict_str,
            "why": why,
        },
        "alpha": alpha,
        "min_n": int(min_n),
    }
