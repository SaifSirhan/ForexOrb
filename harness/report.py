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

from harness import correction, placebo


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
