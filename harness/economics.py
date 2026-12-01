"""Population to trade numbers (ARCHITECTURE.md §8).

`labels.triple_barrier.label_frame` is the only source of P&L. The cost is
inside the label, so a candidate can never be paper-profitable and untradeable
in fact, and everything this module adds is arithmetic on that one array:
location, overlap-corrected uncertainty, the trade-curve shape, and the one
number the alerts-vs-execution decision turns on — the hit rate at which a
trade stops paying for its own spread.

`gross` is not a second quantity and is not carried anywhere: `net = gross −
ROUND_TRIP_USD` by construction inside `label_at`, so this module derives the
gross column instead of letting the two drift apart by a stored copy.
"""

import numpy as np

import ledger
from harness import candidates as cand
from harness import metrics
from labels import triple_barrier as tb

# Re-exported because the trade-curve shape is part of this module's answer
# and tests reach it from here.
max_drawdown = metrics.max_drawdown
block_mean_ci = metrics.block_mean_ci


def label_bank(frame, *, sides=cand.SIDES, horizons=cand.PRIMARY_HORIZONS,
               k=cand.K_DEFAULT, labeller=tb.label_frame):
    """Label every bar once per (side, horizon), sliced per population later.

    Labels depend only on bars, never on a population, so this is a cache by
    construction: `rows_for` selects with masks and must never re-enter the
    labeller. `labeller` exists so tests can count the calls.
    """
    bank = {}
    for side in sides:
        for horizon in horizons:
            bank[(side, int(horizon))] = labeller(frame, side, k=k,
                                                  horizon=int(horizon))
    return bank


def _nan_row():
    return {
        "n": 0, "hits": 0, "hit_rate": float("nan"),
        "mean_net_usd": float("nan"), "mean_net_ticks": float("nan"),
        "mean_net_bps": float("nan"), "mean_gross_usd": float("nan"),
        "profit_factor": float("nan"), "max_drawdown_usd": float("nan"),
        "ci_iid": (float("nan"), float("nan")),
        "ci_block": (float("nan"), float("nan")),
        "t_naive": float("nan"), "p_naive": float("nan"),
        "t_nw": float("nan"), "p_nw": float("nan"), "eff_n": 0,
        "breakeven_hit": float("nan"), "edge": float("nan"),
        "cost_version": ledger.cost_model_version(),
    }


def economics(net, *, atr, horizon, tick_usd, close=None, n_boot=2000,
              seed=0, ci_block_only=False):
    """After-cost expectancy of one slice of labelled bars.

    `net` and `atr` are aligned arrays over the population's decision bars
    (already restricted to resolved labels by the caller); `close` is optional
    and only feeds the bps view of the same mean. Uncertainty comes from
    `metrics.summary`: naive and Newey-West side by side, plus the seeded
    moving-block interval whose block length is the horizon. `ci_block_only`
    skips the ledger's percentile interval — a Python loop that costs seconds
    per row on big buckets and feeds no statistic the grid's judgement reads.
    """
    net = np.asarray(net, dtype=float)
    atr = np.asarray(atr, dtype=float)
    sel = ~np.isnan(net)
    vals = net[sel]
    if vals.size < 2:
        out = _nan_row()
        out["n"] = int(vals.size)
        out["hits"] = int((vals > 0).sum())
        out["hit_rate"] = metrics.hit_rate(vals)
        if vals.size:
            out["mean_net_usd"] = float(vals.mean())
            out["mean_gross_usd"] = out["mean_net_usd"] + ledger.ROUND_TRIP_USD
        return out

    s = metrics.summary(vals, horizon=int(horizon), n_boot=n_boot, seed=seed,
                        iid=not ci_block_only)
    atr_sel = atr[sel] if atr.size == net.size else atr
    med_atr = float(np.median(atr_sel)) if atr_sel.size else float("nan")
    breakeven = (0.5 + ledger.ROUND_TRIP_USD / (2.0 * med_atr)
                 if med_atr and med_atr > 0 else float("nan"))
    out = {
        "n": s["n"],
        "hits": int((vals > 0).sum()),
        "hit_rate": s["hit_rate"],
        "mean_net_usd": s["mean"],
        "mean_net_ticks": s["mean"] / float(tick_usd),
        "mean_gross_usd": s["mean"] + ledger.ROUND_TRIP_USD,
        "profit_factor": s["profit_factor"],
        "max_drawdown_usd": s["max_drawdown"],
        "ci_iid": s["ci_iid"],
        "ci_block": s["ci_block"],
        "t_naive": s["t_naive"],
        "p_naive": s["p_naive"],
        "t_nw": s["t_nw"],
        "p_nw": s["p_nw"],
        "eff_n": s["eff_n"],
        "breakeven_hit": breakeven,
        "edge": s["hit_rate"] - breakeven,
        "cost_version": ledger.cost_model_version(),
        "seed": seed,
    }
    if close is not None:
        close = np.asarray(close, dtype=float)
        med_close = float(np.median(close[~np.isnan(close)]))
        out["mean_net_bps"] = s["mean"] / med_close * 1e4
    return out


def rows_for(pops, bank, feat, *, sides, horizons, tick_usd, close=None,
             seed=0, n_boot=2000, ci_block_only=False):
    """One dict per (population, side, horizon), sliced from the label bank.

    `feat` only has to carry `atr14`; the population masks are over the same
    rows the labels were built from. A population whose bars produced no
    resolved label is reported with `n` 0 rather than dropped — an empty
    answer is information about the mask, silence is not. `ci_block_only`
    hands the interval job to the numpy block bootstrap: across a 49-population
    grid the ledger's per-row Python loop is nine minutes for a number no
    verdict reads.
    """
    atr_all = (feat["atr14"].to_numpy(dtype=float)
               if "atr14" in feat.columns else None)
    rows = []
    for key, mask, meta in pops:
        mask = np.asarray(mask, dtype=bool)
        for side in sides:
            for horizon in horizons:
                lab = bank[(side, int(horizon))]
                sel = mask & lab["ok"]
                net = lab["net"][sel]
                if atr_all is not None:
                    atr = atr_all[sel]
                else:
                    atr = np.full(int(sel.sum()), np.nan)
                close_sel = (np.asarray(close, dtype=float)[sel]
                             if close is not None else None)
                row = {
                    "key": key, "side": side, "horizon": int(horizon),
                    "family": meta["family"], "feature": meta["feature"],
                    "level": meta["level"], "primary": meta["primary"],
                    "causal": meta["causal"],
                    "alias_of": meta.get("alias_of"),
                    "mask_n": meta["n"], "mask_thin": meta["thin"],
                    "ambiguous": int(lab["ambiguous"][sel].sum()),
                }
                row.update(economics(net, atr=atr, horizon=horizon,
                                     tick_usd=tick_usd, close=close_sel,
                                     seed=seed, n_boot=n_boot,
                                     ci_block_only=ci_block_only))
                rows.append(row)
    return rows
