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

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess

import numpy as np

import config
import ledger
import features.base
from harness import candidates, correction, metrics, placebo, splits
from harness import economics as econ
from harness import fixtures as hfix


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


def _non_peer_names():
    """Feature columns that do not need peer context, in registry order.

    The pinned fixture carries no peer archives, so a ctx-less build would
    raise `MissingContext` on every cross-asset column. Building without them
    is the honest reading of that fixture: the report records which family it
    could and could not score instead of pretending peers were present.
    """
    peer_labels = [rec["label"] for rec in config.INSTRUMENTS.values()
                   if rec["role"] == "peer"]
    prefixes = tuple(f"{lbl}_" for lbl in peer_labels)
    return [name for name in features.base.names()
            if not name.startswith(prefixes)]


def _lean_rows(pops, bank, feat, *, sides, horizons):
    """Placebo-scored rows without the bootstrap CI work.

    Identical slicing to `economics.rows_for`, but `metrics.fast_stats` only:
    200 permutations x 244 rows x two 2,000-resample bootstraps would spend
    minutes reproducing intervals the placebo never reads. The judge consumes
    exactly the columns carried here, so nothing is lost.
    """
    rows = []
    for key, mask, meta in pops:
        mask = np.asarray(mask, dtype=bool)
        for side in sides:
            for horizon in horizons:
                lab = bank[(side, int(horizon))]
                sel = mask & lab["ok"]
                vals = lab["net"][sel]
                row = {"key": key, "side": side, "horizon": int(horizon),
                       "primary": meta["primary"], "n": int(vals.size),
                       "p_naive": float("nan"), "t_naive": float("nan"),
                       "p_nw": float("nan"), "t_nw": float("nan")}
                if vals.size >= 2:
                    s = metrics.fast_stats(vals, horizon=int(horizon))
                    row.update({"p_naive": s["p_naive"],
                                "t_naive": s["t_naive"],
                                "p_nw": s["p_nw"], "t_nw": s["t_nw"]})
                rows.append(row)
    return rows


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except OSError:
        return None


def build_report(frame, *, ctx=None, alpha=0.05, seed=0, symbol=None, tf=None,
                 n_perm=200, min_train=2000, folds=5, n_boot=2000,
                 staleness_info=None):
    """The whole §7 deliverable for one frame: rows, judgement, ladder, caveats.

    `ctx=None` builds the frame's own features only (the pinned fixture's
    world); a live run passes `features.cross_asset.load_peers(tf)` so the
    peer family is scored as exploratory context. The placebo re-scores every
    population against a cycle-spun label bank: the bucket sizes survive, the
    alignment with the market does not.

    The grid's intervals come from the block bootstrap alone
    (`ci_block_only=True`): the ledger's percentile interval is a Python loop
    that costs ~9 minutes across 49 populations and feeds no statistic in
    `judgement`. Newey-West and BH/floor/placebo are untouched; a single
    candidate that deserves the full-precision iid interval gets it from
    `metrics.summary` directly.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or "1h"
    only = None if ctx is not None else _non_peer_names()
    feat = features.base.build(frame, only=only, ctx=ctx)
    pops = candidates.populations(feat)
    bank = econ.label_bank(frame)
    tick = config.tick_usd(symbol)
    rows = econ.rows_for(pops, bank, feat, sides=candidates.SIDES,
                         horizons=candidates.PRIMARY_HORIZONS, tick_usd=tick,
                         close=frame["Close"].to_numpy(dtype=float), seed=seed,
                         n_boot=n_boot, ci_block_only=True)

    def rescore(perm_seed):
        rng = np.random.default_rng(perm_seed)
        spun = {}
        for (side, horizon), lab in bank.items():
            shift = int(rng.integers(1, len(lab["net"])))
            spun[(side, horizon)] = {"ok": lab["ok"],
                                     "net": np.roll(lab["net"], shift),
                                     "ambiguous": lab["ambiguous"],
                                     "meta": lab["meta"]}
        return _lean_rows(pops, spun, feat, sides=candidates.SIDES,
                          horizons=candidates.PRIMARY_HORIZONS)

    judg = judge(rows, rescore=rescore, alpha=alpha, min_n=candidates.MIN_N,
                 n_perm=n_perm, seed=seed)
    ladders = {f"{side}@{h}": ladder(bank, pops, side=side, horizon=h,
                                     folds=folds, min_train=min_train)
               for side in candidates.SIDES for h in candidates.PRIMARY_HORIZONS}
    ranked = rank(rows)
    caveats_out = caveats(pops, feat, bank, symbol=symbol, tf=tf, ctx=ctx,
                          staleness_info=staleness_info, n_boot=n_boot)
    return {
        "provenance": {
            "symbol": symbol,
            "tf": tf,
            "rows": int(len(frame)),
            "window_first": str(frame.index[0]),
            "window_last": str(frame.index[-1]),
            "cost_version": ledger.cost_model_version(),
            "features_hash": hashlib.sha256(
                "\n".join(sorted(map(str, feat.columns))).encode()
            ).hexdigest()[:12],
            "git_commit": _git_commit(),
            "seed": int(seed),
            "alpha": alpha,
            "n_tests": candidates.n_tests(pops),
            "missing_features": candidates.missing(feat),
        },
        "sort_key": ("primary rows first; mean_net_ticks desc, n desc, "
                     "key/side/horizon asc; NaN mean last"),
        "ranked_rows": ranked,
        "judgement": judg,
        "ladders": ladders,
        "caveats": caveats_out,
    }


def rank(rows):
    """Primary rows first, then best after-cost expectancy per trade.

    `mean_net_ticks` is the unit every candidate shares regardless of horizon;
    `n` breaks ties toward the answer with more evidence, and the population
    key breaks the rest so the order is byte-stable for the golden diff.
    """
    def key(r):
        mnt = r["mean_net_ticks"]
        nan = bool(math.isnan(mnt))
        return (0 if r["primary"] else 1,
                1 if nan else 0,
                -float(mnt) if not nan else 0.0,
                -int(r["n"]), str(r["key"]), str(r["side"]),
                int(r["horizon"]))
    return sorted(rows, key=key)


def caveats(pops, feat, bank, *, symbol, tf, ctx=None, staleness_info=None,
            n_boot=None):
    """The honesty block §7 demands: printed inline, never averaged away."""
    out = [
        f"{symbol} is a futures proxy for spot gold (ARCHITECTURE.md §14): "
        f"spread, session shape and fills differ from the spot market the "
        f"alerts are named against, and every number here is measured on "
        f"{tf} bars.",
        "hit_rate counts a strictly-positive net outcome as a hit; zero is a "
        "miss. This is the same definition ARCHITECTURE.md §3 reports as "
        "win_rate on the ledger's counted P&Ls - two names, one quantity.",
    ]
    if n_boot is not None:
        out.append("per-row intervals are the seeded block bootstrap only; "
                   "the ledger's iid interval is skipped on the grid because "
                   "its Python loop costs ~9 minutes per build and no "
                   "verdict in the judgement reads it")
    for key in ("hour 21", "is_rollover"):
        pop = next((p for p in pops if p[0] == key), None)
        if pop is None:
            continue
        meta = pop[2]
        alias = f", alias of {meta['alias_of']}" if meta.get("alias_of") else ""
        out.append(f"rollover population {key!r}: n={meta['n']} bars{alias}; "
                   f"the 21:00 bucket is where the CME settlement gap "
                   f"concentrates and where n is smallest")
    thin = [(p[0], p[2]["n"]) for p in pops if p[2]["thin"]]
    if thin:
        named = ", ".join(f"{k} (n={n})" for k, n in thin)
        out.append(f"populations under the n>={candidates.MIN_N} floor: "
                   f"{named} - their rows are shown, never trusted as a "
                   f"family verdict")
    for (side, horizon), lab in sorted(bank.items()):
        amb = int(np.asarray(lab["ambiguous"], dtype=bool).sum())
        out.append(f"labels {side}@{horizon}: {amb} ambiguous bars (barrier "
                   f"and stop in one bar) excluded from every statistic")
    if ctx is None:
        out.append("cross-asset context absent from this run: the peer family "
                   "is not scored and m excludes it - comparing this m to a "
                   "live run's m is a category error, not a drift")
    else:
        for lbl in (rec["label"] for rec in config.INSTRUMENTS.values()
                    if rec["role"] == "peer"):
            age_col = f"{lbl}_age_min"
            if age_col not in feat.columns:
                out.append(f"peer {lbl}: resolved but its age column is "
                           f"absent from the built matrix")
                continue
            ages = feat[age_col].to_numpy(dtype=float)
            ages = ages[~np.isnan(ages)]
            out.append(f"peer {lbl}: coverage {len(ages) / len(feat):.1%} of "
                       f"rows, median print age {float(np.median(ages)):.0f} "
                       f"min - a stale peer print is a stale feature, not a "
                       f"missing one")
    if staleness_info is not None:
        info = staleness_info
        age = info.get("age_seconds")
        age_txt = f"{age}s old" if age is not None else "no bars stored"
        out.append(f"archive staleness: {info.get('state')} ({age_txt}) - "
                   f"{info.get('why')}")
    return out


def decision(report):
    """Per-side recommendation the numbers currently support - not an order.

    Three tiers, in decreasing strength: execution-grade evidence (cleared the
    corrected grid, beats rung 2 out-of-sample, and the after-cost block CI
    clears zero), alerts only (a real ranked signal whose expectancy the
    sample cannot separate from zero, or which adds nothing over the best
    training-picked timing rule), and do nothing (nothing cleared, or the
    placebo caught the grid).
    """
    out = {}
    for side in candidates.SIDES:
        rows = [r for r in report["ranked_rows"] if r["side"] == side]
        best = next((r for r in rows if r["primary"] and r["clears_bh"]
                     and r["clears_floor"]), None)
        ref = best or (rows[0] if rows else None)
        verdict = report["judgement"]["placebo"]["verdict"]
        if ref is None:
            out[side] = {"recommendation": "do nothing",
                         "why": "no population produced a usable row",
                         "best": None}
            continue
        base = {"best": {k: ref.get(k) for k in
                         ("key", "horizon", "n", "mean_net_ticks", "hit_rate",
                          "ci_block", "qvalue", "clears_bh", "clears_floor")}}
        if verdict in ("noise", "inflated"):
            base["recommendation"] = "do nothing"
            base["why"] = (f"placebo verdict {verdict!r}: shuffled labels "
                           f"reproduce this grid, so no survivor can be "
                           f"trusted - {report['judgement']['placebo']['why']}")
        elif best is None:
            base["recommendation"] = "do nothing"
            base["why"] = ("no candidate survived BH plus the per-row "
                           "Bonferroni floor on this sample")
        else:
            lad = report["ladders"].get(f"{side}@{ref['horizon']}", {})
            inc = lad.get("incremental", {}).get(ref["key"])
            ci = ref["ci_block"]
            if inc is None or (isinstance(inc, float) and math.isnan(inc)) \
                    or inc <= 0:
                base["recommendation"] = "alerts only"
                base["why"] = ("the ranked signal cleared the corrected grid "
                               "but adds nothing out-of-sample over the best "
                               "training-picked timing rule (rung 2)")
            elif not math.isnan(ci[0]) and ci[0] > 0:
                base["recommendation"] = "execution-grade evidence"
                base["why"] = ("after-cost block CI clears zero and the "
                               "candidate beats rung 2 out-of-sample; the "
                               "§11 DEMO-account gate still applies and the "
                               "decision is the user's")
            else:
                base["recommendation"] = "alerts only"
                base["why"] = ("the ranked signal is real under the corrected "
                               "grid but the after-cost CI still straddles "
                               f"zero [{ci[0]:.3f}, {ci[1]:.3f}]")
        out[side] = base
    return out


def _jsonable(obj):
    """JSON-safe tree: NaN -> null, infinities named, numpy scalars unwrapped."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    return obj


_CSV_COLUMNS = ("key", "side", "horizon", "family", "feature", "level",
                "primary", "causal", "alias_of", "mask_n", "mask_thin",
                "ambiguous", "n", "mean_net_usd", "mean_net_ticks",
                "mean_gross_usd", "hit_rate", "profit_factor",
                "max_drawdown_usd", "ci_iid_low", "ci_iid_high",
                "ci_block_low", "ci_block_high", "t_naive", "p_naive",
                "t_nw", "p_nw", "eff_n", "breakeven_hit", "edge",
                "judged", "qvalue", "t_floor", "clears_bh", "clears_floor",
                "cost_version")


def _csv_cell(row, col):
    if col in ("ci_iid_low", "ci_iid_high"):
        ci = row.get("ci_iid") or (None, None)
        v = ci[0] if col.endswith("low") else ci[1]
    elif col in ("ci_block_low", "ci_block_high"):
        ci = row.get("ci_block") or (None, None)
        v = ci[0] if col.endswith("low") else ci[1]
    else:
        v = row.get(col)
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return f"{v:.10g}"
    return v


def write(report, *, json_path=None, csv_path=None):
    """Persist the report: full JSON, flat CSV. NaN never reaches either.

    The ladder's raw fold index arrays are dropped from the JSON (they are
    the whole sample restated five times); `fold_lines` is the auditable
    version a reader can check against `splits.describe`.
    """
    slim = dict(report)
    slim["ladders"] = {k: {kk: vv for kk, vv in lad.items() if kk != "folds"}
                       for k, lad in report["ladders"].items()}
    if json_path:
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(slim), fh, indent=2, sort_keys=True)
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(_CSV_COLUMNS)
            for r in report["ranked_rows"]:
                w.writerow([_csv_cell(r, c) for c in _CSV_COLUMNS])


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Stage 6 ranked after-cost report (ARCHITECTURE.md §7). "
                    "Prints evidence and a recommendation; the decision "
                    "between alerts and execution stays with the user.")
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--symbol", default=config.DEFAULT_INSTRUMENT)
    ap.add_argument("--fixture", action="store_true",
                    help="run on the pinned §3 window instead of the archive")
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--csv", metavar="PATH")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args(argv)

    if args.fixture:
        frame = hfix.recorded_window()
        source = "pinned fixture (ARCHITECTURE.md §13 window)"
        ctx, stale = None, None
    else:
        import backtest
        from features import cross_asset
        from marketdata import archive
        frame, source = backtest.load_bars(args.symbol, args.tf)
        ctx = cross_asset.load_peers(args.tf)
        stale = archive.staleness(args.symbol, args.tf)

    rep = build_report(frame, ctx=ctx, symbol=args.symbol, tf=args.tf,
                       n_perm=args.n_perm, staleness_info=stale)
    prov = rep["provenance"]
    judg = rep["judgement"]
    print(f"Stage 6 report - ranked after-cost candidates (ARCHITECTURE.md §7)")
    print(f"  sample  : {prov['window_first']} -> {prov['window_last']}, "
          f"{prov['rows']} rows ({source})")
    print(f"  costs   : cost_version {prov['cost_version']}, "
          f"features {prov['features_hash']}, git {prov['git_commit']}")
    print(f"  family  : m={judg['m_primary']} primary tests "
          f"(+{judg['m_exploratory']} exploratory), alpha={judg['alpha']}, "
          f"seed={prov['seed']}")
    print(f"  clears  : naive {judg['naive_clear']}, BH {judg['bh_clear']}, "
          f"floor {judg['floor_clear']} vs {judg['expected_false_positives']:.2f} "
          f"expected by chance")
    pl = judg["placebo"]
    print(f"  placebo : {pl['verdict']} - {pl['why']} "
          f"(max-|t| p={pl['max_t_p']:.3f})")

    print(f"\n  top {min(args.top, len(rep['ranked_rows']))} by "
          f"{rep['sort_key']}")
    print(f"    {'key':<24} {'side':<6} {'h':>3} {'n':>6} "
          f"{'net t/tr':>9} {'hit':>6} {'q':>7} {'bh':>3} {'flr':>4}")
    for r in rep["ranked_rows"][:args.top]:
        print(f"    {r['key']:<24} {r['side']:<6} {r['horizon']:>3} {r['n']:>6} "
              f"{r['mean_net_ticks']:>9.3f} {r['hit_rate']:>6.3f} "
              f"{r['qvalue'] if r['qvalue'] is not None else float('nan'):>7.4f} "
              f"{'Y' if r['clears_bh'] else '-':>3} "
              f"{'Y' if r['clears_floor'] else '-':>4}")

    print("\n  §9 ladder (purged walk-forward, OOS only):")
    for name, lad in rep["ladders"].items():
        r1 = lad["rung1_base_rate"]["oos_mean_net_usd"]
        r2 = lad["rung2_best_timing"]["oos_mean_net_usd"]
        picks = ",".join(str(p) for p in lad["rung2_best_timing"]["pick_by_fold"])
        print(f"    {name:<10} rung1 {r1: .3f} USD  rung2 {r2: .3f} USD  "
              f"picks [{picks}]")

    if rep["caveats"]:
        print("\n  caveats:")
        for line in rep["caveats"]:
            print(f"    - {line}")

    print("\n  DECISION EVIDENCE")
    dec = decision(rep)
    for side in candidates.SIDES:
        d = dec[side]
        b = d["best"]
        if b is None:
            print(f"    {side}: no usable candidate")
            print(f"      -> {d['recommendation']}: {d['why']}")
            continue
        ci = b["ci_block"]
        ci_txt = (f"[{ci[0]:.3f}, {ci[1]:.3f}]"
                  if ci and not math.isnan(float(ci[0])) else "[n/a]")
        print(f"    {side}: best {b['key']} h={b['horizon']} n={b['n']} "
              f"net {b['mean_net_ticks']:.3f} t/trade, CI {ci_txt}, "
              f"BH {'yes' if b['clears_bh'] else 'no'}, "
              f"floor {'yes' if b['clears_floor'] else 'no'}")
        print(f"      -> {d['recommendation']}: {d['why']}")
    print("\n  This block prints what the numbers support. Alerts vs execution "
          "is §12 item 6 and stays with the user.")

    if args.json or args.csv:
        write(rep, json_path=args.json, csv_path=args.csv)
        written = ", ".join(p for p in (args.json, args.csv) if p)
        print(f"  wrote {written}")
    return 0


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


if __name__ == "__main__":
    raise SystemExit(main())
