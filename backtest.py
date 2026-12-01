"""Walk-forward backtest for ForexOrb pattern signals.

Replays engine.evaluate() bar by bar over stored history and reports, per
pattern, what actually happened next. The same evaluate() drives the live
loop, so these numbers describe the real system rather than a research
copy of it.

THE HONESTY RULE
Reporting "53% of these went up" is worthless on its own. If gold drifted
up 54% of the time over the same window, that pattern has no edge at all.
So every result is compared against the unconditional base rate measured
over the identical bars, not against 50%. A pattern only counts as a
finding when its Wilson interval sits clear of the base rate.

    python backtest.py --symbol GC=F --tf 15m
    python backtest.py --tf 1h --horizon 4 --json report.json
"""

import argparse
import json
import math
import os
import sys

import bars as bars_mod
import config
import engine
import patterns
import store

# Instrument the backtest replays when the caller does not name one. Must
# match the bars that are actually stored (config.PAIRS, the yfinance
# futures feed) - not spot XAUUSD, which differs by a $5-15 basis and whose
# bars do not align. Same source of truth as chart.PAIR and ledger.
DEFAULT_SYMBOL = config.PAIRS[0] if config.PAIRS else "GC=F"

HORIZONS = (1, 4, 12)
MIN_SAMPLES = 30       # below this, withhold judgement entirely
Z_95 = 1.959964        # two-sided 95%
MAX_FETCH = 20000      # bars MT5 is asked for on --refresh; yfinance uses
                       # bars.MAX_PERIOD instead


def wilson_interval(successes, n, z=Z_95):
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1]
    and behaves sanely at small n and extreme proportions, which is exactly
    the regime a thin edge lives in.
    """
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load_bars(symbol, tf, prefer="mt5"):
    """Load bars for the backtest: SQLite first, network only if empty."""
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT ts, o, h, l, c FROM bars WHERE symbol = ? AND tf = ? "
            "ORDER BY ts ASC",
            (symbol, tf),
        ).fetchall()

    if rows:
        import pandas as pd
        index = pd.to_datetime([r["ts"] for r in rows], unit="s", utc=True)
        frame = pd.DataFrame(
            {"Open": [r["o"] for r in rows],
             "High": [r["h"] for r in rows],
             "Low": [r["l"] for r in rows],
             "Close": [r["c"] for r in rows]},
            index=index,
        )
        frame.index.name = "time"
        return frame, "sqlite"

    frame = bars_mod.fetch(symbol, tf, n=5000, prefer=prefer)
    return frame, "network"


def base_rates(bars, horizons):
    """P(up) over every evaluable bar, per horizon.

    This is the benchmark each pattern must beat. A long-only pattern in a
    market that rose 55% of the time has to clear 55%, not 50%.
    """
    o, h, l, c = patterns.as_arrays(bars)
    n_bars = len(bars)
    out = {}

    for step in horizons:
        ups = total = 0
        for i in range(patterns.WARMUP, n_bars - step):
            total += 1
            if c[i + step] > c[i]:
                ups += 1
        rate = (ups / total) if total else 0.0
        out[step] = {"n": total, "p_up": rate, "p_down": 1.0 - rate}
    return out


def outcome(c, i, step, direction):
    """Forward move at `step` bars, signed by trade direction.

    Returns (is_win, move_points_raw) where the raw move is in price units,
    unsigned by direction, so callers can convert to points/USD.
    """
    if i + step >= len(c):
        return None
    delta = float(c[i + step] - c[i])
    signed = delta if direction == "LONG" else -delta
    return signed > 0, abs(delta)


def run(bars, horizons=HORIZONS):
    """Replay every bar through the live evaluator and tally the outcomes.

    Returns {"signals": {(direction, horizon): cell},
             "per_pattern": {pattern: {horizon: cell}}}.

    Detection happens once per bar and is shared: the same list that decides
    whether the bar signals also feeds the per-pattern attribution, so both
    sections of the report describe the same bars.

    Per-pattern stats are measured on EVERY bar the pattern appears on, not
    just on bars where the engine happened to signal. Conditioning them on
    the engine would fold its threshold choices into what is meant to be a
    measurement of the pattern itself, and the pattern would look as good
    as whatever filter happened to admit it.
    """
    o, h, l, c = patterns.as_arrays(bars)
    n_bars = len(bars)

    tally = {}
    pattern_tally = {}

    def bump(store_dict, key, hit, move):
        cell = store_dict.setdefault(key, {"n": 0, "wins": 0, "move": 0.0})
        cell["n"] += 1
        cell["wins"] += 1 if hit else 0
        cell["move"] += move

    for i in range(patterns.WARMUP, n_bars):
        found = patterns.detect_all(o, h, l, c, i)

        # Unconditional attribution: each pattern is judged on its own
        # directional bias, on every bar it appears.
        for name, _features in found:
            bias = patterns.bias_of(name)
            if bias == 0:
                continue
            dirn = "LONG" if bias > 0 else "SHORT"
            cells = pattern_tally.setdefault(name, {})
            for step in horizons:
                result = outcome(c, i, step, dirn)
                if result is not None:
                    bump(cells, step, result[0], result[1])

        signal = engine.signal_from_patterns(found, i)
        if signal is None:
            continue

        for step in horizons:
            result = outcome(c, i, step, signal.direction)
            if result is None:
                continue
            hit, move = result
            bump(tally, (signal.direction, step), hit, move)

    return {"signals": tally, "per_pattern": pattern_tally}


def verdict(cell, baseline, min_samples=MIN_SAMPLES):
    """Judge one result against the base rate it must beat.

    Returns (label, detail). "edge" means the whole interval clears the
    baseline; "worse" means it sits entirely below; "noise" means the data
    cannot tell the difference, which is the honest answer most of the time.
    """
    n = cell["n"]
    if n < min_samples:
        return "insufficient", f"n={n} < {min_samples}"

    rate = cell["wins"] / n
    lo, hi = wilson_interval(cell["wins"], n)

    if lo > baseline:
        return "edge", f"CI [{lo:.1%}, {hi:.1%}] clears {baseline:.1%}"
    if hi < baseline:
        return "worse", f"CI [{lo:.1%}, {hi:.1%}] below {baseline:.1%}"
    return "noise", f"CI [{lo:.1%}, {hi:.1%}] straddles {baseline:.1%}"


# config.PIP_SIZE_BY_PAIR is keyed by the yfinance tickers the alerter was
# written against, so a broker name like XAUUSD misses the lookup and falls
# through to the forex default of 0.0001 - inflating every gold move by
# roughly 1000x. Gold is recognised by name instead.
GOLD_PIP = config.PIP_SIZE_BY_PAIR.get("GC=F", 0.10)


def split_check(bars, horizons=HORIZONS):
    """Backtest each half of the sample separately.

    Twenty patterns at three horizons is sixty tests. At 95% confidence
    roughly three of them clear their base rate on noise alone, so an
    "edge" in the full sample is not evidence of anything until it shows up
    on data it was not measured on. Each half carries its own base rate,
    because the two periods drift differently.

    Returns {pattern: {horizon: [(cell, baseline), (cell, baseline)]}}.
    """
    mid = len(bars) // 2
    reports = []
    for half in (bars.iloc[:mid], bars.iloc[mid:]):
        reports.append({
            "per_pattern": run(half, horizons)["per_pattern"],
            "base": base_rates(half, horizons),
        })

    out = {}
    for name in patterns.DIRECTIONAL:
        bias = patterns.bias_of(name)
        dirn = "LONG" if bias > 0 else "SHORT"
        out[name] = {}
        for step in horizons:
            row = []
            for report in reports:
                cell = report["per_pattern"].get(name, {}).get(step)
                base = report["base"][step]
                baseline = base["p_up"] if dirn == "LONG" else base["p_down"]
                row.append((cell, baseline))
            out[name][step] = row
    return out


def split_verdict(row, min_samples=MIN_SAMPLES):
    """Judge whether an effect points the same way in both halves."""
    sides = []
    for cell, baseline in row:
        if cell is None or cell["n"] < min_samples:
            return "insufficient", "a half is too thin"
        lo, hi = wilson_interval(cell["wins"], cell["n"])
        if lo > baseline:
            sides.append(1)
        elif hi < baseline:
            sides.append(-1)
        else:
            sides.append(0)

    if 0 in sides:
        return "noise", "a half straddles its base rate"
    if sides[0] == sides[1]:
        return "holds", "same side of the base rate in both halves"
    return "fades", "halves disagree"


def print_split(bars, results, baselines, split, min_samples=MIN_SAMPLES):
    """Show the holdout check for every pattern the full sample flagged."""
    flagged = []
    for name in patterns.DIRECTIONAL:
        dirn = "LONG" if patterns.bias_of(name) > 0 else "SHORT"
        for step in HORIZONS:
            cell = results["per_pattern"].get(name, {}).get(step)
            if not cell:
                continue
            baseline = baselines[step]["p_up" if dirn == "LONG" else "p_down"]
            label, _ = verdict(cell, baseline, min_samples)
            if label in ("edge", "worse"):
                flagged.append((name, dirn, step))

    print("\n  Out-of-sample check " + "-" * 52)
    if not flagged:
        print("    Nothing cleared its base rate in the full sample, so")
        print("    there is nothing to hold out for.")
        return

    print("    A full-sample hit is ~1 of 60 tests; it only counts if it")
    print("    appears in both halves independently.")
    for name, dirn, step in flagged:
        row = split.get(name, {}).get(step)
        if row is None:
            continue
        label, detail = split_verdict(row, min_samples)
        mark = {"holds": "HOLDS", "fades": "fades",
                "noise": "noise", "insufficient": "insuf"}[label]
        parts = []
        for cell, baseline in row:
            if cell is None:
                parts.append(f"n=0 vs {baseline:.1%}")
            else:
                rate = cell["wins"] / cell["n"]
                parts.append(f"n={cell['n']} {rate:.1%} vs {baseline:.1%}")
        print(f"    {name:<22} {dirn:<6} +{step:<3} "
              f"{' | '.join(parts)}  {mark} ({detail})")


def pip_size(symbol):
    """Price move per pip for `symbol`."""
    known = config.PIP_SIZE_BY_PAIR.get(symbol)
    if known is not None:
        return known
    name = symbol.upper()
    if "XAU" in name or "GOLD" in name:
        return GOLD_PIP
    return config.DEFAULT_PIP_SIZE


def print_report(symbol, tf, bars, results, baselines, source, split=None,
                 min_samples=MIN_SAMPLES):
    """Human-readable table. Plain statements, no hype."""
    ps = pip_size(symbol)
    span = f"{bars.index[0]:%Y-%m-%d %H:%M} -> {bars.index[-1]:%Y-%m-%d %H:%M}"

    print(f"\nForexOrb backtest - {symbol} {tf}")
    print(f"  source   : {source}")
    print(f"  bars     : {len(bars)}  ({span} UTC)")
    print(f"  pip      : {ps} USD per pip")

    signals = results["signals"]
    total = sum(cell["n"] for cell in signals.values())
    print(f"  signals  : {total} evaluated outcomes across "
          f"{len(HORIZONS)} horizon(s)")

    print("\n  Base rate (must be beaten, not 50%):")
    for step in HORIZONS:
        base = baselines[step]
        print(f"    +{step:<3} n={base['n']:<6} "
              f"P(up)={base['p_up']:.1%}  P(down)={base['p_down']:.1%}")

    for step in HORIZONS:
        print(f"\n  -- horizon +{step} bar(s) " + "-" * 46)
        base = baselines[step]

        print(f"    {'name':<24} {'dir':<6} {'n':>5} {'win%':>6} "
              f"{'95% CI':>16} {'avg pips':>9} {'avg USD':>8}  verdict")
        _row_block(signals, step, base, ps, min_samples)

        print(f"\n    per-pattern (each pattern's own bias, on every bar "
              f"it appears):")
        for name in patterns.DIRECTIONAL:
            cells = results["per_pattern"].get(name)
            if not cells or step not in cells:
                continue
            dirn = "LONG" if patterns.bias_of(name) > 0 else "SHORT"
            baseline = base["p_up"] if dirn == "LONG" else base["p_down"]
            _print_row(name, dirn, cells[step], baseline, ps, min_samples)

    if split is not None:
        print_split(bars, results, baselines, split, min_samples)

    print("\n  Reminder: fills here are close-to-close. Spread, slippage and")
    print("  commission are not modelled yet (Phase 5). An edge that only")
    print("  clears the base rate by a fraction of the spread is not tradeable.\n")


def _row_block(signals, step, base, ps, min_samples):
    for dirn in ("LONG", "SHORT"):
        cell = signals.get((dirn, step))
        if not cell:
            continue
        baseline = base["p_up"] if dirn == "LONG" else base["p_down"]
        _print_row("ALL SIGNALS", dirn, cell, baseline, ps, min_samples)


def _print_row(name, dirn, cell, baseline, ps, min_samples=MIN_SAMPLES):
    n = cell["n"]
    rate = cell["wins"] / n if n else 0.0
    lo, hi = wilson_interval(cell["wins"], n) if n else (0.0, 1.0)
    avg_move = (cell["move"] / n) if n else 0.0
    avg_pips = (avg_move / ps) if ps else 0.0
    label, detail = verdict(cell, baseline, min_samples)
    mark = {"edge": "EDGE", "worse": "worse", "noise": "noise",
            "insufficient": "insuf"}[label]
    print(f"    {name:<24} {dirn:<6} {n:>5} {rate:>5.1%} "
          f"[{lo:>5.1%},{hi:>5.1%}] {avg_pips:>9.2f} {avg_move:>8.2f}  "
          f"{mark} ({detail})")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Walk-forward pattern backtest for ForexOrb.")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--tf", default="15m", choices=sorted(bars_mod.TIMEFRAMES))
    parser.add_argument("--prefer", default="mt5", choices=("mt5", "yfinance"))
    parser.add_argument("--refresh", action="store_true",
                        help="fetch the longest history available first, "
                             "then backtest what was stored")
    parser.add_argument("--json", metavar="PATH",
                        help="also write the full result set as JSON")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    args = parser.parse_args(argv)

    if args.refresh:
        try:
            fresh = bars_mod.fetch(args.symbol, args.tf, n=MAX_FETCH,
                                   prefer=args.prefer,
                                   period=bars_mod.MAX_PERIOD.get(args.tf))
            print(f"refreshed {args.symbol} {args.tf}: {len(fresh)} bars "
                  f"({fresh.index[0]:%Y-%m-%d} -> {fresh.index[-1]:%Y-%m-%d})")
        except bars_mod.BarSourceError as exc:
            print(f"refresh failed, using stored bars: {exc}", file=sys.stderr)

    frame, source = load_bars(args.symbol, args.tf, prefer=args.prefer)
    if frame is None or len(frame) <= patterns.WARMUP + max(HORIZONS):
        stored = 0 if frame is None else len(frame)
        print(f"not enough bars for {args.symbol} {args.tf}: {stored}",
              file=sys.stderr)
        if args.symbol.upper() != "GC=F":
            print("  stored bars are keyed by instrument; try "
                  "--symbol GC=F --prefer yfinance for the futures feed",
                  file=sys.stderr)
        return 2

    baselines = base_rates(frame, HORIZONS)
    results = run(frame, HORIZONS)
    split = split_check(frame, HORIZONS)
    print_report(args.symbol, args.tf, frame, results, baselines, source,
                 split=split, min_samples=args.min_samples)

    if args.json:
        payload = {
            "symbol": args.symbol,
            "tf": args.tf,
            "source": source,
            "bars": len(frame),
            "first": str(frame.index[0]),
            "last": str(frame.index[-1]),
            "pip_size": pip_size(args.symbol),
            "min_samples": args.min_samples,
            "baselines": {str(k): v for k, v in baselines.items()},
            "signals": {f"{d}|{s}": c for (d, s), c in results["signals"].items()},
            "per_pattern": {
                name: {str(s): c for s, c in cells.items()}
                for name, cells in results["per_pattern"].items()
            },
            "split": {
                name: {str(s): [{"cell": c, "baseline": b} for c, b in row]
                       for s, row in steps.items()}
                for name, steps in split.items()
            },
        }
        path = os.path.dirname(args.json)
        if path:
            os.makedirs(path, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        print(f"  wrote {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
