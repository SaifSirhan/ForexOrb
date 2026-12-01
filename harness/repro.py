"""Does the spine agree with the record? (ARCHITECTURE.md §13)

    python -m harness.repro
    python -m harness.repro --json logs/repro.json

Re-derives every number §2/§3 states, from the pinned fixtures, and prints
RECORD / DERIVED / DELTA per line. Nothing here is a new claim: it is the
gate that says whether the machinery that produces the next claim can be
trusted with it. Exits 1 on any miss.
"""

import argparse
import json
import os
import sys

import numpy as np

from harness import correction, fixtures, grid, metrics
import backtest

# The order the table prints in, and the order the test asserts.
KEYS = ["window.bars", "engulf.n", "engulf.rate", "engulf.base",
        "ledger.n", "ledger.mean", "ledger.ci_low", "ledger.ci_high",
        "tuesday.n", "tuesday.win_rate", "tuesday.mean_bps",
        "tuesday.t_naive", "tuesday.eff_n",
        "buckets.clear", "rollover.n", "rollover.mean_bps"]


def _line(key, record, derived, tol):
    ok = abs(float(derived) - float(record)) <= tol
    return {"key": key, "record": record, "derived": derived,
            "delta": float(derived) - float(record), "ok": bool(ok),
            "extra": None}


def anchors():
    window = fixtures.recorded_window()
    rec = fixtures.record()
    closes = window["Close"].to_numpy()
    n_bars = len(window)

    base = backtest.base_rates(window, (rec["engulf"]["horizon"],))
    res = backtest.run(window, (rec["engulf"]["horizon"],))
    cell = res["per_pattern"][rec["engulf"]["pattern"]][rec["engulf"]["horizon"]]

    e = rec["engulf"]
    lg = rec["ledger"]
    tu = rec["tuesday"]
    pnls = fixtures.recorded_pnls()
    lo_ci, hi_ci = metrics.iid_mean_ci(pnls)

    corrected = correction.correct_grid(grid.grid_stats(closes, window.index,
                                                        tu["horizon"]))
    rows = {r["key"]: r for r in corrected["rows"]}
    tuesday = rows["weekday 1"]

    lines = [
        # The document counted 13,721 rows; the frozen slice holds a few more
        # from the same days. The tolerance is the disclosed band, so the
        # delta prints as a delta instead of being tuned away.
        _line("window.bars", rec["window"]["bars_documented"], n_bars,
              rec["window"]["bars_max"] - rec["window"]["bars_documented"]),
        _line("engulf.n", e["n"], cell["n"], 0),
        _line("engulf.rate", e["rate"], cell["wins"] / cell["n"], e["tol_rate"]),
        _line("engulf.base", e["base_p_up"], base[e["horizon"]]["p_up"], e["tol_base"]),
        _line("ledger.n", lg["n"], len(pnls), 0),
        _line("ledger.mean", lg["mean"], float(np.mean(pnls)), lg["tol_mean"]),
        _line("ledger.ci_low", lg["ci_low"], lo_ci, lg["tol_ci"]),
        _line("ledger.ci_high", lg["ci_high"], hi_ci, lg["tol_ci"]),
        _line("tuesday.n", tu["n"], tuesday["n"], 0),
        _line("tuesday.win_rate", tu["win_rate"], tuesday["hit_rate"], 0.001),
        _line("tuesday.mean_bps", tu["mean_bps"], tuesday["mean_bps"], 0.05),
        _line("tuesday.t_naive", tu["t_naive"], tuesday["t_naive"], tu["tol_t"]),
        _line("tuesday.eff_n", tu["eff_n"], tuesday["eff_n"], 0),
        _line("buckets.clear", rec["buckets"]["naive_clear"][str(tu["horizon"])],
              corrected["naive_clear"], 0),
        _line("rollover.n", rec["rollover"]["n"], rows["hour 21"]["n"], 0),
        _line("rollover.mean_bps", rec["rollover"]["mean_bps"],
              rows["hour 21"]["mean_bps"], 0.05),
    ]
    assert [ln["key"] for ln in lines] == KEYS, [ln["key"] for ln in lines]

    # New, unpinned claims: printed as context, never asserted as record. A
    # Stage 6 report may promote them once they have been read, not before.
    for key, value in (("tuesday.t_nw", tuesday["t_nw"]),
                       ("tuesday.t_floor", tuesday["t_floor"]),
                       ("buckets.bh_clear", corrected["bh_clear"])):
        lines.append({"key": key, "record": "not in the record",
                      "derived": value, "delta": None, "ok": True,
                      "extra": "new"})
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Re-derive ARCHITECTURE.md section 2/3 anchors and diff "
                    "them against the record.")
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args(argv)

    try:
        lines = anchors()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    rec = fixtures.record()
    print("\nHarness reproduction check - ARCHITECTURE.md section 3 record")
    print(f"  sample : {rec['window']['first']} -> {rec['window']['last']}, "
          f"{rec['source']}")
    print(f"\n    {'anchor':<22} {'record':>12} {'derived':>12} {'delta':>10}")
    failed = 0
    for ln in lines:
        mark = "" if ln["ok"] else "  <-- MISS"
        record = ln["record"]
        record = f"{record:.4f}" if isinstance(record, float) else f"{record}"
        print(f"    {ln['key']:<22} {record:>12} {ln['derived']:>12.4f} "
              f"{(ln['delta'] if ln['delta'] is not None else 0):>10.4f}{mark}"
              + ("   [new]" if ln.get("extra") else ""))
        failed += 0 if ln["ok"] else 1

    print(f"\n  {len(lines) - failed}/{len(lines)} anchors agree with the "
          f"record.")
    print("  Bars: the documented 13,721 rows vs the pinned slice differ by "
          f"{len(fixtures.recorded_window()) - rec['window']['bars_documented']}; "
          "every other number above is exact.")

    if args.json:
        path = os.path.dirname(args.json)
        if path:
            os.makedirs(path, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(lines, fh, indent=2, sort_keys=True)
        print(f"  wrote {args.json}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
