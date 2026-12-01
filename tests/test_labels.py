"""Triple-barrier labels (Stage 3).

Pure arithmetic over synthetic frames: no network, no live database, no
shared state. The one test that reads stored bars is the CLI smoke check in
test_cli_reports_the_class_distribution, and it degrades to a skip when the
archive is empty rather than failing on a machine that has never seeded.
"""

import os
import sys
import math
from datetime import datetime, timezone

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import ledger  # noqa: E402
import patterns  # noqa: E402
from labels import triple_barrier as tb  # noqa: E402


def _flat(n, level=4000.0, rng=10.0, o=None, c=None):
    """Arrays of `n` bars with a constant true range of exactly `rng`.

    High is level+rng/2, low is level-rng/2, open and close sit on level, so
    every bar's TR is max(rng, rng/2, rng/2) = rng and ATR(14) is `rng` from
    bar 14 onward. Hand-computable expectations depend on this.
    """
    o = level if o is None else o
    c = level if c is None else c
    return (np.array([o] * n, dtype=float),
            np.array([level + rng / 2] * n, dtype=float),
            np.array([level - rng / 2] * n, dtype=float),
            np.array([c] * n, dtype=float))


def test_atr_is_none_before_the_period():
    o, h, l, c = _flat(20)
    assert ledger.atr(h, l, c, ledger.ATR_PERIOD - 1) is None
    assert abs(ledger.atr(h, l, c, ledger.ATR_PERIOD) - 10.0) < 1e-9


def test_atr_of_a_flat_range_is_that_range():
    o, h, l, c = _flat(40, level=4000.0, rng=10.0)
    assert abs(ledger.atr(h, l, c, 30) - 10.0) < 1e-9


def test_atr_reads_no_bar_after_i():
    """The causality proof: appending a violent bar must not move an earlier
    ATR. This is ARCHITECTURE.md §13's lookahead test in its smallest form -
    f.compute(series[:i+1]) == f.compute(series)[i] - and it is the property
    that lets the same function run live and over history."""
    o, h, l, c = _flat(40)
    before = ledger.atr(h, l, c, 30)
    h_wide = np.append(h, 9000.0)
    l_wide = np.append(l, 1000.0)
    c_wide = np.append(c, 5000.0)
    assert ledger.atr(h_wide, l_wide, c_wide, 30) == before


def test_stop_level_still_uses_the_shared_atr():
    """The rename must not change the live path: ledger's own ATR stop is
    entry_px - ATR_MULT * atr, computed up to the signal bar."""
    o, h, l, c = _flat(40)
    i = 30
    stop = ledger._stop_level(ledger.STOP_ATR, None, "LONG", 4000.0,
                              o, h, l, c, i)
    assert abs(stop - (4000.0 - ledger.ATR_MULT * ledger.atr(h, l, c, i))) < 1e-9


def test_entry_and_exit_prices_are_the_live_fills():
    """Public names, unchanged arithmetic: entry worsens by half-spread plus
    slippage, exit worsens by half-spread, on the correct side."""
    cost = ledger.HALF_SPREAD + ledger.SLIPPAGE
    assert abs(ledger.entry_price(4000.0, "LONG") - (4000.0 + cost)) < 1e-12
    assert abs(ledger.entry_price(4000.0, "SHORT") - (4000.0 - cost)) < 1e-12
    assert abs(ledger.exit_price(4010.0, "LONG")
               - (4010.0 - ledger.HALF_SPREAD)) < 1e-12
    assert abs(ledger.exit_price(3990.0, "SHORT")
               - (3990.0 + ledger.HALF_SPREAD)) < 1e-12


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"[PASS] {name}", flush=True)

    print(f"\n{passed}/{len(tests)} passed", flush=True)
    if failed:
        print("failures:", flush=True)
        for name, exc in failed:
            print(f"  - {name}: {exc}", flush=True)
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
