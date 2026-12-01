"""Regression tests for the config registries (Stage 1).

Runs two ways, deliberately, because pytest is not installed in this
project's virtualenv:

    python tests/test_config.py       # standalone runner, no pytest
    python -m pytest tests/           # if pytest is ever installed

Each check is a plain `test_*` function that raises AssertionError on
failure, so both runners see the same thing.
"""

import math
import os
import sqlite3
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import config  # noqa: E402

DB = os.path.join(_ROOT, "logs", "forex.db")


def _grid_cents(values):
    """GCD of every value expressed in whole cents.

    yfinance returns GC=F as float32, so raw prices carry ~0.0002 of
    representation error at the 4000 level. Rounding to cents first is what
    makes the grid measurable at all: a direct float comparison against
    0.10 matches only ~22% of stored values and would wrongly disprove the
    correct tick size.
    """
    g = 0
    for v in values:
        g = math.gcd(g, int(round(v * 100)))
        if g == 1:
            return 1
    return g


# -- price units -----------------------------------------------------------

def test_tick_usd_gc_is_a_tenth():
    assert config.tick_usd("GC=F") == 0.10


def test_price_decimals_is_derived_not_declared():
    """0.10 tick -> 2 decimals, matching the old PRICE_DECIMALS entry."""
    assert config.price_decimals("GC=F") == 2
    assert config.price_decimals("XAUUSD") == 2


def test_price_decimals_formula_matches_forex_conventions():
    """The derivation reproduces every convention the project used by hand.

    The epsilon is subtracted, not added: -log10(0.10) is exactly 1.0 and
    ceil() of an exact integer must stay on that integer. Rounding error in
    log10 goes the other way (-log10(0.0001) can come back as 3.9999999),
    which is what the epsilon is actually there to absorb.
    """
    for tick, want in ((0.10, 2), (0.01, 3), (0.001, 4), (0.0001, 5)):
        got = max(0, int(math.ceil(-math.log10(tick) - 1e-9)) + 1)
        assert got == want, (tick, got, want)


def test_unknown_instrument_has_no_silent_unit():
    """The bug this closes: a missed lookup fell through to 0.0001, a forex
    pipette, inflating every gold figure by ~1000x (see backtest.py:199)."""
    try:
        config.tick_usd("BTCUSD")
    except config.UnknownInstrument:
        return
    raise AssertionError("tick_usd returned a unit for an unregistered symbol")


def test_peers_have_no_tick_unit():
    """Peers enter analysis as returns, not as ticks. Asserting a tick size
    for a symbol nobody has measured would repeat the original mistake."""
    for peer in config.PEERS:
        try:
            config.tick_usd(peer)
        except config.UnknownInstrument:
            continue
        raise AssertionError(f"{peer} should not claim a verified tick size")


# -- timeframes ------------------------------------------------------------

def test_timeframe_keys_are_one_set():
    """Exact, because sorted() over the keys is otherwise ambiguous between
    the '1d' and '1D' spellings that the old three tables disagreed on."""
    assert sorted(config.TIMEFRAMES) == ["15m", "1D", "1h", "1m", "30m", "4h", "5m"]


def test_every_timeframe_is_fully_specified():
    for tf, spec in config.TIMEFRAMES.items():
        for field in ("minutes", "yf_interval", "yf_period", "max_period",
                      "mt5_name"):
            assert field in spec, (tf, field)
        assert spec["minutes"] > 0
        assert spec["mt5_name"].startswith("TIMEFRAME_")


def test_minutes_agree_with_yfinance_interval():
    """A 4h bar is fetched as 1h and resampled, so this is deliberately an
    exception rather than a general rule. If a future timeframe breaks it,
    the resampling must be declared, not discovered."""
    for tf, spec in config.TIMEFRAMES.items():
        if tf == "4h":
            continue
        want = {"m": 1, "h": 60, "d": 1440}[spec["yf_interval"][-1]]
        n = int(spec["yf_interval"][:-1])
        assert spec["minutes"] == n * want, tf


def test_unknown_timeframe_raises():
    try:
        config.tf_minutes("7m")
    except config.UnknownTimeframe:
        return
    raise AssertionError("tf_minutes accepted an unregistered timeframe")


def test_default_timeframe_is_registered():
    assert config.DEFAULT_TIMEFRAME in config.TIMEFRAMES
    assert config.DEFAULT_INSTRUMENT in config.INSTRUMENTS


def test_yfinance_history_caps_are_recorded():
    """ARCHITECTURE.md section 4: intraday depth is finite, which is the whole
    reason the archive exists."""
    assert config.yf_max_period("15m") == "60d"
    assert config.yf_max_period("1h") == "730d"
    assert config.yf_max_period("1D") == "max"


# -- the unit claim, proven from stored data --------------------------------

def test_tick_size_is_true_of_stored_bars():
    """The constant must describe the data, not the comment that drifted."""
    if not os.path.exists(DB):
        return  # no archive on this machine yet; nothing to prove against
    conn = sqlite3.connect(DB)
    try:
        rows = conn.execute(
            "SELECT o, h, l, c FROM bars WHERE symbol = 'GC=F'").fetchall()
    finally:
        conn.close()
    flat = [v for r in rows for v in r if v is not None]
    if len(flat) < 1000:
        return
    cents = _grid_cents(flat)
    assert cents == 10, (
        f"GC=F prices sit on a {cents / 100.0:.2f} USD grid, not 0.10 "
        f"(n={len(flat)}); config.tick_usd is wrong or the feed changed")


# -- transitional aliases ---------------------------------------------------

def test_transitional_aliases_agree_with_the_registry():
    """Old names must not become a second source of truth while they exist.
    This check is deleted together with the aliases in Task 3."""
    assert config.PAIRS == config.TARGETS
    assert config.PIP_SIZE_BY_PAIR["GC=F"] == config.tick_usd("GC=F")
    assert config.PRICE_DECIMALS["GC=F"] == config.price_decimals("GC=F")
    assert config.PAIR_LABELS["GC=F"] == config.label("GC=F")
    # The alerter is still hardcoded to 1h, so the aliases must reproduce that
    # behaviour verbatim: this task cannot change a live alert window.
    assert config.TIMEFRAME == "1h"
    assert config.INTERVAL_MINUTES == config.tf_minutes("1h") == 60
    assert config.HISTORY_PERIOD == "5d"


# -- the merged tables ------------------------------------------------------

def test_no_module_keeps_its_own_timeframe_table():
    """Three tables described one thing and disagreed on the default."""
    import bars
    import chart
    assert not hasattr(bars, "MAX_PERIOD"), "bars.py still owns a period table"
    assert not hasattr(bars, "TIMEFRAMES"), "bars.py still owns a timeframe table"
    assert not hasattr(chart, "TIMEFRAMES"), "chart.py still owns a timeframe table"
    assert not hasattr(bars, "DEFAULT_TIMEFRAME")
    assert not hasattr(chart, "DEFAULT_TIMEFRAME")


def test_gui_dropdown_is_a_subset_of_the_registry():
    import chart
    for tf in chart.TIMEFRAME_ORDER:
        assert tf in config.TIMEFRAMES, tf


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report, keep going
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
