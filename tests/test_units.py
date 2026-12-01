"""Unit-agreement tests: the alerter, the backtester and the ledger must all
convert price through the same constant (ARCHITECTURE.md section 2).

Standalone runner; see tests/test_config.py for why pytest is not assumed.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import config  # noqa: E402


def test_alerter_and_backtester_agree():
    """Before the fix, forex_alert.pip_size and backtest.pip_size were
    separate functions with separate fallbacks."""
    import forex_alert
    assert forex_alert.tick_usd("GC=F") == config.tick_usd("GC=F")


def test_backtester_no_longer_sniffs_gold_by_name():
    """The GOLD_PIP workaround existed only because a broker name missed the
    dict and got 0.0001. The registry made the miss loud, so the sniff is gone."""
    import backtest
    assert not hasattr(backtest, "GOLD_PIP")
    assert not hasattr(backtest, "pip_size")
    # tick_of returns None instead of raising so an unregistered symbol prints
    # a dash in the ticks column rather than 0.00, which reads as a real zero.
    assert backtest.tick_of("GC=F") == 0.10
    assert backtest.tick_of("XAUUSD.m") is None


def test_broker_gold_symbol_resolves_instead_of_guessing():
    """XAUUSD is registered, so it resolves to the feed that actually serves
    it. An unregistered name must raise, never return a forex pipette."""
    assert config.tick_usd("XAUUSD") == 0.10
    try:
        config.tick_usd("XAUUSD.m")
    except config.UnknownInstrument:
        return
    raise AssertionError("unregistered broker symbol was given a unit")


def test_round_trip_cost_is_expressible_in_ticks():
    """The ledger's cost model is in USD; the alerter quotes ticks. One
    conversion function, so a report cannot compare 0.71 USD against a
    range in ticks without stating which is which."""
    import ledger
    assert abs(ledger.ROUND_TRIP_USD - 0.71) < 1e-9
    ticks = ledger.round_trip_ticks("GC=F")
    assert abs(ticks - 7.1) < 1e-6, ticks


def test_ledger_comment_no_longer_claims_a_second_unit():
    """The original contradiction: ledger.py:62 said "1 pt = 0.01 USD" while
    config said 0.10. The file must no longer assert a point size at all."""
    path = os.path.join(_ROOT, "ledger.py")
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    assert "1 pt = 0.01" not in src
    assert "1 point = 0.10" not in src or "config" in src


def test_alert_range_is_in_ticks_not_pips():
    """A 4150.00-4141.80 Asian range is 8.20 USD = 82 ticks at 0.10."""
    import forex_alert
    got = forex_alert.range_in_ticks("GC=F", 4150.00, 4141.80)
    assert abs(got - 82.0) < 0.05, got


def test_legacy_config_aliases_are_gone():
    """The aliases in Task 1 existed only so the tree kept importing while
    consumers moved. Leaving them behind re-creates the second source of truth
    this whole task exists to remove."""
    for name in ("PAIRS", "PAIR_LABELS", "PRICE_DECIMALS", "PIP_SIZE_BY_PAIR",
                 "DEFAULT_PIP_SIZE", "TIMEFRAME", "INTERVAL_MINUTES",
                 "HISTORY_PERIOD"):
        assert not hasattr(config, name), f"config.{name} is still a live alias"


def test_alerter_states_its_timeframe_instead_of_inheriting_it():
    """fetch_h1() and closed_candles() were pinned to one 1h window by three
    config constants. The registry has to be named explicitly now."""
    import inspect
    import forex_alert
    src = inspect.getsource(forex_alert)
    assert "config.tf_minutes" in src or "config.yf_args" in src


def test_alerter_window_is_unchanged_by_the_refactor():
    """The behaviour the rename must not disturb: still H1 bars, still 60
    minutes, still the 5d history the alerter has always asked for. If this
    drifts, every historical alerts.csv row becomes incomparable with the
    live stream and the base rate in ARCHITECTURE.md section 3 is void."""
    import forex_alert
    assert forex_alert.ALERT_TIMEFRAME == "1h"
    assert forex_alert.ALERT_INTERVAL == "1h"
    assert config.tf_minutes(forex_alert.ALERT_TIMEFRAME) == 60
    assert forex_alert.ALERT_HISTORY_PERIOD == "5d"


def test_alerter_polls_each_feed_once():
    """TARGETS holds GC=F and XAUUSD, but both are served by the GC=F feed.

    Iterating TARGETS would send two Telegram messages and write two CSV rows
    for one bar. Pre-registry config.PAIRS was ["GC=F"], so one entry is the
    behaviour this refactor must preserve, not a new choice.
    """
    assert config.feeds() == ["GC=F"], config.feeds()
    assert len(config.TARGETS) > len(config.feeds()), \
        "the dedupe is untested if no two targets share a feed"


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
