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


def _arrays(n=60, **kw):
    return _flat(n, **kw)


def test_flat_market_is_a_loss_because_costs_are_inside_the_label():
    """The single most important property in this file. Nothing moved, so the
    trade returns exactly the round trip to the spread and slippage. A label
    that reads this as a scratch (-0 rather than -1) is what made the old
    system look better than it was."""
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["ok"] is True
    assert res["reason"] == "time"
    assert res["label"] == -1
    assert abs(res["net"] + ledger.ROUND_TRIP_USD) < 1e-9
    assert res["exit_i"] == 20 + tb.HORIZON_DEFAULT
    assert res["bars_held"] == tb.HORIZON_DEFAULT - 1


def test_entry_is_the_next_bar_open():
    """Bar i is the decision; the fill is bar i+1's open. Anchoring barriers
    at the open rather than the close of the signal bar is the difference
    between a trade you could have taken and a chart you admire."""
    o, h, l, c = _arrays()
    o = o.copy()
    o[21] = 4100.0
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert abs(res["entry_px"] - (4100.0 + ledger.HALF_SPREAD + ledger.SLIPPAGE)) < 1e-9
    assert res["entry_i"] == 21


def test_target_hit_first_is_a_win():
    o, h, l, c = _arrays()
    h = h.copy()
    h[22] = 4050.0                      # clears tp = 4010.43
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "tp"
    assert res["label"] == 1
    assert res["exit_i"] == 22
    assert abs(res["net"] - (tb.K_DEFAULT * 10.0 - ledger.HALF_SPREAD)) < 1e-9


def test_stop_hit_first_is_a_loss():
    o, h, l, c = _arrays()
    l = l.copy()
    l[23] = 3950.0                      # clears sl = 3990.43
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "sl"
    assert res["label"] == -1
    assert res["exit_i"] == 23
    assert abs(res["net"] + (tb.STOP_MULT * 10.0 + ledger.HALF_SPREAD)) < 1e-9


def test_one_bar_touching_both_levels_is_scored_as_the_stop():
    """Order inside a bar is unobservable. Assuming the good fill would
    inflate every label in exactly the direction a researcher wants, so the
    pessimistic branch is the default and the count stays visible."""
    o, h, l, c = _arrays()
    h = h.copy(); l = l.copy()
    h[22] = 4050.0
    l[22] = 3950.0
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "sl"
    assert res["ambiguous"] is True
    assert res["label"] == -1
    assert abs(res["net"] + (tb.STOP_MULT * 10.0 + ledger.HALF_SPREAD)) < 1e-9


def test_short_mirrors_the_barriers():
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, 20, "SHORT")
    assert abs(res["entry_px"] - (4000.0 - ledger.HALF_SPREAD - ledger.SLIPPAGE)) < 1e-9
    assert res["reason"] == "time"
    assert abs(res["net"] + ledger.ROUND_TRIP_USD) < 1e-9

    l = l.copy()
    l[22] = 3950.0                      # clears the short target 3990.43 - 10
    res = tb.label_at(o, h, l, c, 20, "SHORT")
    assert res["reason"] == "tp"
    assert res["label"] == 1


def test_touch_of_a_target_too_small_to_cover_costs_is_not_a_win():
    """label is the sign of NET, so a target inside the spread is a loss."""
    o, h, l, c = _arrays()
    h = h.copy()
    h[22] = 4005.0                      # k=0.02 -> tp = 4000.63, touched
    res = tb.label_at(o, h, l, c, 20, "LONG", k=0.02)
    assert res["reason"] == "tp"
    assert res["label"] == -1
    assert res["net"] < 0


def test_exactly_break_even_is_neither_a_win_nor_a_loss():
    """The sign rule has three branches, and the zero one matters: a trade
    that returns precisely the costs is not evidence of anything."""
    res = tb._finish(i=0, side="LONG", entry_i=1, entry_px=0.0, o=[0.0, 0.0],
                     exit_i=2, raw=ledger.ROUND_TRIP_USD, reason="tp",
                     ambiguous=False, atr=1.0)
    assert res["label"] == 0
    assert res["net"] == 0.0


def test_no_label_inside_the_atr_warmup():
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, ledger.ATR_PERIOD - 1, "LONG")
    assert res["ok"] is False
    assert res["reason"] == "no_atr"


def test_no_label_when_the_horizon_runs_past_the_data():
    """A candidate whose outcome is not yet knowable must not be labelled
    neutral. Stage 4's walk-forward splits depend on `ok=False` being the only
    honest answer for a trailing window."""
    o, h, l, c = _arrays(n=30)
    res = tb.label_at(o, h, l, c, 20, "LONG", horizon=24)
    assert res["ok"] is False
    assert res["reason"] == "short"


def test_net_is_always_gross_minus_the_round_trip():
    for side in ("LONG", "SHORT"):
        for k in (0.02, 1.0, 2.5):
            o, h, l, c = _arrays()
            res = tb.label_at(o, h, l, c, 20, side, k=k)
            assert res["ok"] is True
            assert abs(res["net"] - (res["gross"] - ledger.ROUND_TRIP_USD)) < 1e-9, (side, k)


def test_unknown_side_raises():
    """A typo read as SHORT would flip every label in the file."""
    o, h, l, c = _arrays()
    try:
        tb.label_at(o, h, l, c, 20, "BUY")
    except ValueError:
        return
    raise AssertionError("expected ValueError for an unrecognised side")


def _frame(rows, start="2026-01-05 00:00", minutes=60):
    """A contract-valid frame from (o, h, l, c) tuples. `rows` may be
    shorter than the label horizon, which is how the tail tests work."""
    idx = pd.date_range(start, periods=len(rows), freq=f"{minutes}min",
                        tz="UTC")
    return pd.DataFrame({"Open": [r[0] for r in rows],
                         "High": [r[1] for r in rows],
                         "Low": [r[2] for r in rows],
                         "Close": [r[3] for r in rows]}, index=idx)


def _flat_rows(n, level=4000.0, rng=10.0):
    return [(level, level + rng / 2, level - rng / 2, level) for _ in range(n)]


def test_label_frame_arrays_match_the_input_length():
    lab = tb.label_frame(_frame(_flat_rows(50)), "LONG")
    for key in ("ok", "label", "net", "reason", "exit_i", "bars_held",
                "elapsed_h"):
        assert len(lab[key]) == 50, key


def test_label_frame_marks_the_unusable_bars_by_reason():
    """Warmup bars and the trailing horizon are both unusable, for different
    reasons, and neither is allowed to look like a neutral time exit."""
    frame = _frame(_flat_rows(40))
    lab = tb.label_frame(frame, "LONG", horizon=10)
    assert not lab["ok"][:ledger.ATR_PERIOD].any()
    assert set(lab["reason"][:ledger.ATR_PERIOD]) == {tb.REASON_NO_ATR}
    assert not lab["ok"][-10:].any()
    assert set(lab["reason"][-10:]) == {tb.REASON_SHORT}
    assert lab["ok"][ledger.ATR_PERIOD:-10].all()


def test_label_frame_matches_label_at():
    frame = _frame(_flat_rows(45))
    o, h, l, c = patterns.as_arrays(frame)
    lab = tb.label_frame(frame, "SHORT", k=1.5, horizon=12)
    for i in (ledger.ATR_PERIOD, 25, len(frame) - 13):
        res = tb.label_at(o, h, l, c, i, "SHORT", k=1.5, horizon=12)
        assert lab["label"][i] == res["label"], i
        assert lab["reason"][i] == res["reason"], i
        assert abs(lab["net"][i] - res["net"]) < 1e-12, i


def test_elapsed_hours_follow_the_clock_not_the_bar_count():
    """Gold does not trade on weekends. A label that holds one bar after the
    fill can sit open for days, and Stage 7's report has to be able to say so.
    This test exists because bar-count arithmetic is silent about it.

    Rows 0-15 are hourly from Mon 2026-01-05 00:00 to 15:00; rows 16-17 jump
    to Fri 2026-01-09 00:00 and 01:00. The signal at bar 14 fills at 15:00 and
    closes at the next-but-one row, so one bar held is 81 hours elapsed."""
    rows = _flat_rows(18)
    idx = pd.date_range("2026-01-05 00:00", periods=16, freq="h", tz="UTC")
    idx = idx.append(pd.DatetimeIndex(
        ["2026-01-09 00:00", "2026-01-09 01:00"], tz="UTC"))
    frame = pd.DataFrame({"Open": [r[0] for r in rows],
                          "High": [r[1] for r in rows],
                          "Low": [r[2] for r in rows],
                          "Close": [r[3] for r in rows]}, index=idx)
    lab = tb.label_frame(frame, "LONG", horizon=2)
    assert bool(lab["ok"][14]) is True
    assert lab["exit_i"][14] == 16
    assert lab["bars_held"][14] == 1
    assert abs(lab["elapsed_h"][14] - 81.0) < 1e-9
    assert abs(lab["elapsed_h"][15] - 1.0) < 1e-9    # an ordinary hourly hold


def test_meta_stamps_the_provenance():
    lab = tb.label_frame(_frame(_flat_rows(40)), "LONG", symbol="GC=F")
    assert lab["meta"]["cost_version"] == ledger.cost_model_version()
    assert lab["meta"]["symbol"] == "GC=F"
    assert lab["meta"]["k"] == tb.K_DEFAULT
    assert lab["meta"]["horizon"] == tb.HORIZON_DEFAULT


def test_summarize_accounts_for_every_bar():
    lab = tb.label_frame(_frame(_flat_rows(60)), "LONG")
    s = tb.summarize(lab)
    assert s["n_bars"] == 60
    assert s["n_usable"] + s["n_unusable"] == 60
    assert sum(v["n"] for v in s["by_reason"].values()) == s["n_usable"]
    assert s["unusable_by"][tb.REASON_NO_ATR] == ledger.ATR_PERIOD
    assert s["unusable_by"][tb.REASON_SHORT] == tb.HORIZON_DEFAULT
    # A flat series never leaves the range, so every resolved label is a
    # time-barrier loss of exactly the round trip.
    assert s["by_reason"]["time"]["n"] == s["n_usable"]
    assert abs(s["by_reason"]["time"]["mean_net"] + ledger.ROUND_TRIP_USD) < 1e-9
    assert s["ambiguous"] == 0


def test_forward_returns_are_exact_log_returns():
    c = [100.0, 110.0, 121.0, 100.0]
    out = tb.forward_returns(np.array(c), horizons=(1, 2))
    assert abs(out[1][0] - math.log(110.0 / 100.0)) < 1e-12
    assert abs(out[2][0] - math.log(121.0 / 100.0)) < 1e-12
    assert abs(out[1][2] - math.log(100.0 / 121.0)) < 1e-12


def test_forward_returns_align_to_the_signal_bar():
    """out[h][i] is what happens h bars *after* bar i. The tail has no
    answer, and it must read NaN rather than a stale or zero value."""
    out = tb.forward_returns(np.arange(1.0, 11.0), horizons=(3,))
    assert len(out[3]) == 10
    assert math.isnan(out[3][7]) and math.isnan(out[3][9])
    assert not math.isnan(out[3][6])
    assert abs(out[3][6] - math.log(10.0 / 7.0)) < 1e-12


def test_forward_returns_accept_a_frame():
    out = tb.forward_returns(_frame(_flat_rows(20)), horizons=(1,))
    assert len(out[1]) == 20
    assert abs(out[1][5]) < 1e-12          # flat closes -> zero log return


def test_forward_returns_tolerate_a_bad_row():
    """An archived close of 0 or less is corrupt data, not a domain error at
    2am. NaN propagates so the harness drops the bar instead of crashing or
    reporting -inf as a colossal loss."""
    out = tb.forward_returns(np.array([100.0, 0.0, 110.0, 120.0]),
                             horizons=(1, 2))
    assert math.isnan(out[1][0])          # the target close is corrupt
    assert math.isnan(out[1][1])          # the base close is corrupt
    assert math.isnan(out[2][1])
    assert abs(out[1][2] - math.log(120.0 / 110.0)) < 1e-12


def test_forward_returns_reproduce_the_existing_base_rate():
    """Guard against the drift ARCHITECTURE.md §3 was written about: two
    definitions of "did it go up" that quietly disagree. The sign of a log
    return over the same window backtest.base_rates counts must give that
    function's p_up exactly, on the same bars."""
    import backtest
    rows = []
    for i in range(120):
        mid = 4000.0 + 30.0 * math.sin(i / 5.0)
        rows.append((mid, mid + 2.0, mid - 2.0, mid))
    frame = _frame(rows)
    expected = backtest.base_rates(frame, [4])[4]
    r = tb.forward_returns(frame, horizons=(4,))[4]
    c = patterns.as_arrays(frame)[3]
    ups = total = 0
    for i in range(patterns.WARMUP, len(frame) - 4):
        total += 1
        if r[i] > 0:
            ups += 1
    assert total == expected["n"], (total, expected["n"])
    assert abs(ups / total - expected["p_up"]) < 1e-12
    assert 0.2 < expected["p_up"] < 0.8       # not a degenerate all-ups frame
    assert abs(math.log(c[13] / c[9]) - r[9]) < 1e-12


def test_cli_reports_the_class_distribution():
    """Runs the labeler against whatever is in logs/forex.db and checks the
    shape of the report, not its numbers - the numbers belong in the commit
    message, where a human can read them."""
    frame, source = None, None
    try:
        import backtest
        frame, source = backtest.load_bars("GC=F", "1h")
    except Exception:  # noqa: BLE001 - no feed, no DB, no pandas: not this test's job
        print("  [skip] cli: no bars reachable")
        return
    if frame is None or len(frame) < tb.HORIZON_DEFAULT + ledger.ATR_PERIOD + 5:
        print("  [skip] cli: archive too short to label")
        return
    lab = tb.label_frame(frame, "LONG")
    s = tb.summarize(lab)
    assert s["n_usable"] > 0
    assert s["n_usable"] + s["n_unusable"] == s["n_bars"]
    assert sum(v["n"] for v in s["by_reason"].values()) == s["n_usable"]
    assert lab["meta"]["cost_version"] == ledger.cost_model_version()
    assert source in ("sqlite", "network")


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
