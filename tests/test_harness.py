"""Stage 4 harness checks.

Hermetic by construction: the recorded GC=F 1h window and the 602 counted
trade P&Ls are pinned in tests/fixtures/, so no check touches logs/forex.db
or the network. That is what makes the §13 reproduction row a real gate — a
suite that reads a growing archive cannot reproduce a fixed number.

Standalone runner (no pytest in this environment): python tests/test_harness.py
"""

import json
import os
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

from harness import fixtures  # noqa: E402


def test_recorded_window_frame_contract():
    frame = fixtures.recorded_window()
    assert list(frame.columns) == ["Open", "High", "Low", "Close"], frame.columns
    assert str(frame.index.tz) == "UTC"
    assert frame.index.name == "time"
    assert frame.index.is_monotonic_increasing
    assert not frame.isna().any().any()
    assert (frame["High"] >= frame[["Open", "Close"]].max(axis=1)).all()
    assert (frame["Low"] <= frame[["Open", "Close"]].min(axis=1)).all()


def test_recorded_window_covers_the_recorded_sample():
    frame = fixtures.recorded_window()
    rec = fixtures.record()["window"]
    # The record quoted the archive as fetched; the pinned slice may hold a
    # few more rows from the same days. The band is the disclosure.
    assert rec["bars_min"] <= len(frame) <= rec["bars_max"], len(frame)
    assert str(frame.index[0].date()) == rec["first"]
    assert str(frame.index[-1].date()) == rec["last"]
    assert str(frame.index[-1].date()) <= "2026-10-08"


def test_recorded_pnls_are_the_guard3_sample():
    pnls = fixtures.recorded_pnls()
    rec = fixtures.record()["ledger"]
    assert len(pnls) == rec["n"]
    assert abs(float(np.mean(pnls)) - rec["mean"]) < 0.005
    assert all(isinstance(p, (int, float)) for p in pnls)


def test_record_holds_every_anchor_the_spec_names():
    rec = fixtures.record()
    for key in ("window", "engulf", "ledger", "tuesday", "buckets", "rollover"):
        assert key in rec, key
    assert set(rec["buckets"]["naive_clear"]) == {"1", "4", "12"}
    assert "source" in rec and "ARCHITECTURE" in rec["source"]


def test_missing_fixture_names_the_builder():
    # The loader must tell a fresh clone what to run, not just raise.
    with tempfile.TemporaryDirectory() as tmp:
        try:
            fixtures._load_window(os.path.join(tmp, "nope.csv.gz"))
        except FileNotFoundError as exc:
            assert "make_fixtures.py" in str(exc)
        else:
            raise AssertionError("expected FileNotFoundError")


def test_record_json_is_committed_readable():
    # record.json is hand-transcribed from the document, so it has to stay a
    # file a human can diff, not something only the builder can produce.
    with open(fixtures.RECORD_FILE, encoding="utf-8") as fh:
        rec = json.load(fh)
    assert rec["window"]["bars_documented"] == 13721
    assert rec["tuesday"]["n"] == 2813
    assert rec["rollover"]["n"] == 171


from harness import splits  # noqa: E402


def test_folds_are_contiguous_disjoint_and_in_order():
    folds = splits.walk_forward(1000, folds=4, min_train=200, purge=12)
    assert [f["fold"] for f in folds] == [0, 1, 2, 3]
    prev_end = None
    for f in folds:
        assert f["test"][0] < f["test"][-1]
        assert (np.diff(f["test"]) == 1).all(), "test blocks must be contiguous"
        if prev_end is not None:
            assert f["test"][0] == prev_end, "test blocks must tile the holdout"
        prev_end = f["test"][-1] + 1
        assert f["train"][-1] < f["test"][0], "train must precede test"


def test_train_windows_expand_walk_forward_style():
    folds = splits.walk_forward(1200, folds=5, min_train=300, purge=24)
    lengths = [len(f["train"]) for f in folds]
    assert lengths == sorted(lengths), lengths
    assert all(b > a for a, b in zip(lengths, lengths[1:])), lengths
    assert folds[-1]["test"][-1] == 1199, "last fold holds out to the end"
    assert all(len(f["train"]) >= 1 for f in folds), "no fold trains on nothing"


def test_zero_purge_leaks_the_label_window():
    folds = splits.walk_forward(1000, folds=4, min_train=200, purge=0)
    overlaps = [splits.label_overlap(f["train"], f["test"], 12) for f in folds]
    # The last 12 training rows each answer with a bar inside the test block.
    assert overlaps == [12, 12, 12, 12], overlaps


def test_partial_purge_leaks_exactly_the_rows_it_omits():
    for purge in (0, 4, 8, 11):
        folds = splits.walk_forward(2000, folds=5, min_train=400, purge=purge)
        leaks = [splits.label_overlap(f["train"], f["test"], 12) for f in folds]
        assert leaks == [12 - purge] * 5, (purge, leaks)


def test_purge_equal_to_the_horizon_removes_every_overlap():
    for horizon in (1, 4, 12, 24):
        folds = splits.walk_forward(2000, folds=5, min_train=400, purge=horizon)
        assert [splits.label_overlap(f["train"], f["test"], horizon)
                for f in folds] == [0] * 5, horizon


def test_embargo_leaves_an_empty_gap_of_the_requested_width():
    for embargo in (0, 40):
        folds = splits.walk_forward(1000, folds=3, min_train=200, purge=12,
                                    embargo=embargo)
        for f in folds:
            assert f["gap"] == 12 + embargo
            assert f["train"][-1] + 1 + f["gap"] == f["test"][0]
            dead = set(range(f["train"][-1] + 1, f["test"][0]))
            assert len(dead) == f["gap"]
            assert dead.isdisjoint(f["train"]) and dead.isdisjoint(f["test"])


def test_embargo_buys_its_gap_from_the_holdout_not_from_train():
    a = splits.walk_forward(1000, folds=3, min_train=200, purge=12)
    b = splits.walk_forward(1000, folds=3, min_train=200, purge=12, embargo=40)
    # min_train is a floor, so the widening gap pushes the test blocks right
    # and shrinks the total holdout rather than truncating the first train.
    assert a[0]["train"][-1] == b[0]["train"][-1] == 199
    assert b[0]["gap"] == 52 and a[0]["gap"] == 12
    assert sum(len(f["test"]) for f in b) < sum(len(f["test"]) for f in a)
    assert a[-1]["test"][-1] == b[-1]["test"][-1] == 999


def test_impossible_geometry_raises_naming_the_numbers():
    for kwargs in ({"n": 50, "folds": 5, "min_train": 200},
                   {"n": 293, "folds": 5, "min_train": 290},
                   {"n": 0, "folds": 2, "min_train": 1},
                   {"n": 500, "folds": 0, "min_train": 10},
                   {"n": 500, "folds": 2, "min_train": 0},
                   {"n": 500, "folds": 2, "min_train": 10, "purge": -1}):
        try:
            splits.walk_forward(**kwargs)
        except ValueError as exc:
            assert str(kwargs["n"]) in str(exc) or "folds" in str(exc), exc
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_describe_reports_the_gap_a_reader_could_audit():
    f = splits.walk_forward(900, folds=3, min_train=150, purge=12, embargo=6)[0]
    text = splits.describe(f)
    assert "train=" in text and "test=" in text and "gap=18" in text


import math  # noqa: E402
import types  # noqa: E402

import ledger  # noqa: E402
from harness import grid, metrics  # noqa: E402


def test_zero_is_a_miss_not_a_win():
    # backtest.outcome scores `signed > 0`, so a flat bar is not a win.
    assert metrics.hit_rate(np.array([1.0, 0.0, -1.0])) == 1.0 / 3.0
    assert metrics.hit_rate([0.0, 0.0]) == 0.0


def test_effective_n_matches_the_recorded_shrinkage():
    assert metrics.effective_n(2813, 12) == 2813 // 12 == 234
    assert metrics.effective_n(29, 1) == 29
    assert metrics.effective_n(5, 12) == 1


def test_profit_factor_and_drawdown_agree_with_the_ledger():
    pnls = fixtures.recorded_pnls()
    ours = {"pf": metrics.profit_factor(pnls),
            "dd": metrics.max_drawdown(pnls),
            "wr": metrics.hit_rate(pnls)}
    trades = [types.SimpleNamespace(pnl=p, prior_status=None, exit_ts=1_700_000_000 + k)
              for k, p in enumerate(pnls)]
    theirs = ledger.stats(trades, only_counted=True)
    assert math.isclose(ours["pf"], theirs["profit_factor"], rel_tol=1e-9)
    assert math.isclose(ours["dd"], theirs["max_drawdown"], rel_tol=1e-9)
    assert math.isclose(ours["wr"], theirs["win_rate"], rel_tol=1e-9)


def test_iid_interval_defers_to_the_ledger():
    # One bootstrap for the live number, not two that can drift apart.
    pnls = fixtures.recorded_pnls()[:200]
    assert metrics.iid_mean_ci(pnls, n_boot=500, seed=3) == \
        ledger.expectancy_interval(pnls, n_boot=500, seed=3)
    assert metrics.iid_mean_ci is ledger.expectancy_interval


def test_block_bootstrap_widens_when_the_overlap_is_real():
    # The case the module exists for, built rather than asserted: 12-bar
    # returns of a random walk share 11 of 12 bars with their neighbour, so an
    # iid resample pulls each shock apart and reports the tighter interval.
    # Two independent corrections must then agree - HAC analytically, blocks
    # by resampling - or neither is trustworthy.
    rng = np.random.default_rng(5)
    h, n = 12, 20000
    prices = np.cumsum(rng.normal(size=n + h))
    fwd = prices[h:] - prices[:-h]
    lo_i, hi_i = metrics.iid_mean_ci(fwd, n_boot=2000, seed=0)
    lo_b, hi_b = metrics.block_mean_ci(fwd, block=h, n_boot=2000, seed=0)
    width_iid = hi_i - lo_i
    width_block = hi_b - lo_b
    ratio = width_block / width_iid
    assert ratio > 1.5, ratio
    se_naive = fwd.std(ddof=1) / math.sqrt(len(fwd))
    se_nw, used = metrics.newey_west_se(fwd, lags=h - 1)
    assert used == h - 1
    assert abs(se_nw / se_naive - ratio) / ratio < 0.25, (se_nw / se_naive, ratio)
    # Both intervals are seeded and stable, so a report can cite them twice.
    assert metrics.block_mean_ci(fwd, block=h, n_boot=2000, seed=0) == (lo_b, hi_b)


def test_block_bootstrap_is_reproducible_from_its_seed():
    vals = list(np.repeat([1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0], 5))
    a = metrics.block_mean_ci(vals, block=5, n_boot=300, seed=11)
    b = metrics.block_mean_ci(vals, block=5, n_boot=300, seed=11)
    assert a == b, (a, b)
    # A block of 1 with no wrap-around is an iid resample of the same length,
    # so the two intervals must land in the same place within seed noise.
    lo1, hi1 = metrics.block_mean_ci(vals, block=1, n_boot=4000, seed=11)
    lo0, hi0 = metrics.iid_mean_ci(vals, n_boot=4000, seed=11)
    assert abs(lo1 - lo0) < 0.3 and abs(hi1 - hi0) < 0.3, ((lo0, hi0), (lo1, hi1))


def test_newey_west_moves_with_the_sign_of_the_autocorrelation():
    # Blocks of 4 identical values: lag-1 products are positive (within a
    # block) far more often than negative, so a lag-1 HAC SE must widen.
    pos = np.repeat([1.0, -1.0, 2.0, -2.0, 3.0, -3.0], 4)
    se_naive = pos.std(ddof=1) / math.sqrt(len(pos))
    se_wide, used = metrics.newey_west_se(pos, lags=1)
    assert used == 1
    assert se_wide > se_naive, "positive serial correlation must widen the SE"
    _, used3 = metrics.newey_west_se(pos, lags=3)
    assert used3 == 3

    alt = np.array([1.0, -1.0] * 24)
    se_narrow, _ = metrics.newey_west_se(alt, lags=1)
    assert se_narrow < alt.std(ddof=1) / math.sqrt(len(alt)), \
        "an alternating series is anti-correlated; the SE must narrow"


def test_newey_west_matches_the_closed_form_on_ar1():
    # For AR(1) with coefficient rho, the infinite-lag HAC variance of the
    # mean is sigma^2/n * (1+rho)/(1-rho). A long sample must approach it.
    rng = np.random.default_rng(7)
    rho, n = 0.5, 200_000
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for k in range(1, n):
        x[k] = rho * x[k - 1] + e[k]
    se_hac, _ = metrics.newey_west_se(x, lags=200)
    se_iid = x.std(ddof=1) / math.sqrt(n)
    theory = math.sqrt((1 + rho) / (1 - rho))
    assert abs(se_hac / se_iid - theory) / theory < 0.05, (se_hac / se_iid, theory)


def test_lags_default_to_one_less_than_the_horizon():
    vals = np.array([0.5, -0.2, 0.9, 0.1, -0.6, 0.3, 0.4, -0.1] * 4)
    s12 = metrics.fast_stats(vals, horizon=12)
    assert s12["lags"] == 11
    assert s12["eff_n"] == len(vals) // 12 == 2
    # lags can never exceed n-1, or the kernel would read past the sample.
    assert metrics.newey_west_se(vals, lags=999)[1] == len(vals) - 1
    # A non-overlapping series needs no correction, so the two SEs are one
    # number. This is the identity that proves the kernel is doing work at
    # h>1 rather than rescaling everything.
    s1 = metrics.fast_stats(vals, horizon=1)
    assert s1["lags"] == 0
    assert math.isclose(s1["se_nw"], s1["se_naive"], rel_tol=1e-12)
    assert math.isclose(s1["t_nw"], s1["t_naive"], rel_tol=1e-12)


def test_fast_stats_reproduces_the_recorded_naive_t():
    # §3 trap 1 measured Tuesday +12h as n=2813, +14.25 bps, naive t=7.70.
    frame = fixtures.recorded_window()
    closes = frame["Close"].to_numpy()
    fwd = np.array(grid.forward(closes, 12))
    masks = dict(grid.bucket_masks(frame.index, warmup=12, n=len(frame)))
    s = metrics.fast_stats(fwd[masks["weekday 1"]], horizon=12)
    rec = fixtures.record()["tuesday"]
    assert s["n"] == rec["n"]
    assert abs(s["mean"] * 1e4 - rec["mean_bps"]) < 0.05
    assert abs(s["t_naive"] - rec["t_naive"]) < rec["tol_t"]
    assert abs(s["hit_rate"] - rec["win_rate"]) < 0.001
    # The whole point of the module: the corrected t is far smaller.
    assert s["t_nw"] < rec["t_naive"] / 2, s["t_nw"]
    assert s["eff_n"] == rec["eff_n"]


def test_grid_covers_24_hours_and_5_weekdays():
    frame = fixtures.recorded_window()
    masks = grid.bucket_masks(frame.index, warmup=12, n=len(frame))
    assert len(masks) == 29
    hours = [k for k, _ in masks if k.startswith("hour ")]
    days = [k for k, _ in masks if k.startswith("weekday ")]
    assert len(hours) == 24 and len(days) == 5
    rows = grid.grid_stats(frame["Close"].to_numpy(), frame.index, 12)
    rec = fixtures.record()["buckets"]
    assert len(rows) == rec["m"]
    assert sum(1 for r in rows if r["p_naive"] < 0.05) == rec["naive_clear"]["12"]
    assert all(r["n"] >= 1 for r in rows)


def test_grid_drops_the_warmup_and_the_unmeasurable_tail():
    frame = fixtures.recorded_window()
    rows = {r["key"]: r for r in grid.grid_stats(frame["Close"].to_numpy(),
                                                 frame.index, 12)}
    assert rows["hour 21"]["n"] == fixtures.record()["rollover"]["n"]
    assert abs(rows["hour 21"]["mean_bps"] - fixtures.record()["rollover"]["mean_bps"]) < 0.5
    # Weekdays have ~5x the rows of one hour; if the tail were not trimmed
    # the two would be inconsistent with the record.
    assert abs(rows["weekday 1"]["n"] - 2813) < 20


def test_summary_adds_the_intervals_without_changing_fast_stats():
    pnls = fixtures.recorded_pnls()
    s = metrics.summary(pnls, horizon=12, n_boot=400, seed=0)
    fast = metrics.fast_stats(pnls, horizon=12)
    for key in ("n", "mean", "t_naive", "p_naive", "t_nw", "eff_n", "hit_rate"):
        assert s[key] == fast[key], key
    lo_i, hi_i = s["ci_iid"]
    lo_b, hi_b = s["ci_block"]
    assert lo_i < s["mean"] < hi_i and lo_b < s["mean"] < hi_b
    # Which interval is wider is a property of the data, not a rule. Measured
    # on the 602 pinned trades the block CI is 0.90x the iid width, because a
    # trade series ordered by exit time carries almost no serial dependence
    # (lag-1 autocorrelation -0.105, every other lag within noise) - there is
    # nothing for blocks to preserve. Asserting they agree, not that one wins.
    ratio = (hi_b - lo_b) / (hi_i - lo_i)
    assert 0.5 < ratio < 2.0, (s["ci_iid"], s["ci_block"], ratio)
    assert s["n_boot"] == 400 and s["seed"] == 0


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
