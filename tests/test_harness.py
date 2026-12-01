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
    # Each case names the phrase that tells a caller which knob is wrong, so a
    # passing assert cannot be an accident of the number appearing elsewhere.
    for kwargs, want in (
        ({"n": 50, "folds": 5, "min_train": 200}, "n=50 leaves no test block"),
        ({"n": 293, "folds": 5, "min_train": 290}, "cannot split into 5 test blocks"),
        ({"n": 0, "folds": 2, "min_train": 1}, "n=0 leaves no test block"),
        ({"n": 500, "folds": 0, "min_train": 10}, "folds must be >= 1"),
        ({"n": 500, "folds": 2, "min_train": 0}, "min_train >= 1"),
        ({"n": 500, "folds": 2, "min_train": 10, "purge": -1}, "non-negative"),
    ):
        try:
            splits.walk_forward(**kwargs)
        except ValueError as exc:
            assert want in str(exc), (kwargs, str(exc))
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


from harness import correction  # noqa: E402


def test_bh_worked_example():
    # m=6, alpha=0.05: step-up thresholds are i/6*0.05 = 0.0083, 0.0167,
    # 0.025, 0.033, 0.042, 0.05 -> ranks 1 and 2 pass, rank 3 (p=0.039) does
    # not, and nothing above it is rescued.
    p = [0.001, 0.008, 0.039, 0.041, 0.42, 0.60]
    out = correction.benjamini_hochberg(p)
    assert out["n_rejected"] == 2 and out["max_rank"] == 2
    assert out["rejected"][:2] == [True, True]
    assert out["rejected"][2:] == [False] * 4
    assert math.isclose(out["qvalues"][0], 0.006, rel_tol=1e-9)
    assert math.isclose(out["qvalues"][1], 0.024, rel_tol=1e-9)


def test_bh_qvalues_are_monotone_in_p():
    p = [0.5, 0.01, 0.2, 0.04, 0.041]
    out = correction.benjamini_hochberg(p)
    pairs = sorted(zip(p, out["qvalues"]))
    assert [q for _, q in pairs] == sorted(q for _, q in pairs), pairs


def test_single_pvalue_and_extremes():
    assert correction.benjamini_hochberg([0.04])["rejected"] == [True]
    assert correction.benjamini_hochberg([0.06])["rejected"] == [False]
    assert correction.benjamini_hochberg([])["n_rejected"] == 0
    for bad in (-0.1, 1.5):
        try:
            correction.benjamini_hochberg([0.5, bad])
        except ValueError as exc:
            assert "0..1" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_bh_step_up_rescues_every_smaller_rank():
    # m=4, alpha=0.05: step-up thresholds are 0.0125/0.025/0.0375/0.05, so
    # ranks 1-3 fail their own threshold and rank 4 (p=0.05) passes. BH is
    # step-up, not per-row: rejecting rank 4 rejects all four.
    out = correction.benjamini_hochberg([0.02, 0.03, 0.04, 0.05])
    assert out["max_rank"] == 4
    assert out["rejected"] == [True] * 4, out
    assert all(math.isclose(q, 0.05, rel_tol=1e-9) for q in out["qvalues"])


def test_bh_isolates_a_single_genuine_rank():
    # p=0.001 is the only row under 0.0125, and no larger rank passes, so
    # exactly one rejection survives.
    out = correction.benjamini_hochberg([0.001, 0.5, 0.9, 0.95])
    assert out["max_rank"] == 1
    assert out["rejected"] == [True, False, False, False], out
    assert math.isclose(out["qvalues"][0], 0.004, rel_tol=1e-9)


def test_bh_input_order_is_preserved_and_ties_are_stable():
    out = correction.benjamini_hochberg([0.4, 0.001, 0.001, 0.9])
    assert out["rejected"] == [False, True, True, False], out
    # The two tied rows get the same q, and it is the conservative one:
    # 0.001 * 4 / 2, not / 1.
    assert math.isclose(out["qvalues"][1], 0.002, rel_tol=1e-9)
    assert out["qvalues"][1] == out["qvalues"][2]


def test_bonferroni_floor_rises_with_the_number_of_trials():
    t29 = correction.bonferroni_t_floor(29, 2800)
    t1 = correction.bonferroni_t_floor(1, 2800)
    assert t29 > t1 > 1.95
    # z at 1 - 0.05/58 = 0.999138 is 3.134, so the t answer sits just above it.
    assert abs(t29 - 3.137) < 0.01, t29
    # A thin bucket needs more than the big one for the same claim.
    assert correction.bonferroni_t_floor(29, 170) > t29
    for kwargs, wants in (({"m": 0, "df": 100}, "m"), ({"m": 5, "df": 0}, "df")):
        try:
            correction.bonferroni_t_floor(**kwargs)
        except ValueError as exc:
            assert wants in str(exc), (kwargs, exc)
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
    # §3's Tuesday: naive t=7.70 clears the floor, the corrected t does not.
    rec = fixtures.record()["tuesday"]
    frame = fixtures.recorded_window()
    row = {r["key"]: r for r in grid.grid_stats(
        frame["Close"].to_numpy(), frame.index, rec["horizon"])}["weekday 1"]
    assert row["t_naive"] > t29
    assert row["t_nw"] < t29


def test_expected_false_positives_is_the_recorded_floor():
    rec = fixtures.record()["buckets"]
    assert math.isclose(
        correction.expected_false_positives(rec["m"]),
        rec["expected_false_positives"], abs_tol=0.01)
    assert correction.expected_false_positives(0) == 0.0
    try:
        correction.expected_false_positives(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for m=-1")


def test_correct_grid_on_the_recorded_h12_population():
    rec = fixtures.record()["buckets"]
    frame = fixtures.recorded_window()
    rows = grid.grid_stats(frame["Close"].to_numpy(), frame.index, 12)
    out = correction.correct_grid(rows)
    assert out["m"] == rec["m"]
    assert out["naive_clear"] == rec["naive_clear"]["12"]
    # Measured, not guessed: of §3's six naive survivors, exactly one drops.
    # hour 18 sits at rank 6 with p=0.0129, so its q is 0.0129*29/6 = 0.0625 >
    # 0.05, while the five stronger rows keep q-values at or under 0.03.
    assert out["bh_clear"] == 5, out["bh_clear"]
    assert out["bh_clear"] < out["naive_clear"]
    keys = [r["key"] for r in out["survivors"]]
    assert "weekday 1" in keys and "hour 21" in keys, keys
    assert "hour 18" not in keys, keys
    # §3 trap 2, stated in code: the thin bucket is named, not averaged away.
    assert out["thin_survivors"] == ["hour 21"], out["thin_survivors"]
    assert math.isclose(out["expected_false_positives"], 1.45, abs_tol=1e-9)
    # The family-wise floor is harsher still, and it is the honest headline:
    # of 29 buckets, only Tuesday's +12h clears |t| > 3.14 uncorrected.
    assert out["floor_clear"] == 1, out["floor_clear"]
    assert [r["key"] for r in out["rows"] if r["clears_floor"]] == ["weekday 1"]
    for r in out["rows"]:
        assert set(("qvalue", "t_floor", "clears_bh", "clears_floor")) <= set(r)
    # On the overlap-corrected column the family answers differently: six
    # buckets still clear p_nw < 0.05, but BH keeps only the 171-row rollover
    # (p_nw 0.0012 -> q 0.035) and drops Tuesday (p_nw 0.0043 -> q 0.063).
    # That is the correction working as designed, and it is why min_n exists:
    # 171 overlapping rows are ~14 independent 12-bar windows.
    outn = correction.correct_grid(rows, p_key="p_nw")
    assert outn["naive_clear"] == 6 and outn["bh_clear"] == 1, outn
    assert [r["key"] for r in outn["survivors"]] == ["hour 21"]
    assert outn["thin_survivors"] == ["hour 21"]


def test_correct_grid_survives_the_unmeasurable_buckets():
    # Four scored rows plus one bucket too short to produce a p-value. BH on a
    # two-test family can never drop a member (q at the top rank equals its own
    # p), so the demonstration needs the real grid size behaviour: p=0.04 is
    # nominally significant and q = 0.04*4/2 = 0.08 is not.
    rows = [
        {"key": "a", "n": 500, "p_naive": 0.001, "t_naive": 3.4,
         "p_nw": 0.03, "t_nw": 1.8},
        {"key": "b", "n": 400, "p_naive": 0.04, "t_naive": 2.1,
         "p_nw": 0.20, "t_nw": 1.1},
        {"key": "c", "n": 300, "p_naive": 0.20, "t_naive": 1.3,
         "p_nw": 0.55, "t_nw": 0.9},
        {"key": "d", "n": 300, "p_naive": 0.50, "t_naive": 0.7,
         "p_nw": 0.86, "t_nw": 0.2},
        {"key": "thin", "n": 1, "p_naive": float("nan"),
         "t_naive": float("nan"), "p_nw": float("nan"), "t_nw": float("nan")},
    ]
    out = correction.correct_grid(rows, min_n=100)
    assert out["m"] == 4, out["m"]                       # "thin" is not a test
    assert out["naive_clear"] == 2 and out["bh_clear"] == 1, out
    assert [r["key"] for r in out["survivors"]] == ["a"]
    assert out["thin_survivors"] == []
    assert out["floor_clear"] == 1
    assert math.isclose(out["expected_false_positives"], 0.2, abs_tol=1e-9)
    # A bucket with no p-value is excluded from the family count entirely: it
    # must not dilute m and make every real row look less searched.
    assert all(not math.isnan(r["p_naive"]) for r in out["rows"])
    # Correcting the same family on the overlap-aware p-values is a different
    # answer, and the module must say so rather than mix the two columns.
    outn = correction.correct_grid(rows, p_key="p_nw")
    assert outn["t_key"] == "t_nw" and outn["bh_clear"] == 0, outn
    assert outn["floor_clear"] == 0


from harness import placebo, repro  # noqa: E402


def test_permutation_preserves_bucket_sizes_exactly():
    ids = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3] * 7)
    perm = placebo.permute_groups(ids, seed=11)
    assert sorted(perm.tolist()) == sorted(ids.tolist())
    assert (np.bincount(perm) == np.bincount(ids)).all()
    assert placebo.permute_groups(ids, seed=11).tolist() == perm.tolist()
    assert placebo.permute_groups(ids, seed=12).tolist() != perm.tolist()


def test_a_planted_effect_survives_the_real_grid_and_dies_permuted():
    rng = np.random.default_rng(4)
    n, k = 2000, 20
    ids = rng.integers(0, k, size=n)
    vals = rng.normal(0.0, 1.0, size=n)
    vals[ids == 7] += 2.5                       # a large, real bucket
    real_t = max(abs(metrics.fast_stats(vals[ids == b], horizon=1)["t_naive"])
                 for b in range(k))
    perm_t = placebo.max_abs_t(vals, ids, n_perm=25, seed=5)
    assert real_t > 15, real_t
    assert len(perm_t) == 25
    assert placebo.max_abs_t(vals, ids, n_perm=5, seed=5) == perm_t[:5]
    # Permuting the memberships does not destroy the planted rows, it
    # redistributes them, so the best lucky bucket reaches |t| ~4.4 against
    # the real ~17. The comparison is therefore the calibrated one: no
    # permutation in 25 came close, and the test says that as a p-value
    # instead of pretending a magic ceiling is the statistic.
    assert max(perm_t) < real_t / 3, (max(perm_t), real_t)
    p = placebo.max_t_pvalue(real_t, perm_t)
    assert p == 1 / 26, p                       # 1 hit in 26 = the real grid
    assert placebo.max_t_pvalue(real_t, [real_t]) == 1.0
    assert placebo.max_t_pvalue(1.0, [0.5, 0.4]) == 1 / 3
    try:
        placebo.max_t_pvalue(1.0, [])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for no permutations")


def test_pure_noise_sits_at_the_chance_floor():
    rng = np.random.default_rng(9)
    n, k = 1500, 29
    ids = rng.integers(0, k, size=n)
    vals = rng.normal(0.0, 1.0, size=n)
    counts = placebo.survivor_counts(vals, ids, horizon=1, n_perm=40, seed=3)
    assert len(counts) == 40
    assert max(counts) <= k
    # Measured, not assumed: BH rejected nothing in any of the 40 shuffled
    # grids of pure noise, so the placebo sits far below the naive 1.45-bucket
    # floor of §3 - which is precisely what the correction is for.
    assert np.mean(counts) < correction.expected_false_positives(k), counts
    assert max(counts) == 0, counts
    # A grid with no real survivors cannot be called clean: the pipeline had
    # nothing to distinguish, and the verdict has to say so.
    label, detail = placebo.verdict(0, counts, m_buckets=k)
    assert label == "noise", (label, detail)
    real_max = max(abs(metrics.fast_stats(vals[ids == b], horizon=1)["t_naive"])
                   for b in range(k))
    p = placebo.max_t_pvalue(real_max,
                             placebo.max_abs_t(vals, ids, n_perm=20, seed=7))
    assert p > 0.05, (real_max, p)


def test_verdict_names_a_grid_that_cannot_distinguish_signal_from_shuffle():
    label, detail = placebo.verdict(2, [2, 3, 1, 2], m_buckets=29)
    assert label == "noise" and "vs 2 real" in detail
    label, detail = placebo.verdict(9, [1, 1, 1, 1], m_buckets=29)
    assert label == "clean", detail
    label, detail = placebo.verdict(9, [8, 8, 8, 8], m_buckets=29)
    assert label == "inflated", detail
    assert placebo.verdict(9, [], m_buckets=29)[0] == "insufficient"


def test_placebo_refuses_a_single_bucket():
    try:
        placebo.survivor_counts([1.0, 2.0, 3.0], [0, 0, 0], n_perm=2)
    except ValueError as exc:
        assert "2 buckets" in str(exc)
    else:
        raise AssertionError("expected ValueError for a one-bucket grid")


def test_repro_reports_every_recorded_anchor():
    lines = repro.anchors()
    assert [ln["key"] for ln in lines][:16] == repro.KEYS
    assert len(lines) == 19, "16 record anchors plus 3 new, labelled claims"
    assert all(ln["ok"] for ln in lines), [ln for ln in lines if not ln["ok"]]
    assert all(ln["extra"] == "new" for ln in lines[16:])
    assert all(ln["extra"] is None for ln in lines[:16])
    # The three new rows are labelled as claims, never smuggled in as record.
    assert {ln["record"] for ln in lines[16:]} == {"not in the record"}


def test_repro_tolerances_are_tight():
    # A gate that accepts any delta is decoration. The counts are exact, and
    # the float anchors are pinned to the third decimal or better.
    tol = {ln["key"]: abs(ln["delta"]) for ln in repro.anchors()[:16]}
    for key in ("engulf.n", "ledger.n", "tuesday.n", "tuesday.eff_n",
                "buckets.clear", "rollover.n"):
        assert tol[key] == 0, (key, tol[key])
    for key in ("engulf.rate", "engulf.base", "tuesday.win_rate"):
        assert tol[key] < 0.001, (key, tol[key])
    for key in ("ledger.ci_low", "ledger.ci_high", "ledger.mean",
                "tuesday.mean_bps", "tuesday.t_naive", "rollover.mean_bps"):
        assert tol[key] < 0.05, (key, tol[key])
    # The only slack in the gate is the disclosed bar-count band.
    assert tol["window.bars"] == 14


def test_repro_exits_zero_when_the_record_holds():
    assert repro.main([]) == 0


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
