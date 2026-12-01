"""Stage 6 checks: candidates, economics, judgement, the ladder, the report.

Hermetic where it can be. The populations tests run on a hand-built feature
frame so the partition arithmetic is checkable by hand; the tests that need
real bars read the pinned `tests/fixtures/` slice, never `logs/forex.db`,
because §7's report is a claim about a fixed window and a suite that follows a
growing archive cannot pin one.

Standalone runner (no pytest in this environment): python tests/test_report.py
"""

import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from harness import candidates as cand  # noqa: E402
from harness import grid  # noqa: E402
import features.base as base  # noqa: E402


def _feat(n=72, *, start="2024-05-13 00:00"):
    """A synthetic *feature matrix* — what `features.base.build` returns.

    Monday start, so the weekday buckets cover every row and the partition
    arithmetic is checkable by hand; the weekend property gets its own test.
    `hour` walks 0..23 three times, `ret12` crosses zero once, `asian_width` is
    NaN for the last two bars, and each state column is a *different* function
    of the clock: two monotone transforms of one column produce identical
    tercile partitions, which the alias rule correctly collapses to a single
    question — a fixture that did that by accident would make the declared
    population counts unpassable for reasons the code cannot fix.
    """
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    hours = np.array([t.hour for t in idx], dtype=int)
    weekdays = np.array([t.weekday() for t in idx], dtype=int)
    rng = np.random.default_rng(11)
    out = pd.DataFrame({
        "hour": hours,
        "weekday": weekdays,
        "is_asian_window": (hours >= 0) & (hours < 5),
        "is_london_window": (hours >= 5) & (hours < 21),
        "is_rollover": (hours >= 21) & (hours < 22),
        "atr14": 8.0 + hours * 0.5,
        "realised_vol12": 0.2 + weekdays * 0.35 + (hours % 4) * 0.01,
        "bar_range": 1.0 + ((hours * 7) % 24) * 0.15,
        "asian_width": np.where(hours < 22, 20.0 + ((hours * 5) % 11) * 1.3,
                                np.nan),
        "ret12": np.round(np.linspace(-0.03, 0.03, n), 6),
        "DXY_ret1": np.round(rng.normal(0.0, 0.005, n), 8),
        "DXY_age_min": np.zeros(n, dtype=float),
    }, index=idx)
    out.index.name = "time"
    return out


def _pop(pops, key):
    for k, mask, meta in pops:
        if k == key:
            return mask, meta
    raise KeyError(key)


# --- timing_masks: the dedup Stage 6 owes Stage 4 -------------------------

def test_timing_masks_is_the_recorded_twenty_nine():
    masks = cand.timing_masks(_feat().index, warmup=0)
    assert len(masks) == 29, len(masks)
    assert [k for k, _ in masks] == ([f"hour {h}" for h in range(24)]
                                     + [f"weekday {d}" for d in range(5)])


def test_timing_masks_matches_grid_bucket_masks_exactly():
    # The delegation is the point of this check: grid's keys, order and warmup
    # rule must survive byte-identical or ARCHITECTURE.md §3's numbers die.
    index = _feat(n=120).index
    mine = cand.timing_masks(index, warmup=12)
    theirs = grid.bucket_masks(index, warmup=12)
    assert [k for k, _ in mine] == [k for k, _ in theirs]
    for (k1, m1), (k2, m2) in zip(mine, theirs):
        assert k1 == k2
        assert m1.dtype == np.bool_ and m2.dtype == np.bool_
        assert np.array_equal(m1, m2), k1


def test_a_timing_mask_is_the_clock_hour_after_warmup():
    # Independent of the delegation: row i counts iff i >= warmup and its stamp
    # carries the hour. Computed here from the index, not from the module.
    feat = _feat(n=48)
    warmup = 6
    for h in (0, 7, 23):
        mask, _ = _pop(cand.populations(feat, warmup=warmup), f"hour {h}")
        want = np.array([i >= warmup and t.hour == h
                         for i, t in enumerate(feat.index)])
        assert np.array_equal(mask, want), h


# --- populations: shape and the invariants that make a table readable -----

def test_every_population_is_a_bool_mask_of_frame_length():
    feat = _feat()
    pops = cand.populations(feat)
    assert pops, "no populations declared"
    for key, mask, meta in pops:
        assert isinstance(key, str) and key, meta
        assert mask.shape == (len(feat),), (key, mask.shape)
        assert mask.dtype == np.bool_, key
        assert set(("family", "feature", "level", "primary",
                    "causal", "n", "thin")) <= set(meta), (key, sorted(meta))
        assert meta["n"] == int(mask.sum()), key


def test_the_timing_populations_partition_the_live_rows():
    # 24 hour buckets cover every live bar exactly once. The 5 weekday buckets
    # are disjoint and cover the Mon-Fri rows — and *only* those, because the
    # §3 grid asks five weekdays and the market prints Sunday-evening bars at
    # hours 22-23 that no weekday bucket owns. A warmup off-by-one or a stray
    # AND breaks the hour half of this.
    feat = _feat(n=72)
    warmup = 5
    pops = cand.populations(feat, warmup=warmup)
    live = np.arange(len(feat)) >= warmup
    hours = [m for k, m, _ in pops if k.startswith("hour ")]
    assert len(hours) == 24
    assert sum(int(m.sum()) for m in hours) == int(live.sum())
    for a, b in zip(hours, hours[1:]):
        assert not (a & b).any()
    weekdays = [m for k, m, _ in pops if k.startswith("weekday ")]
    assert len(weekdays) == 5
    for a, b in zip(weekdays, weekdays[1:]):
        assert not (a & b).any()
    for m in weekdays:
        assert (m & ~live).sum() == 0
    # Nothing from the dead prefix leaks in.
    for k, m, _ in pops:
        assert not m[:warmup].any(), k


def test_a_weekend_bar_is_in_no_weekday_bucket():
    # GC=F prints Sunday evening at hours 22-23. Those rows belong to their
    # hour bucket and to no weekday bucket — the §3 grid's own rule — so the
    # report cannot quote "5 weekdays cover everything".
    idx = pd.date_range("2024-05-18 22:00", periods=4, freq="h", tz="UTC")
    assert [t.weekday() for t in idx][:1] == [5]   # Saturday guard
    feat = _feat(24).reindex(pd.date_range("2024-05-13 00:00", periods=24,
                                           freq="h", tz="UTC"))
    feat = pd.concat([feat, pd.DataFrame(index=idx)]).sort_index()
    pops = cand.populations(feat, warmup=0)
    weekend = np.array([t.weekday() >= 5 for t in feat.index])
    assert weekend.any(), "fixture lost its weekend"
    covered = np.zeros(len(feat), dtype=bool)
    for k, m, _ in pops:
        if k.startswith("weekday "):
            covered |= m
    assert not (covered & weekend).any(), "a weekday bucket claimed a weekend"


def test_terciles_are_disjoint_and_exhaustive_over_readable_rows():
    feat = _feat()
    pops = cand.populations(feat, warmup=0)
    for f in cand.TERCILE_FEATURES:
        if f not in feat.columns:
            continue
        parts = [m for k, m, meta in pops
                 if meta["family"] == cand.FAMILY_STATE and meta["feature"] == f
                 and meta["level"].startswith("t")]
        assert len(parts) == 3, (f, len(parts))
        for a, b in zip(parts, parts[1:]):
            assert not (a & b).any(), f
        col = feat[f].to_numpy(dtype=float)
        want = ~np.isnan(col)
        got = np.zeros(len(feat), dtype=bool)
        for m in parts:
            got |= m
        assert np.array_equal(got, want), f


def test_a_nan_row_belongs_to_no_tier():
    # asian_width is NaN on the last two synthetic bars; inventing a tier for
    # them would silently train on missing data.
    feat = _feat()
    pops = cand.populations(feat, warmup=0)
    nan_rows = feat["asian_width"].isna().to_numpy()
    assert nan_rows.any(), "fixture lost its NaNs"
    for k, m, meta in pops:
        if meta["feature"] == "asian_width":
            assert not (m & nan_rows).any(), k


def test_a_sign_bucket_is_the_sign_of_the_feature_not_a_cut():
    feat = _feat()
    mid = len(feat) // 2
    # pandas 3.0 copy-on-write: chained assignment silently no-ops, so the flat
    # bar is planted through iloc on the frame itself.
    feat.iloc[mid, feat.columns.get_loc("ret12")] = 0.0
    assert feat["ret12"].iloc[mid] == 0.0, "fixture lost its flat bar"
    pops = cand.populations(feat, warmup=0)
    pos, _ = _pop(pops, "ret12:pos")
    neg, _ = _pop(pops, "ret12:neg")
    col = feat["ret12"].to_numpy(dtype=float)
    assert np.array_equal(pos, col > 0)
    assert np.array_equal(neg, col < 0)
    assert not (pos & neg).any()
    assert not pos[mid] and not neg[mid], "a zero return is neither side"


def test_the_causal_flag_separates_cut_based_populations():
    # A tercile cut is computed from the whole window, so a row's membership
    # depends on bars after it. That is fine for a descriptive report and
    # disqualifying for an out-of-sample yardstick, so the module has to say
    # which is which instead of leaving it to the reader.
    pops = cand.populations(_feat(), warmup=0)
    cut = [k for k, _, meta in pops if meta["level"].startswith("t")]
    assert cut, "no tercile populations built"
    for k, _, meta in pops:
        if k in cut:
            assert meta["causal"] is False, k
        elif meta["family"] in (cand.FAMILY_TIMING, cand.FAMILY_STATE):
            assert meta["causal"] is True, k


def test_the_ladder_only_asks_causal_populations():
    pops = cand.populations(_feat(), warmup=0)
    eligible = cand.ladder_eligible(pops)
    assert eligible, "the ladder would have no rung-2 candidates"
    assert all(meta["causal"] for _, _, meta in eligible)
    assert len(eligible) < len(pops), "nothing was filtered"


def test_primary_and_exploratory_are_both_declared():
    pops = cand.populations(_feat(), warmup=0)
    prim = [meta["family"] for _, _, meta in pops if meta["primary"]]
    expl = [meta["family"] for _, _, meta in pops if not meta["primary"]]
    assert set(prim) == {cand.FAMILY_TIMING, cand.FAMILY_STATE}, sorted(set(prim))
    assert cand.FAMILY_CROSS in set(expl), sorted(set(expl))
    # Exploratory means exactly two things: cross-asset context, and a mask
    # that duplicates an earlier question (the alias rule). Anything else
    # marked non-primary would be a test the report scores but does not count.
    for k, _, meta in pops:
        if not meta["primary"]:
            assert meta["family"] == cand.FAMILY_CROSS \
                or "alias_of" in meta, k
    assert any(meta.get("alias_of") == "hour 21"
               for _, _, meta in pops), "the rollover alias did not fire"


def test_a_missing_column_is_skipped_and_named_not_invented():
    feat = _feat().drop(columns=["asian_width", "DXY_ret1"])
    pops = cand.populations(feat, warmup=0)
    assert not [k for k, _, m in pops if m["feature"] == "asian_width"]
    assert not [k for k, _, m in pops if m["family"] == cand.FAMILY_CROSS]
    # The skip has to be visible: a report that quietly lost twelve tests while
    # still printing the old m is worse than one that refuses to run.
    missing = cand.missing(feat)
    assert "asian_width" in missing, missing
    assert any("DXY" in name for name in missing), missing


def test_n_tests_counts_the_declared_primary_family_only():
    pops = cand.populations(_feat(), warmup=0)
    primary = [p for p in pops if p[2]["primary"]]
    assert cand.n_tests(pops) == len(primary) * len(cand.PRIMARY_HORIZONS) \
        * len(cand.SIDES)
    assert cand.n_tests(pops) == cand.n_tests(primary)
    extra = list(pops) + [("vix:pos", np.ones(len(pops[0][1]), dtype=bool),
                           {"family": cand.FAMILY_CROSS, "primary": False})]
    assert cand.n_tests(extra) == cand.n_tests(pops), "exploratory rows moved m"
    assert cand.n_tests(pops, horizons=cand.EXPLORATORY_HORIZONS) \
        == cand.n_tests(pops)


def test_families_counts_populations_per_family():
    pops = cand.populations(_feat(), warmup=0)
    fam = cand.families(pops)
    assert set(fam) == {cand.FAMILY_TIMING, cand.FAMILY_STATE, cand.FAMILY_CROSS}
    assert sum(fam.values()) == len(pops)
    assert sum(cand.families(pops, primary_only=True).values()) \
        == len([p for p in pops if p[2]["primary"]])


def test_candidates_never_consults_a_forward_return():
    # §7's populations are conditioning events read at the decision bar. If a
    # label ever leaked into a mask, every bucket would look predictive.
    path = os.path.join(_ROOT, "harness", "candidates.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    code = src.split('"""', 2)[2] if src.count('"""') >= 2 else src
    for needle in ("forward_returns", "fwd", "shift(-", "triple_barrier",
                   "label_frame"):
        assert needle not in code, needle


# --- the pinned slice: measured, so a change in the data is visible -------

def test_grid_stats_still_answers_the_recorded_buckets():
    from harness import fixtures
    frame = fixtures.recorded_window()
    rows = grid.grid_stats(frame["Close"].to_numpy(), frame.index, 12)
    assert len(rows) == 29
    by_key = {r["key"]: r for r in rows}
    # §3: hour 21 looks strongest and is the emptiest — 171 rows once the
    # unmeasurable 12-bar tail is dropped. The warmup rule is what produces it.
    assert by_key["hour 21"]["n"] == 171, by_key["hour 21"]["n"]
    assert by_key["weekday 1"]["n"] > 2_700, by_key["weekday 1"]["n"]


def test_populations_on_the_pinned_slice_are_measured():
    from harness import fixtures
    frame = fixtures.recorded_window()
    # No peer context: the cross-asset features are registered and `build`
    # refuses to invent their columns, so the fixture run scores exactly the
    # families the pinned slice can answer. `missing()` names the rest — the
    # same helper the report's caveats print.
    peers = set(base.names(family="cross_asset"))
    only = [name for name in base.names() if name not in peers]
    feat = base.build(frame, only=only)
    assert len(feat.columns) == len(only)
    pops = cand.populations(feat)
    fam = cand.families(pops, primary_only=False)
    assert fam == {"timing": 32, "state": 17}, fam
    missing = cand.missing(feat)
    assert all(name in missing for name in cand.peer_features()), missing
    # 32 timing populations minus the one alias (is_rollover == hour 21)
    # plus 17 state populations is the declared primary family.
    n_primary = len(cand.primary(pops))
    assert n_primary == 48, n_primary
    assert cand.n_tests(pops) == n_primary * len(cand.PRIMARY_HORIZONS) \
        * len(cand.SIDES), cand.n_tests(pops)
    # The 21:00 rollover bucket is the emptiest hour in the recorded slice —
    # §3 measured 171 rows at h=12 once the unmeasurable tail drops — and the
    # module has to name it rather than let it hide inside a total.
    thin = {k for k, m, meta in pops if meta["thin"]}
    assert thin == {"is_rollover", "hour 21"}, thin
    assert _pop(pops, "is_rollover")[0].sum() == _pop(pops, "hour 21")[0].sum()


# --- economics: population to trade numbers, cost inside the label --------

import ledger  # noqa: E402
from harness import economics as econ  # noqa: E402


def _hand_labels():
    # 9 resolved trades, arithmetic checkable by hand.
    # net: +2, +1, +3, -1, -2, -4, +0.5, -0.5, 0  ->  mean 5/9... let the
    # assertions below carry the exact numbers instead of the comment.
    net = np.array([2.0, 1.0, 3.0, -1.0, -2.0, -4.0, 0.5, -0.5, 0.0])
    atr = np.full(9, 13.06)
    return net, atr


def test_mean_gross_minus_mean_net_is_the_round_trip_exactly():
    net, atr = _hand_labels()
    row = econ.economics(net, atr=atr, horizon=24, tick_usd=0.10)
    assert abs(row["mean_gross_usd"] - row["mean_net_usd"]
               - ledger.ROUND_TRIP_USD) < 1e-12
    # gross is derived, not stored: carrying both would let the two drift.
    assert abs(row["mean_gross_usd"] - (float(net.mean())
               + ledger.ROUND_TRIP_USD)) < 1e-12


def test_breakeven_hit_is_the_formula_and_moves_with_atr():
    net, atr = _hand_labels()
    row = econ.economics(net, atr=atr, horizon=24, tick_usd=0.10)
    want = 0.5 + ledger.ROUND_TRIP_USD / (2.0 * float(np.median(atr)))
    assert abs(row["breakeven_hit"] - want) < 1e-12
    # Double the ATR: the fixed 0.71 USD cost buys less of the move, so the
    # breakeven falls toward a coin flip.
    row2 = econ.economics(net, atr=atr * 2.0, horizon=24, tick_usd=0.10)
    assert row2["breakeven_hit"] < row["breakeven_hit"]
    assert abs(row2["breakeven_hit"] - (0.5 + ledger.ROUND_TRIP_USD
               / (2.0 * float(np.median(atr * 2.0))))) < 1e-12


def test_a_net_of_exactly_zero_is_a_miss():
    # Stage 4's one-definition rule: "went up" is strictly positive.
    net, atr = _hand_labels()
    row = econ.economics(net, atr=atr, horizon=24, tick_usd=0.10)
    assert row["hits"] == 4, row["hits"]        # 2, 1, 3, 0.5
    assert abs(row["hit_rate"] - 4.0 / 9.0) < 1e-12


def test_max_drawdown_on_a_known_sequence():
    vals = np.array([1.0, 1.0, -3.0, 1.0, 1.0])
    assert abs(econ.max_drawdown(vals) - 3.0) < 1e-12
    assert econ.max_drawdown(np.array([])) == 0.0


def test_the_block_ci_is_reproducible_and_wider_under_real_overlap():
    rng = np.random.default_rng(5)
    n = 600
    x = np.empty(n)
    x[0] = 0.0
    shocks = rng.normal(0.0, 1.0, n)
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + shocks[i]      # AR(1), phi=0.9
    a = econ.economics(x, atr=np.full(n, 10.0), horizon=12, tick_usd=0.10,
                       seed=0)
    b = econ.economics(x, atr=np.full(n, 10.0), horizon=12, tick_usd=0.10,
                       seed=0)
    assert a["ci_block"] == b["ci_block"], "the bootstrap is not seeded"
    lo_iid, hi_iid = a["ci_iid"]
    lo_blk, hi_blk = a["ci_block"]
    assert (hi_blk - lo_blk) > (hi_iid - lo_iid), \
        "a real overlap should widen the block interval"


def test_profit_factor_and_ticks_and_bps_are_the_same_trade():
    net, atr = _hand_labels()
    close = np.full(9, 3396.6)
    row = econ.economics(net, atr=atr, horizon=24, tick_usd=0.10, close=close)
    assert abs(row["profit_factor"] - (6.5 / 7.5)) < 1e-12   # wins 6.5, losses 7.5
    assert abs(row["mean_net_ticks"] - row["mean_net_usd"] / 0.10) < 1e-12
    assert abs(row["mean_net_bps"] - row["mean_net_usd"] / 3396.6 * 1e4) < 1e-9


def test_label_bank_is_a_cache_not_a_recompute():
    calls = []

    def fake_labeller(frame, side, *, k, horizon, symbol=None):
        calls.append((side, k, horizon))
        return {"ok": np.ones(len(frame), dtype=bool),
                "net": np.arange(len(frame), dtype=float),
                "reason": np.array(["tp"] * len(frame), dtype=object),
                "ambiguous": np.zeros(len(frame), dtype=bool),
                "meta": {"side": side, "k": k, "horizon": horizon}}

    frame = pd.DataFrame(index=pd.date_range("2024-05-13 00:00", periods=30,
                                             freq="h", tz="UTC"))
    bank = econ.label_bank(frame, sides=("LONG", "SHORT"),
                           horizons=(12, 24), k=1.0, labeller=fake_labeller)
    assert set(bank) == {("LONG", 12), ("LONG", 24), ("SHORT", 12),
                         ("SHORT", 24)}
    assert len(calls) == 4, calls            # once per (side, horizon)


def test_rows_for_slices_the_label_and_never_relabels():
    calls = []

    def fake_labeller(frame, side, *, k, horizon, symbol=None):
        calls.append((side, horizon))
        rng = np.random.default_rng(hash((side, horizon)) % (2**31))
        ok = rng.random(len(frame)) < 0.8
        return {"ok": ok,
                "net": rng.normal(0.0, 1.0, len(frame)),
                "reason": np.array(["tp"] * len(frame), dtype=object),
                "ambiguous": np.zeros(len(frame), dtype=bool),
                "meta": {}}

    feat = _feat(n=200)
    frame = feat[["hour"]].rename(columns={"hour": "Open"})   # length is all that matters
    bank = econ.label_bank(frame, sides=("LONG",), horizons=(12,),
                           k=1.0, labeller=fake_labeller)
    pops = cand.populations(feat, warmup=10)
    before = len(calls)
    rows = econ.rows_for(pops[:3], bank, feat, sides=("LONG",),
                         horizons=(12,), tick_usd=0.10)
    assert len(calls) == before, "rows_for relabelled instead of slicing"
    assert len(rows) == 3
    key, mask, meta = pops[1]
    lab = bank[("LONG", 12)]
    sel = mask & lab["ok"]
    assert rows[1]["n"] == int(sel.sum())
    assert rows[1]["key"] == key and rows[1]["side"] == "LONG" \
        and rows[1]["horizon"] == 12
    assert rows[1]["family"] == meta["family"]


def test_the_always_long_answer_is_reconciled_on_the_pinned_slice():
    # The acceptance anchor from the Stage 6 plan's measured ground truth:
    # an unconditional long at k=1, horizon=24 loses after the spread, and
    # these three numbers are what that loss looks like on the recorded
    # window. If economics() disagrees, economics() is wrong - not the record.
    from harness import fixtures
    lab = econ.label_bank(fixtures.recorded_window(), sides=("LONG",),
                          horizons=(24,), k=1.0)[("LONG", 24)]
    ok = lab["ok"]
    assert int(ok.sum()) == 13_697, int(ok.sum())
    row = econ.economics(lab["net"][ok], atr=np.full(int(ok.sum()), 13.06),
                         horizon=24, tick_usd=0.10)
    assert abs(row["mean_net_usd"] - (-1.477)) < 0.002, row["mean_net_usd"]
    assert abs(row["hit_rate"] - 0.4733) < 0.0005, row["hit_rate"]
    assert abs(row["profit_factor"] - 0.826) < 0.0005, row["profit_factor"]


# --- judge: corrected significance and the placebo (ARCHITECTURE.md §7) ---

import math  # noqa: E402

from harness import report  # noqa: E402


def _grid_rows(n_pops=40, *, planted=(0, 1, 2), planted_n=5000,
               planted_p=0.0005, seed=3):
    """One synthetic (side, horizon) family of primary rows.

    `planted` names the populations that carry a real effect: a strong t_nw at
    a healthy n. The rest are pure noise with healthy n. Returns (rows,
    rescore) where rescore(seed) reproduces the same family with the effect
    destroyed - the stand-in for re-scoring every population on a
    cycle-spinned label array.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pops):
        if i in planted:
            n, t_nw = planted_n, 5.0
        else:
            n = int(rng.integers(300, 3000))
            t_nw = float(rng.normal(0.0, 1.0))
        rows.append({
            "key": f"pop {i}", "side": "LONG", "horizon": 12,
            "family": "state", "feature": "f", "level": "x",
            "primary": True, "causal": True,
            "n": n,
            "t_nw": t_nw,
            "p_nw": 0.0005 if i in planted else float(min(1.0, 2 * (1.0 - min(
                0.9999, abs(t_nw) / 6.0)))),
            "t_naive": t_nw * 1.4,
            "p_naive": 0.0001 if i in planted else 0.3,
            "mean_net_usd": 0.5 if i in planted else -0.2,
            "hit_rate": 0.55 if i in planted else 0.47,
        })

    def rescore(perm_seed):
        rr = np.random.default_rng(int(perm_seed))
        out = []
        for r in rows:
            q = dict(r)
            if q["primary"]:
                q["t_nw"] = float(rr.normal(0.0, 1.0))
                q["p_nw"] = float(min(1.0, 2 * (1.0 - min(0.9999,
                                               abs(q["t_nw"]) / 6.0))))
            out.append(q)
        return out

    return rows, rescore


def test_judge_ranks_a_planted_effect_first_and_marks_it():
    rows, rescore = _grid_rows()
    summary = report.judge(rows, rescore=rescore, n_perm=40, seed=0)
    assert summary["m_primary"] == 40, summary["m_primary"]
    assert summary["bh_clear"] >= 1
    best = min((r for r in rows if r.get("judged")), key=lambda r: r["qvalue"])
    assert best["key"] == "pop 0", best["key"]
    assert best["clears_bh"] and best["clears_floor"]
    assert best["t_floor"] > 2.0, "a 40-test family needs more than 2 sigma"


def test_on_pure_noise_nothing_clears_and_the_verdict_is_noise():
    rows, rescore = _grid_rows(planted=())
    summary = report.judge(rows, rescore=rescore, n_perm=40, seed=0)
    assert summary["bh_clear"] == 0
    assert summary["placebo"]["verdict"] == "noise"
    assert summary["thin_survivors"] == []


def test_the_placebo_must_not_reproduce_the_real_survivor_count():
    rows, rescore = _grid_rows(planted=(0, 1, 2, 3))
    summary = report.judge(rows, rescore=rescore, n_perm=60, seed=0)
    assert summary["bh_clear"] == 4
    assert summary["placebo"]["survivor_max"] < summary["bh_clear"], summary["placebo"]
    assert summary["placebo"]["verdict"] == "clean"
    assert summary["placebo"]["max_t_p"] is not None


def test_exploratory_rows_never_change_the_family():
    rows, rescore = _grid_rows()
    before = report.judge(list(rows), rescore=rescore, n_perm=20, seed=0)
    qv = {r["key"]: r.get("qvalue") for r in rows if r.get("judged")}
    extra = [dict(r, key=f"peer extra {i}", family="cross_asset",
                  primary=False) for i, r in enumerate(rows[:5])]
    bigger = report.judge(rows + extra, rescore=rescore, n_perm=20, seed=0)
    assert bigger["m_primary"] == before["m_primary"]
    assert bigger["m_exploratory"] == before["m_exploratory"] + 5
    for r in rows:
        if r.get("judged"):
            assert r["qvalue"] == qv[r["key"]], r["key"]


def test_a_thin_survivor_is_named_not_dropped():
    rows, rescore = _grid_rows(planted=(7,), planted_n=150)
    summary = report.judge(rows, rescore=rescore, n_perm=20, seed=0)
    assert "pop 7" in summary["thin_survivors"], summary["thin_survivors"]
    judged = {r["key"]: r for r in rows if r.get("judged")}
    assert judged["pop 7"]["clears_bh"]


def test_a_row_without_a_p_value_never_dilutes_the_family():
    rows, rescore = _grid_rows()
    dead = dict(rows[10], key="pop dead", n=1, p_nw=float("nan"),
                t_nw=float("nan"), p_naive=float("nan"),
                t_naive=float("nan"))
    family = rows[:10] + [dead] + rows[11:]
    summary = report.judge(family, rescore=rescore, n_perm=20, seed=0)
    # The dead row is excluded from the family, not folded in as a test.
    assert summary["m_primary"] == 39, summary["m_primary"]
    dead_row = next(r for r in family if r["key"] == "pop dead")
    assert dead_row.get("judged") is False
    assert not math.isnan(summary["expected_false_positives"])


def test_judge_is_deterministic_for_a_fixed_seed():
    rows, rescore = _grid_rows()
    a = report.judge([dict(r) for r in rows], rescore=rescore, n_perm=25,
                     seed=7)
    b = report.judge([dict(r) for r in rows], rescore=rescore, n_perm=25,
                     seed=7)
    assert a["placebo"]["survivor_max"] == b["placebo"]["survivor_max"]
    assert a["placebo"]["survivor_mean"] == b["placebo"]["survivor_mean"]


# --- ladder: the §9 rung 0-2 yardstick, scored out-of-sample only ---------

from harness import economics as econ_ladder  # noqa: E402  (bank builder)
from harness import splits  # noqa: E402

RT = ledger.ROUND_TRIP_USD


def _synthetic_banks(n=600, *, horizon=12, flip_at=400, test_pop=5.0):
    """A label bank whose story is known by construction.

    LONG net is +0.3 everywhere except `hour 0` bars (+2.0) and the bars of a
    test-only population (+`test_pop` after `flip_at`); the first 14 bars are
    unresolvable (no ATR) and the last `horizon` bars are unresolvable (no
    future). SHORT net is the exact mirror the ledger implies:
    net_short = -gross_long - RT = -(net_long + RT) - RT.
    """
    idx = pd.date_range("2024-05-13 00:00", periods=n, freq="h", tz="UTC")
    hours = np.array([t.hour for t in idx], dtype=int)
    ok = np.ones(n, dtype=bool)
    ok[:14] = False
    ok[n - horizon:] = False
    net_long = np.where(ok, 0.3, np.nan)
    net_long[hours == 0] = 2.0
    net_long[(hours == 6) & (np.arange(n) >= flip_at)] = test_pop
    net_short = np.where(ok, -(net_long + RT) - RT, np.nan)
    bank = {("LONG", horizon): {"ok": ok, "net": net_long,
                                "ambiguous": np.zeros(n, dtype=bool),
                                "meta": {}},
            ("SHORT", horizon): {"ok": ok, "net": net_short,
                                 "ambiguous": np.zeros(n, dtype=bool),
                                 "meta": {}}}
    feat = pd.DataFrame({"atr14": np.full(n, 13.06)}, index=idx)
    pops = cand.populations(feat, warmup=0)
    return bank, pops, ok, hours


def _pick(summary):
    return summary["rung2_best_timing"]["pick_by_fold"]


def test_rung0_is_exactly_zero():
    bank, pops, _, _ = _synthetic_banks()
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=200)
    assert out["rung0_do_nothing"] == 0.0
    assert out["side"] == "LONG" and out["horizon"] == 12


def test_rung1_trades_the_training_majority_direction():
    # First stretch of the series leans positive, the rest leans negative, so
    # early folds see a LONG majority and late folds flip SHORT. The direction
    # per fold must be the majority of the *training* block's signs. Flip at
    # 150 (not 300): with an expanding window every fold trains on row 0, so
    # the negative stretch has to outweigh the whole positive head.
    bank, pops, _, _ = _synthetic_banks(flip_at=150, test_pop=0.3)
    n = 600
    lab = bank[("LONG", 12)]
    idx = pd.date_range("2024-05-13 00:00", periods=n, freq="h", tz="UTC")
    hours = np.array([t.hour for t in idx], dtype=int)
    base = np.where(np.arange(n) < 150, 0.3, -0.3)
    lab["net"] = np.where(lab["ok"], base, np.nan)
    lab["net"][hours == 0] = 2.0
    bank[("SHORT", 12)]["net"] = np.where(lab["ok"],
                                          -(lab["net"] + RT) - RT, np.nan)
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=100)
    dirs = out["rung1_base_rate"]["direction_by_fold"]
    assert dirs[0] == "LONG" and dirs[-1] == "SHORT", dirs
    # The scored side's own net is what rung 1 earns, not a negated copy of
    # the other side's: flipping direction costs the round trip twice.
    for line in out["fold_lines"]:
        assert "gap=36" in line, line


def test_rung2_picks_the_best_training_population_and_scores_it_oos():
    bank, pops, _, _ = _synthetic_banks()
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=200)
    assert _pick(out) == ["hour 0"] * 4, _pick(out)
    # +2.0 on every hour-0 bar, resolvable everywhere the label is.
    assert abs(out["rung2_best_timing"]["oos_mean_net_usd"] - 2.0) < 1e-12
    assert out["rung2_best_timing"]["oos_mean_net_usd"] \
        > out["rung1_base_rate"]["oos_mean_net_usd"]


def test_mutating_the_test_block_cannot_change_rung_2s_pick():
    bank, pops, _, _ = _synthetic_banks()
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=200)
    before = _pick(out)
    # Flip the FINAL fold's OOS labels upside down — the one block no training
    # prefix ever sees (the expanding window makes earlier test blocks part of
    # later trains, so only the last fold's test is pure OOS). A rung 2 that
    # peeked would re-rank.
    for side in ("LONG", "SHORT"):
        lab = bank[(side, 12)]
        fs = splits.walk_forward(len(lab["net"]), min_train=200, folds=4,
                                 purge=12, embargo=24)
        test_mask = np.zeros(len(lab["net"]), dtype=bool)
        test_mask[fs[-1]["test"]] = True
        lab["net"][test_mask] = -lab["net"][test_mask]
    after = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                          min_train=200)
    assert _pick(after) == before, (before, _pick(after))


def test_every_fold_is_purged_and_embargoed():
    bank, pops, _, _ = _synthetic_banks(n=900)
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=5,
                        min_train=200)
    assert out["purge"] == 12 and out["embargo"] == 24
    for f in out["folds"]:
        assert splits.label_overlap(f["train"], f["test"], 12) == 0
        # The excluded stretch between the last train row and the first test
        # row is exactly purge + embargo bars (index distance is gap + 1).
        assert int(f["test"][0]) - int(f["train"][-1]) - 1 == 12 + 24, \
            "the gap must be exactly purge + embargo"
        assert len(f["train"]) >= 200


def test_a_test_only_effect_is_never_picked_by_rung_2():
    # `hour 6` bars carry +5.0 strictly after the first fold boundary. A rung 2
    # that ranked populations on anything but its own training block would
    # discover them; the honest one picks the training-best and eats the OOS.
    bank, pops, _, _ = _synthetic_banks(flip_at=400, test_pop=5.0)
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=200)
    assert "hour 6" not in _pick(out), _pick(out)
    assert _pick(out) == ["hour 0"] * 4


def test_incremental_is_oos_mean_minus_rung2():
    bank, pops, _, _ = _synthetic_banks()
    out = report.ladder(bank, pops, side="LONG", horizon=12, folds=4,
                        min_train=200)
    inc = out["incremental"]
    assert inc["hour 0"] == 0.0, "the rung-2 pick restates itself as zero"
    other = out["oos_means"]["weekday 2"]
    assert abs(inc["weekday 2"] - (other
               - out["rung2_best_timing"]["oos_mean_net_usd"])) < 1e-12
    assert inc["weekday 2"] < 0.0, "a plain weekday should trail the pick"


# --- the report: ranking, caveats, decision evidence, the golden file ------

import json  # noqa: E402
import tempfile  # noqa: E402

GOLDEN = os.path.join(_ROOT, "tests", "fixtures", "report_v1.json")


def test_rank_orders_primary_by_mean_net_ticks_then_n():
    rows = [
        {"key": "b", "side": "LONG", "horizon": 12, "primary": True,
         "n": 500, "mean_net_ticks": 1.0},
        {"key": "a", "side": "LONG", "horizon": 12, "primary": True,
         "n": 500, "mean_net_ticks": 2.0},
        {"key": "c", "side": "LONG", "horizon": 24, "primary": True,
         "n": 900, "mean_net_ticks": 1.0},
        {"key": "d", "side": "SHORT", "horizon": 12, "primary": False,
         "n": 999, "mean_net_ticks": 9.0},
        {"key": "e", "side": "LONG", "horizon": 12, "primary": True,
         "n": 100, "mean_net_ticks": float("nan")},
    ]
    ranked = report.rank(rows)
    # Primary family first (the NaN-mean primary row still outranks an
    # exploratory one), then mean_net_ticks desc, n desc, key asc.
    assert [r["key"] for r in ranked] == ["a", "c", "b", "e", "d"], \
        [r["key"] for r in ranked]


def test_caveats_name_the_thin_rollover_and_definition_lines():
    from harness import fixtures
    frame = fixtures.recorded_window()
    feat = base.build(frame, only=report._non_peer_names())
    pops = cand.populations(feat)
    bank = econ.label_bank(frame, sides=("LONG",), horizons=(12,))
    out = report.caveats(pops, feat, bank, symbol="GC=F", tf="1h")
    text = "\n".join(out)
    assert "hour 21" in text and "is_rollover" in text
    assert "n>=" in text and "is_rollover (n=" in text, "thin set named"
    assert "strictly-positive" in text and "win_rate" in text
    assert "futures proxy" in text
    assert "cross-asset context absent" in text
    assert "ambiguous" in text
    assert "staleness" not in text, "no staleness line when none was read"
    stale = {"state": "DEGRADED", "age_seconds": 123456,
             "why": "newest bar is 34.3 h behind the anchor"}
    out2 = report.caveats(pops, feat, bank, symbol="GC=F", tf="1h",
                          staleness_info=stale, n_boot=2000)
    assert "DEGRADED" in "\n".join(out2)
    assert "block bootstrap" in "\n".join(out2)


def _fake_report(rows, *, verdict="clean", ladders=None):
    return {"ranked_rows": rows,
            "judgement": {"placebo": {"verdict": verdict,
                                      "why": "test verdict"}},
            "ladders": ladders or {}}


def _clear_row(**over):
    row = {"key": "hour 0", "side": "LONG", "horizon": 12, "primary": True,
           "n": 600, "mean_net_ticks": 3.0, "hit_rate": 0.55,
           "ci_block": (0.4, 1.2), "qvalue": 0.01,
           "clears_bh": True, "clears_floor": True}
    row.update(over)
    return [row]


def test_decision_do_nothing_when_nothing_clears():
    rep = _fake_report(_clear_row(clears_bh=False, clears_floor=False))
    d = report.decision(rep)
    assert d["LONG"]["recommendation"] == "do nothing"
    assert "SHORT" in d and d["SHORT"]["recommendation"] == "do nothing"


def test_decision_placebo_noise_downgrades_a_clean_grid():
    rep = _fake_report(_clear_row(), verdict="noise",
                       ladders={"LONG@12": {"incremental": {"hour 0": 1.0}}})
    d = report.decision(rep)
    assert d["LONG"]["recommendation"] == "do nothing"
    assert "placebo" in d["LONG"]["why"]


def test_decision_alerts_when_ci_straddles_zero():
    rep = _fake_report(_clear_row(ci_block=(-0.1, 0.9)),
                       ladders={"LONG@12": {"incremental": {"hour 0": 1.0}}})
    d = report.decision(rep)
    assert d["LONG"]["recommendation"] == "alerts only"


def test_decision_alerts_when_rung2_adds_nothing():
    rep = _fake_report(_clear_row(),
                       ladders={"LONG@12": {"incremental": {"hour 0": -0.2}}})
    d = report.decision(rep)
    assert d["LONG"]["recommendation"] == "alerts only"
    assert "rung 2" in d["LONG"]["why"]


def test_decision_execution_requires_ci_and_increment():
    rep = _fake_report(_clear_row(ci_block=(0.4, 1.2)),
                       ladders={"LONG@12": {"incremental": {"hour 0": 0.8}}})
    d = report.decision(rep)
    assert d["LONG"]["recommendation"] == "execution-grade evidence"
    assert "DEMO" in d["LONG"]["why"], "the §11 gate is named, not implied"


def test_write_serialises_nan_to_null_and_trims_fold_arrays():
    rep = {"provenance": {"symbol": "GC=F"},
           "sort_key": "test",
           "ranked_rows": [{"key": "k", "side": "LONG", "horizon": 12,
                            "n": 5, "mean_net_ticks": float("nan"),
                            "ci_block": (float("nan"), float("inf")),
                            "primary": True}],
           "judgement": {"bh_clear": 0},
           "ladders": {"LONG@12": {"folds": [[1, 2], [3, 4]],
                                   "fold_lines": ["fold 0"]}},
           "caveats": ["one"]}
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "rep.json")
        cp = os.path.join(td, "rep.csv")
        report.write(rep, json_path=jp, csv_path=cp)
        with open(jp, encoding="utf-8") as fh:
            text = fh.read()
        assert "NaN" not in text and "Infinity" not in text
        loaded = json.loads(text)
        assert loaded["ranked_rows"][0]["mean_net_ticks"] is None
        assert "folds" not in loaded["ladders"]["LONG@12"]
        assert loaded["ladders"]["LONG@12"]["fold_lines"] == ["fold 0"]
        with open(cp, encoding="utf-8") as fh:
            lines = fh.read().strip().splitlines()
        assert lines[0].startswith("key,side,horizon")
        assert len(lines) == 2


def test_build_report_matches_the_golden_file():
    # One build per run; the fixture was written by the same function, so
    # cross-process agreement is the determinism proof (and cheaper than a
    # second 1-minute build in-process).
    from harness import fixtures
    rep = report.build_report(fixtures.recorded_window())
    with open(GOLDEN, encoding="utf-8") as fh:
        golden = json.load(fh)
    now = report._jsonable(rep)
    assert now["judgement"]["m_primary"] == golden["judgement"]["m_primary"]
    assert now["judgement"]["bh_clear"] == golden["judgement"]["bh_clear"]
    ranked_now = [(r["key"], r["side"], r["horizon"])
                  for r in now["ranked_rows"]]
    ranked_gold = [(r["key"], r["side"], r["horizon"])
                   for r in golden["ranked_rows"]]
    assert ranked_now == ranked_gold, "the ranked order is the record"
    assert now["ranked_rows"][:5] == golden["ranked_rows"][:5], \
        "the top-5 rows are byte-identical"
    flags_now = [(r["key"], r["side"], r["horizon"], r["clears_bh"],
                  r["clears_floor"])
                 for r in now["ranked_rows"] if r["primary"]]
    flags_gold = [(r["key"], r["side"], r["horizon"], r["clears_bh"],
                   "clears_floor" in r and r["clears_floor"])
                  for r in golden["ranked_rows"] if r["primary"]]
    assert flags_now == flags_gold, "every clears flag matches the fixture"
    assert now["caveats"] == golden["caveats"]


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
