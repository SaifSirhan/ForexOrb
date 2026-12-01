"""Stage 5 feature checks: the contract, each family, and the §13 gate.

The centerpiece is `test_no_feature_can_see_the_future` — ARCHITECTURE.md §13's
lookahead row, `f.compute(df[:i+1]) == f.compute(df)[i]` for every feature and
every `i`. Everything else in this file exists to make that gate mean something.

Hermetic where it matters: the frames are synthetic or come from
`harness.fixtures.recorded_window()`. The one exception is the peer context the
Task 6 sweep needs, which reads the live archive — when it holds no peers the
sweep drops the cross_asset columns and still covers every other family,
because those twelve features already have hermetic causality tests above.

Standalone runner (no pytest in this environment): python tests/test_features.py
"""

import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from features import base  # noqa: E402
from features import timing  # noqa: E402
from features import cross_asset  # noqa: E402
from features import momentum  # noqa: E402
from features import volatility  # noqa: E402

import ledger  # noqa: E402
import config  # noqa: E402
import patterns  # noqa: E402


def _frame(n=40, *, tz="UTC", columns=("Open", "High", "Low", "Close")):
    idx = pd.date_range("2024-05-16 00:00", periods=n, freq="h", tz=tz)
    data = {}
    for col in columns:
        data[col] = np.linspace(2000.0, 2000.0 + n - 1, n)
    return pd.DataFrame(data, index=idx)


# ---------------------------------------------------------------- Task 1


def test_duplicate_name_is_refused_naming_the_feature():
    @base.register(name="dup_probe", family="probe", lookback=0)
    def _a(frame):
        return pd.Series(0.0, index=frame.index)

    try:
        @base.register(name="dup_probe", family="probe", lookback=0)
        def _b(frame):
            return pd.Series(1.0, index=frame.index)
    except base.DuplicateFeature as exc:
        assert "dup_probe" in str(exc), str(exc)
    else:
        raise AssertionError("expected DuplicateFeature for a re-registered name")
    finally:
        base.unregister("dup_probe")
    assert "dup_probe" not in base.REGISTRY


def test_build_returns_one_sorted_column_per_feature_on_the_input_index():
    frame = _frame(12)
    made = []
    for nm, fam, val in (("probe_z", "zz", 1.0), ("probe_a", "aa", 2.0)):
        def _mk(_v=val):
            def _fn(frame):
                return pd.Series(_v, index=frame.index)
            return _fn
        base.register(_mk(), name=nm, family=fam, lookback=0)
        made.append(nm)
    try:
        out = base.build(frame, only=made)
        assert list(out.columns) == ["probe_a", "probe_z"], list(out.columns)
        assert out.index.equals(frame.index)
        assert len(out) == len(frame)
        assert out["probe_a"].iloc[0] == 2.0, out["probe_a"].iloc[0]
    finally:
        for nm in made:
            base.unregister(nm)


def test_frame_contract_violations_name_the_broken_thing():
    naive = _frame(8, tz=None)
    try:
        base.build(naive, only=[])
    except base.FrameError as exc:
        assert "tz" in str(exc), str(exc)
    else:
        raise AssertionError("expected FrameError for a naive index")

    no_close = _frame(8, columns=("Open", "High", "Low"))
    try:
        base.build(no_close, only=[])
    except base.FrameError as exc:
        assert "Close" in str(exc), str(exc)
    else:
        raise AssertionError("expected FrameError for a missing Close column")

    backwards = _frame(8).iloc[::-1]
    try:
        base.build(backwards, only=[])
    except base.FrameError as exc:
        assert "ascend" in str(exc).lower(), str(exc)
    else:
        raise AssertionError("expected FrameError for a descending index")


def test_max_lookback_reports_the_largest_and_zero_for_nothing():
    probe = base.Feature("probe_hi", "probe", 24, lambda f: None)
    low = base.Feature("probe_lo", "probe", 1, lambda f: None)
    assert base.max_lookback([probe, low]) == 24
    assert base.max_lookback([low]) == 1
    assert base.max_lookback([]) == 0


def test_only_selects_exactly_the_named_features():
    calls = []

    @base.register(name="probe_counted", family="probe", lookback=0)
    def _counted(frame):
        calls.append("counted")
        return pd.Series(1.0, index=frame.index)

    @base.register(name="probe_skipped", family="probe", lookback=0)
    def _skipped(frame):
        calls.append("skipped")
        return pd.Series(2.0, index=frame.index)

    try:
        out = base.build(_frame(6), only=["probe_counted"])
        assert list(out.columns) == ["probe_counted"]
        assert calls == ["counted"], calls
        assert set(base.names()) >= {"probe_counted", "probe_skipped"}
        assert "probe" in base.families()
    finally:
        base.unregister("probe_counted")
        base.unregister("probe_skipped")


# ---------------------------------------------------------------- Task 2


def _day_frame():
    """24 bars, 2024-05-16 (Thursday) 00:00 .. 23:00 UTC."""
    return _frame(24)


def test_timing_windows_follow_the_config_boundaries():
    frame = _day_frame()
    out = base.build(frame, only=["is_asian_window", "is_london_window"])
    asian = out["is_asian_window"].tolist()
    london = out["is_london_window"].tolist()
    # config.py:209 - 00:00 through 04:00 are Asian; 05:00 is not.
    assert asian == [True] * 5 + [False] * 19, asian
    # [LONDON_OPEN_HOUR, SESSION_END_HOUR) = [5, 21); the 21:00 bar belongs to
    # the next day's Asian range, so the London window ends at 20:00.
    assert london == [False] * 5 + [True] * 16 + [False] * 3, london
    assert sum(asian) + sum(london) == 21, "00-04 and 05-20 tile the day"


def test_rollover_covers_the_2100_bar_only():
    frame = _day_frame()
    out = base.build(frame, only=["is_rollover", "hour"])
    flags = out.loc[out["is_rollover"], "hour"].tolist()
    assert flags == [21], flags


def test_hours_into_london_never_wraps():
    frame = _day_frame()
    col = base.build(frame, only=["hours_into_london"])["hours_into_london"]
    assert col.iloc[3] == -2.0, col.iloc[3]      # 03:00 is two hours to go
    assert col.iloc[5] == 0.0                     # the open itself
    assert col.iloc[20] == 15.0                   # last London bar
    # 21:00-23:00 are not "21 hours into London". Reporting a wrapped number here
    # is how a session feature quietly becomes a time-of-day tautology.
    assert np.isnan(col.iloc[21]), col.iloc[21]
    assert np.isnan(col.iloc[23]), col.iloc[23]


def test_timing_features_ignore_prices_entirely():
    frame = _day_frame()
    named = base.names("timing")
    live = base.build(frame, only=named)
    blind = frame.copy()
    for col in ("Open", "High", "Low", "Close"):
        blind[col] = np.nan
    assert base.build(blind, only=named).equals(live), (
        "a timing feature read a price column")


def test_timing_family_declares_zero_lookback():
    # The claim this protects: calendar features cannot leak, so they must not
    # inflate the embargo harness.splits buys. A stray lookback here would make
    # every fold purge bars it did not need to.
    for name in base.names("timing"):
        assert base.REGISTRY[name].lookback == 0, (name, base.REGISTRY[name].lookback)
    assert base.max_lookback(base.names("timing")) == 0


# ---------------------------------------------------------------- Task 3


def test_atr14_is_ledger_atr_and_nothing_else():
    """One ATR model (ARCHITECTURE.md §8). The feature must equal the definition."""
    rng = np.random.default_rng(2)
    n = 200
    idx = pd.date_range("2024-05-16 00:00", periods=n, freq="h", tz="UTC")
    close = 2000 + np.cumsum(rng.normal(0, 3, n))
    frame = pd.DataFrame({
        "Open": close + rng.normal(0, 1, n),
        "High": close + np.abs(rng.normal(0, 4, n)),
        "Low": close - np.abs(rng.normal(0, 4, n)),
        "Close": close,
    }, index=idx)
    col = base.build(frame, only=["atr14"])["atr14"]
    o, h, l, c = (frame[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    ref = [ledger.atr(h, l, c, i) for i in range(n)]
    for i, want in enumerate(ref):
        if want is None:
            assert np.isnan(col.iloc[i]), f"bar {i}: expected NaN, got {col.iloc[i]}"
        else:
            assert col.iloc[i] == want, f"bar {i}: {col.iloc[i]} != ledger {want}"
    # The declared lookback is the row where the definition starts to exist.
    assert np.isnan(col.iloc[ledger.ATR_PERIOD - 1])
    assert col.iloc[ledger.ATR_PERIOD] == ref[ledger.ATR_PERIOD]


def test_bar_range_and_realised_vol_on_known_numbers():
    flat = _frame(30)
    out = base.build(flat, only=["bar_range", "realised_vol12"])
    # _frame ramps all four columns identically, so High == Low every bar.
    assert (out["bar_range"] == 0.0).all(), out["bar_range"].iloc[:3].tolist()
    assert out["realised_vol12"].iloc[:12].isna().all(), "needs 13 closes"

    # realised_vol12 is the sample std of the last 12 one-bar log returns, and
    # it is checked against that definition rather than against a hoped-for
    # zero: a *linear* price ramp does not have constant log returns (log(1 + s/c)
    # shrinks as c grows), so its measured vol is 8.96e-07, not nil. Asserting
    # 0.0 here would fail on arithmetic instead of catching a bug.
    lc = np.log(flat["Close"].to_numpy())
    ref = float(np.std(lc[1:13] - lc[0:12], ddof=1))
    assert abs(out["realised_vol12"].iloc[12] - ref) < 1e-15, (
        out["realised_vol12"].iloc[12], ref)
    assert ref < 1e-6, ref

    # A genuinely dead close has no dispersion at all.
    idx = pd.date_range("2024-05-16 00:00", periods=20, freq="h", tz="UTC")
    still = np.full(20, 2000.0)
    still_frame = pd.DataFrame({"Open": still, "High": still, "Low": still,
                                "Close": still}, index=idx)
    vol = base.build(still_frame, only=["realised_vol12"])["realised_vol12"]
    assert vol.iloc[12] == 0.0, vol.iloc[12]

    # And bar_range is not trivially zero: hand-set wicks, High - Low.
    wick_idx = pd.date_range("2024-05-16 00:00", periods=3, freq="h", tz="UTC")
    wicks = pd.DataFrame({"Open": 2000.0, "High": [2001.0, 2005.0, 2002.0],
                          "Low": [1999.0, 1998.0, 2000.0], "Close": 2000.0},
                         index=wick_idx)
    got = base.build(wicks, only=["bar_range"])["bar_range"].tolist()
    assert got == [2.0, 7.0, 2.0], got


def _asian_frame():
    """One UTC day: 00:00-04:00 prints a 20-point range, then it drifts flat."""
    idx = pd.date_range("2024-05-16 00:00", periods=24, freq="h", tz="UTC")
    close = np.full(24, 2000.0)
    high = np.full(24, 2000.5)
    low = np.full(24, 1999.5)
    high[2] = 2010.0            # the window's high
    low[3] = 1990.0             # the window's low
    return pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close},
                        index=idx)


def test_asian_width_is_in_points_not_pips():
    """The section 2 unit trap: a silent /tick_usd inflated gold ~1000x."""
    frame = _asian_frame()
    out = base.build(frame, only=["asian_width", "asian_position"])
    tick = config.tick_usd("GC=F")
    assert out["asian_width"].iloc[5] == 20.0, out["asian_width"].iloc[5]
    assert out["asian_width"].iloc[5] != 20.0 / tick, "someone divided by a tick"
    # The range is the *completed* 00:00-04:00 window, so it exists from 05:00
    # and stays put through the session. A half-printed range is not the Asian
    # range, and calling it that would let a 02:00 bar claim to know it.
    assert np.isnan(out["asian_width"].iloc[2]), out["asian_width"].iloc[2]
    assert np.isnan(out["asian_width"].iloc[4]), "the window is still open"
    assert out["asian_width"].iloc[6] == 20.0
    assert out["asian_width"].iloc[20] == 20.0
    # 21:00 on belongs to the next day's range, which has not printed yet.
    assert np.isnan(out["asian_width"].iloc[21]), out["asian_width"].iloc[21]
    assert np.isnan(out["asian_width"].iloc[0]), out["asian_width"].iloc[0]
    # close 2000 in [1990, 2010] is dead centre.
    assert out["asian_position"].iloc[5] == 0.5, out["asian_position"].iloc[5]
    assert out["asian_position"].iloc[20] == 0.5


def test_asian_position_is_nan_on_a_flat_range():
    idx = pd.date_range("2024-05-16 00:00", periods=8, freq="h", tz="UTC")
    same = np.full(8, 2000.0)
    frame = pd.DataFrame({"Open": same, "High": same, "Low": same, "Close": same},
                         index=idx)
    col = base.build(frame, only=["asian_position"])["asian_position"]
    # A zero-width range has no position. Reporting 0.0 would read as "at the
    # bottom of the range", which is a signal, and a false one.
    assert col.isna().all(), col.tolist()


def test_gap_bars_reports_the_weekend_hole_instead_of_zero():
    idx = pd.DatetimeIndex(["2024-05-17 19:00", "2024-05-17 20:00",
                            "2024-05-20 18:00", "2024-05-20 19:00"], tz="UTC")
    v = np.full(4, 2000.0)
    frame = pd.DataFrame({"Open": v, "High": v, "Low": v, "Close": v}, index=idx)
    col = base.build(frame, only=["gap_bars"])["gap_bars"]
    assert np.isnan(col.iloc[0]), "no previous bar to measure from"
    assert col.iloc[1] == 0, col.iloc[1]
    # Friday 20:00 -> Monday 18:00 is 70 hours; 69 of them are missing bars.
    assert col.iloc[2] == 69, col.iloc[2]
    assert col.iloc[3] == 0, col.iloc[3]


def test_asian_range_needs_the_whole_window():
    """A hole in the session is missing data, not a narrow range (section 6)."""
    frame = _asian_frame().drop(pd.Timestamp("2024-05-16 02:00", tz="UTC"))
    out = base.build(frame, only=["asian_width", "gap_bars"])
    # The 2010 high was printed at 02:00. Without that bar the window reads
    # 2000.5-1990 = 10.5 instead of 20.0: half the range, presented as fact.
    assert np.isnan(out["asian_width"].loc[pd.Timestamp("2024-05-16 05:00", tz="UTC")]),\
        "a 4-bar window was reported as the Asian range"
    assert out["gap_bars"].loc[pd.Timestamp("2024-05-16 03:00", tz="UTC")] == 1


def test_volatility_lookbacks_match_their_dependencies():
    want = {
        "atr14": ledger.ATR_PERIOD,
        "bar_range": 0,
        "realised_vol12": 12,
        "gap_bars": 1,
        "asian_width": config.SESSION_END_HOUR - config.ASIAN_START_HOUR - 1,
        "asian_position": config.SESSION_END_HOUR - config.ASIAN_START_HOUR - 1,
    }
    for name, lb in want.items():
        assert base.REGISTRY[name].lookback == lb, (
            name, base.REGISTRY[name].lookback, lb)
    assert base.max_lookback(base.names("volatility")) == 20


def _ramp(n=40, start=2000.0, step=2.0):
    """_frame ramps every column by construction; this makes a known price step."""
    idx = pd.date_range("2024-05-16 00:00", periods=n, freq="h", tz="UTC")
    close = start + step * np.arange(n, dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5,
                         "Close": close}, index=idx)


def test_ret_features_are_backward_and_exact():
    frame = _ramp(40, 2000.0, 2.0)
    out = base.build(frame, only=["ret1", "ret4", "ret12", "ret24"])
    for name, n in (("ret1", 1), ("ret4", 4), ("ret12", 12), ("ret24", 24)):
        col = out[name]
        assert col.iloc[:n].isna().all(), f"{name} is defined before {n} bars"
        assert abs(col.iloc[n] - np.log((2000.0 + 2.0 * n) / 2000.0)) < 1e-12, (
            name, col.iloc[n])
        assert col.iloc[n:].gt(0).all(), f"{name} went negative on a rising close"


def test_dist_high_and_low_point_at_the_prior_window_only():
    """Positive means this bar cleared the lookback; the spike sits outside."""
    closes = np.array([100.0] * 24 + [150.0] + [100.0] * 10)
    idx = pd.date_range("2024-05-16 00:00", periods=len(closes), freq="h", tz="UTC")
    frame = pd.DataFrame({"Open": closes, "High": closes + 1, "Low": closes - 1,
                          "Close": closes}, index=idx)
    out = base.build(frame, only=["dist_high24", "dist_low24"])
    assert out["dist_high24"].iloc[:24].isna().all()
    # bar 24 is the spike: it cleared a flat 100 field by +50.
    assert out["dist_high24"].iloc[24] == 50.0, out["dist_high24"].iloc[24]
    assert out["dist_low24"].iloc[24] == 50.0
    # bar 30 sits under it again, and the window still holds the spike
    # (bars 6..29), so the distance goes negative rather than resetting.
    assert out["dist_high24"].iloc[30] == -50.0, out["dist_high24"].iloc[30]
    assert out["dist_low24"].iloc[30] == 0.0


def test_trend_slope_is_the_real_ols_slope():
    frame = _ramp(40, 2000.0, 2.0)
    col = base.build(frame, only=["trend_slope10"])["trend_slope10"]
    assert col.iloc[:patterns.TREND_LOOKBACK - 1].isna().all()
    assert col.iloc[patterns.TREND_LOOKBACK:].notna().all()
    assert abs(col.iloc[12] - 2.0) < 1e-9, col.iloc[12]

    rng = np.random.default_rng(3)
    n = 60
    idx = pd.date_range("2024-05-16 00:00", periods=n, freq="h", tz="UTC")
    walk = 2000 + np.cumsum(rng.normal(0, 5, n))
    messy = pd.DataFrame({"Open": walk, "High": walk + 1, "Low": walk - 1,
                          "Close": walk}, index=idx)
    got = base.build(messy, only=["trend_slope10"])["trend_slope10"]
    k = patterns.TREND_LOOKBACK
    for i in (12, 30, 59):
        want = float(np.polyfit(np.arange(k), walk[i - k + 1:i + 1], 1)[0])
        assert abs(got.iloc[i] - want) < 1e-9, (i, got.iloc[i], want)


def test_momentum_lookbacks_and_no_forward_names():
    want = {"ret1": 1, "ret4": 4, "ret12": 12, "ret24": 24,
            "dist_high24": 24, "dist_low24": 24,
            "trend_slope10": patterns.TREND_LOOKBACK - 1}
    for name, lb in want.items():
        assert base.REGISTRY[name].lookback == lb, (
            name, base.REGISTRY[name].lookback, lb)
    # labels/triple_barrier.py owns the forward view. A feature that reads
    # tomorrow's close would make every OOS number in the report a fiction, so
    # the name itself is not allowed anywhere in the registry.
    forward = [n for n in base.REGISTRY if n.startswith(("fwd_", "next_", "future_"))]
    assert not forward, forward


# ---------------------------------------------------------------- Task 5


def _gold(n=6):
    idx = pd.date_range("2024-05-16 00:00", periods=n, freq="h", tz="UTC")
    c = np.full(n, 2000.0)
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c},
                        index=idx)


def _peer(stamps, closes):
    idx = pd.DatetimeIndex([pd.Timestamp(s, tz="UTC") for s in stamps])
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}, index=idx)


def _ctx(pairs):
    return {"peers": dict(pairs)}


def test_asof_never_reaches_a_peer_bar_that_has_not_closed():
    gold = _gold(5)
    # 100 -> 110 -> 125 is deliberately not geometric: a sequence whose two
    # returns are equal could not tell "used the 02:00 print" apart from
    # "used the 01:00 print".
    ctx = _ctx([("DXY", _peer(["2024-05-16 00:00", "2024-05-16 01:00",
                               "2024-05-16 02:00", "2024-05-16 05:00"],
                              [100.0, 110.0, 125.0, 1000.0]))])
    col = base.build(gold, only=["DXY_ret1"], ctx=ctx)["DXY_ret1"]
    # The gold bar stamped 02:00 closes at the same instant as the DXY bar
    # stamped 02:00, so that print is known to it.
    assert abs(col.iloc[2] - np.log(125.0 / 110.0)) < 1e-12, col.iloc[2]
    assert abs(col.iloc[1] - np.log(110.0 / 100.0)) < 1e-12, col.iloc[1]
    # Every gold bar through 04:00 keeps resolving to the 02:00 print.
    assert abs(col.iloc[4] - np.log(125.0 / 110.0)) < 1e-12, col.iloc[4]
    # The 05:00 spike is a 2.08-log move if it leaks. It must not appear.
    assert col.max() < 0.2, col.tolist()


def test_a_peer_revision_moves_the_revision_and_the_rows_after():
    """The point-in-time row of ARCHITECTURE.md section 13."""
    gold = _gold(5)
    stamps = ["2024-05-16 00:00", "2024-05-16 01:00", "2024-05-16 02:00",
              "2024-05-16 03:00"]
    before = base.build(gold, only=["DXY_ret1", "DXY_age_min"],
                        ctx=_ctx([("DXY", _peer(stamps, [100.0, 101.0, 102.0, 103.0]))]))
    # A revision lands on the 02:00 print *after* it was first reported.
    after = base.build(gold, only=["DXY_ret1", "DXY_age_min"],
                       ctx=_ctx([("DXY", _peer(stamps, [100.0, 101.0, 999.0, 103.0]))]))
    # Rows 0-1 resolve to the untouched 00:00 and 01:00 prints.
    pd.testing.assert_series_equal(before["DXY_ret1"].iloc[:2],
                                   after["DXY_ret1"].iloc[:2])
    pd.testing.assert_series_equal(before["DXY_age_min"].iloc[:2],
                                   after["DXY_age_min"].iloc[:2])
    # The row that resolves to the revised print does see it, and so does the
    # row after it — a feature that ignored restatements would be stale, not
    # causal.
    assert abs(after["DXY_ret1"].iloc[2] - np.log(999.0 / 101.0)) < 1e-12
    assert before["DXY_ret1"].iloc[3] != after["DXY_ret1"].iloc[3], (
        "the revision did not reach the bar it should affect")
    assert abs(after["DXY_ret1"].iloc[3] - np.log(103.0 / 999.0)) < 1e-12


def test_an_earlier_peer_bar_moves_the_early_values():
    """Not frozen: a series that ignores data arriving *before* its window is
    being cached wrong, and that looks identical to causality until it matters."""
    gold = _gold(4)
    narrow = base.build(gold, only=["DXY_ret1"],
                        ctx=_ctx([("DXY", _peer(["2024-05-16 01:00",
                                                 "2024-05-16 02:00"],
                                                [100.0, 110.0]))]))
    wide = base.build(gold, only=["DXY_ret1"],
                      ctx=_ctx([("DXY", _peer(["2024-05-16 00:00",
                                               "2024-05-16 01:00",
                                               "2024-05-16 02:00"],
                                              [90.0, 100.0, 110.0]))]))
    assert np.isnan(narrow["DXY_ret1"].iloc[0]), "no peer bar at or before 00:00"
    assert abs(wide["DXY_ret1"].iloc[1] - np.log(100.0 / 90.0)) < 1e-12, (
        "backfilling an earlier bar changed nothing")


def test_age_reports_the_hole_instead_of_hiding_it():
    gold = _gold(5)
    out = base.build(gold, only=["DXY_ret1", "DXY_age_min"],
                     ctx=_ctx([("DXY", _peer(["2024-05-16 00:00",
                                              "2024-05-16 03:00"],
                                             [100.0, 121.0]))]))
    # 01:00 and 02:00 still resolve to the 00:00 print. The value is carried and
    # the age says so; nothing is interpolated across the missing hours.
    assert out["DXY_age_min"].iloc[0] == 0.0
    assert out["DXY_age_min"].iloc[1] == 60.0
    assert out["DXY_age_min"].iloc[2] == 120.0
    assert out["DXY_age_min"].iloc[3] == 0.0
    assert np.isnan(out["DXY_ret1"].iloc[0]), "no prior peer bar to difference"
    assert abs(out["DXY_ret1"].iloc[4] - np.log(121.0 / 100.0)) < 1e-12


def test_a_second_resolution_peer_still_joins():
    """The archive stores epoch seconds, the pinned fixture is microseconds.

    merge_asof refuses mismatched datetime64 units, so a real 1h peer read
    against a real gold frame used to raise MergeError while every synthetic
    test here stayed green.
    """
    gold = _gold(4)
    gold.index = gold.index.as_unit("us")
    peer = _peer(["2024-05-16 00:00", "2024-05-16 01:00", "2024-05-16 02:00"],
                 [100.0, 110.0, 125.0])
    peer.index = peer.index.as_unit("s")
    out = base.build(gold, only=["DXY_ret1", "DXY_age_min"], ctx=_ctx([("DXY", peer)]))
    assert abs(out["DXY_ret1"].iloc[2] - np.log(125.0 / 110.0)) < 1e-12
    assert out["DXY_age_min"].iloc[3] == 60.0


def test_cross_asset_names_come_from_the_instrument_registry():
    peers = [v["label"] for v in config.INSTRUMENTS.values() if v["role"] == "peer"]
    targets = [v["label"] for v in config.INSTRUMENTS.values() if v["role"] == "target"]
    registered = base.names("cross_asset")
    for label in peers:
        assert f"{label}_ret1" in registered, label
        assert f"{label}_age_min" in registered, label
    for label in targets:
        assert not any(n.startswith(label) for n in registered), (
            f"the target instrument {label} cannot be its own peer feature")


def test_missing_peer_context_names_the_loader():
    try:
        base.build(_gold(3), only=["DXY_ret1"])
    except base.MissingContext as exc:
        assert "load_peers" in str(exc), str(exc)
    else:
        raise AssertionError("expected MissingContext without a peer ctx")


def test_load_peers_reads_once_per_instrument_not_once_per_feature():
    calls = []

    def fake_loader(symbol, tf):
        calls.append((symbol, tf))
        return _peer(["2024-05-16 00:00", "2024-05-16 01:00"], [100.0, 101.0]), "fake"

    ctx = cross_asset.load_peers("1h", loader=fake_loader)
    n_peers = len([s for s, v in config.INSTRUMENTS.items() if v["role"] == "peer"])
    assert len(calls) == n_peers, calls
    assert set(calls) == {(s, "1h") for s, v in config.INSTRUMENTS.items()
                          if v["role"] == "peer"}
    assert len(ctx["peers"]) == n_peers


def test_cross_asset_reads_no_gold_bars_so_it_adds_no_lookback():
    # lookback counts bars of *this frame*. A peer is external context, so the
    # embargo must not grow by 24 hours of DXY history it never touches.
    for name in base.names("cross_asset"):
        assert base.REGISTRY[name].lookback == 0, name


# ---------------------------------------------------------------- Task 6
#
# The section 13 gate. These are the only checks in this file that run against
# the pinned recorded slice: a lookahead proof means nothing on a 40-bar
# synthetic ramp, where every feature is defined from bar 0.

_CACHE = {}


def _recorded():
    """(gold slice, peer ctx), read once for the whole file."""
    if not _CACHE:
        from harness import fixtures
        _CACHE["gold"] = fixtures.recorded_window()
        try:
            _CACHE["ctx"] = cross_asset.load_peers("1h")
        except Exception:  # noqa: BLE001 - no archive on a fresh clone
            _CACHE["ctx"] = {"peers": {}}
    return _CACHE["gold"], _CACHE["ctx"]


# 431 bars apart gives 32 prefixes over 13,735 rows for ~13 s. The stride is
# deliberately not a multiple of 24 or 7: a round stride would test one hour of
# the day and one weekday 32 times instead of walking the calendar.
GATE_STRIDE = 431
HORIZON = 12


def _gate_names():
    if _recorded()[1]["peers"]:
        return list(base.names())
    return [n for n in base.names() if base.REGISTRY[n].family != "cross_asset"]


def _ctx_at(ctx, stamp):
    """Peers cut at `stamp` — exactly what a live run could have read then."""
    return {"peers": {lbl: pf[pf.index <= stamp] for lbl, pf in ctx["peers"].items()}}


def _lookahead_breaks(names, frame, ctx, *, stride=GATE_STRIDE):
    """Every (feature, row, full, prefix) disagreement, through the build path."""
    full = base.build(frame, only=names, ctx=ctx)
    out = []
    for i in range(0, len(frame), stride):
        pctx = _ctx_at(ctx, frame.index[i]) if ctx["peers"] else ctx
        got = base.build(frame.iloc[:i + 1], only=names, ctx=pctx)
        for name in names:
            a = float(full[name].iloc[i])
            b = float(got[name].iloc[-1])
            if np.isnan(a) != np.isnan(b):
                out.append((name, i, a, b))
            elif not np.isnan(a) and abs(a - b) > 1e-12 * max(1.0, abs(a)):
                out.append((name, i, a, b))
    return out


def test_no_feature_can_see_the_future():
    frame, ctx = _recorded()
    names = _gate_names()
    assert len(names) >= len(base.names()) - 12, (
        "the sweep has to cover every family; cross_asset is the only one that "
        "may drop, and only when the archive holds no peers")
    breaks = _lookahead_breaks(names, frame, ctx)
    assert not breaks, f"{len(breaks)} lookahead breaks, first: {breaks[:4]}"


def test_a_planted_forward_look_is_caught_by_the_same_gate():
    """Without this the check above could be passing because it measures nothing."""
    def _next_close(frame):
        return frame["Close"].shift(-1) / frame["Close"] - 1.0

    base.register(_next_close, name="_probe_next_close", family="probe",
                  lookback=0)
    try:
        frame, ctx = _recorded()
        breaks = _lookahead_breaks(["_probe_next_close"], frame, ctx)
        assert breaks, "the gate did not notice a feature reading tomorrow's close"
        name, i, full_v, prefix_v = breaks[0]
        assert np.isnan(prefix_v) and not np.isnan(full_v), (
            "a 1-bar leak must show as defined in the full build and NaN in the "
            "prefix build, not as a numeric disagreement")
        assert len(breaks) >= 30, f"only {len(breaks)} prefixes caught it"
    finally:
        assert base.unregister("_probe_next_close")
    assert "_probe_next_close" not in base.REGISTRY


def test_no_feature_is_defined_before_it_declares():
    frame, ctx = _recorded()
    full = base.build(frame, ctx=ctx)
    early = {n: base.REGISTRY[n].lookback for n in base.names()
             if base.REGISTRY[n].lookback
             and not full[n].iloc[:base.REGISTRY[n].lookback].isna().all()}
    assert not early, f"defined before its declared lookback: {early}"


TIGHT = ("atr14", "realised_vol12", "gap_bars", "ret1", "ret4", "ret12",
         "ret24", "dist_high24", "dist_low24", "trend_slope10")


def test_a_declared_lookback_is_not_padding():
    """For the price families the lookback is the exact row the feature starts.

    asian_width and the peer columns are absent on purpose: they need a whole
    session window and a whole peer archive respectively, so their first
    definition lags the floor. The check above covers those.
    """
    frame, ctx = _recorded()
    full = base.build(frame, ctx=ctx)
    loose = {}
    for name in TIGHT:
        lookback = base.REGISTRY[name].lookback
        finite = ~np.isnan(full[name].to_numpy(dtype=float))
        first = int(finite.argmax()) if finite.any() else -1
        if first != lookback:
            loose[name] = {"declared": lookback, "first_finite": first}
    assert not loose, f"declared lookback disagrees with the data: {loose}"


def test_the_pinned_slice_builds_every_registered_feature():
    frame, ctx = _recorded()
    built = base.build(frame, ctx=ctx)
    assert list(built.columns) == sorted(
        base.REGISTRY, key=lambda k: (base.REGISTRY[k].family, k))
    assert built.index.equals(frame.index)
    assert base.max_lookback() == 24, base.max_lookback()
    dead = {n: float(np.isnan(c.to_numpy(dtype=float)).mean())
            for n, c in built.items()
            if np.isnan(c.to_numpy(dtype=float)).mean() > 0.5}
    assert not dead, f"a feature is more than half empty on the record: {dead}"


def _span_clear(train, test, *, lookback, horizon):
    """Whether the two bars' spans can share a bar at all.

    A train row spans [t - lookback, t + horizon] and a test row spans
    [j - lookback, j + horizon], so nothing is shared once
    test[0] - train[-1] > lookback + horizon. That is section 7's "embargo
    extends the purge by the longest feature lookback" written as a number.
    """
    return int(test[0]) - int(train[-1]) - (lookback + horizon)


def test_the_embargo_is_what_separates_the_two_spans():
    from harness import splits

    frame, _ctx = _recorded()
    lookback = base.max_lookback()
    assert lookback > 0

    wired = splits.walk_forward(len(frame), min_train=2000, folds=5,
                                purge=HORIZON, embargo=lookback)
    for fold in wired:
        assert splits.label_overlap(fold["train"], fold["test"], HORIZON) == 0
        assert _span_clear(fold["train"], fold["test"], lookback=lookback,
                           horizon=HORIZON) > 0, fold["fold"]

    # Purge alone answers the label and nothing else, which is the half of the
    # claim the embargo carries. If embargo=0 also came out clear, the wired
    # assertion above would be proving the split, not the wiring.
    purge_only = splits.walk_forward(len(frame), min_train=2000, folds=5,
                                     purge=HORIZON, embargo=0)
    assert all(splits.label_overlap(f["train"], f["test"], HORIZON) == 0
               for f in purge_only)
    still_touching = [f["fold"] for f in purge_only
                      if _span_clear(f["train"], f["test"], lookback=lookback,
                                     horizon=HORIZON) <= 0]
    assert still_touching == [0, 1, 2, 3, 4], still_touching

    naked = splits.walk_forward(len(frame), min_train=2000, folds=5)
    assert all(splits.label_overlap(f["train"], f["test"], HORIZON) == HORIZON
               for f in naked), "an unpurged split should leak exactly horizon"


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
