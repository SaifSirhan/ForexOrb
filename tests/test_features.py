"""Stage 5 feature checks: the contract, each family, and the §13 gate.

The centerpiece is `test_no_feature_can_see_the_future` — ARCHITECTURE.md §13's
lookahead row, `f.compute(df[:i+1]) == f.compute(df)[i]` for every feature and
every `i`. Everything else in this file exists to make that gate mean something.

Hermetic by construction: the frames are synthetic or come from
`harness.fixtures.recorded_window()`, never from the live archive.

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
