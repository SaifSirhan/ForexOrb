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
