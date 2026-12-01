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
