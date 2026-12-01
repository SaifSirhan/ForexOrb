# ForexOrb Stage 4 — the harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `harness/` — purged walk-forward splits, block-aware metrics, multiple-comparison correction and a random-label placebo — and prove it re-derives every number recorded in ARCHITECTURE.md §2/§3 from pinned fixtures.

**Architecture:** The harness is the single source of truth for whether a claim is a result (ARCHITECTURE.md §5, §7). Stage 4 gives it no model and no features: it is validated against the *record*, i.e. the measured numbers from §3, which came from `backtest.py`, `patterns.py` and `ledger.py` over GC=F 1h bars up to 2026-10-08. Those three modules stay the live carriers; the harness generalises their statistics to the overlapping-window case they cannot handle, and never re-implements their cost model or fill arithmetic.

**Tech Stack:** Python 3.11.9, numpy, pandas, scipy 1.17.1 (installed — no new dependencies). Standalone `[PASS]/[FAIL]` test runners (no pytest in this environment).

**Spec:** [ARCHITECTURE.md](../../ARCHITECTURE.md) — §3 (the record), §5 (layering invariant), §7 (the harness modules and why each is mandatory), §12 item 4 (this stage), §13 (the reproduction/purge/placebo/calibration test table).

## Global Constraints

- Python 3.11.9 via pyenv-win. No new third-party dependencies: numpy, pandas and scipy are already installed; scikit-learn stays unused until Stage 7.
- `harness/__init__.py` imports nothing, exactly like `labels/__init__.py`: the GUI must never pay for a research stack it does not use.
- The frame contract is verbatim from [bars.py](../../bars.py) / §6: tz-aware UTC `DatetimeIndex` named `time`, columns `Open/High/Low/Close`, sorted ascending, no NaN closes.
- One definition of "went up": strictly-positive forward change, zeros are misses — inherited from `backtest.outcome` and `ledger.stats`. Never redefine it in the harness.
- One fill/cost model: the harness calls `ledger.expectancy_interval` and `ledger.counted_pnls` rather than writing a second bootstrap for the live number. `labels/` keeps one ATR and no cost constants; the harness keeps no cost constants either.
- Every randomised routine takes an explicit `seed` and constructs its own `random.Random(seed)` / `numpy.random.default_rng(seed)`. No global RNG state.
- Peers and macro enter through *returns*, and not at all in this stage (§12 item 5 is Stage 5).
- Test suite runs are standalone scripts: `python tests/test_harness.py` prints one line per check plus `N/M passed` and exits non-zero on any failure.
- Never read or print `.env` values. Scratch probes go in gitignored `logs/_*.py` (multi-line `python -c` breaks under pyenv-win on Git Bash) and are deleted before the task's commit.
- The recorded anchors in §2/§3 are asserted, not approximated away: any delta between the record and the re-derivation is printed and disclosed, never absorbed into a wider tolerance silently.

---

## Measured ground truth (verified while writing this plan)

Every anchor the harness must reproduce was re-derived on 2026-12-01 from `logs/forex.db` (GC=F 1h, sliced to `index <= 2026-10-08 23:59`, 13,735 bars) before this plan was written:

| Record (§2/§3) | Re-derived | Match |
|---|---|---|
| 13,721 bars in the sample | 13,735 bars in the pinned slice | +14 bars — the doc quoted the archive as fetched earlier; disclosed, not hidden |
| `bullish_engulfing` +12: 353/643 = 54.9%, base 54.6% | 353/643 = 0.5490, `p_up` = 0.5459 | exact |
| Guard #3: n=602, mean +1.00/trade, CI [−0.06, +2.11] | n=602, mean 1.0014, CI [−0.06, +2.11] | exact |
| Tuesday +12h: n=2,813, win 58.7%, +14.25 bps, naive t=7.70 | n=2,813, win 58.656%, +14.25 bps, t=7.70 | exact |
| effective sample ~234, honest t ~2.2 | `effective_n(2813,12)=234`, n/√h t=2.22 | exact |
| 29 buckets: 3 / 6 / 6 clear p<0.05 at h=1/4/12 | 3 / 6 / 6 | exact |
| 21:00 bucket: +22 bps at n=171 | +22.39 bps at n=171 | exact |

The Newey-West t and the BH survivor count for the same grids are *not* in the record — they are new outputs this stage produces, and Task 3/Task 4 measure them and pin them.

## File Structure

| Path | Responsibility |
|---|---|
| Create `tests/make_fixtures.py` | One-shot, offline builder: slices the recorded window out of the live archive and writes the two fixtures. Never imported by a test. |
| Create `tests/fixtures/gc1h_recorded_window.csv.gz` | The pinned GC=F 1h bar window (2024-05-16 → 2026-10-08). Makes the whole stage hermetic: no DB, no network. |
| Create `tests/fixtures/ledger_1h_counted_pnls.json` | The 602 time-ordered counted trade P&Ls that produced §2's CI. |
| Create `tests/fixtures/record.json` | The §2/§3 anchor values transcribed by hand from ARCHITECTURE.md, with per-anchor tolerances. |
| Create `harness/__init__.py` | Package marker; imports nothing. |
| Create `harness/fixtures.py` | The only module that knows fixture paths, plus the record loader. |
| Create `harness/splits.py` | Purged walk-forward folds with embargo, and the overlap probe. |
| Create `harness/metrics.py` | Naive vs block-aware statistics: `fast_stats`, `summary`, Newey-West SE, circular block bootstrap CI, `effective_n`, hit rate, profit factor, max drawdown. |
| Create `harness/grid.py` | The 24 hour + 5 weekday bucket grid §3 measured, expressed as candidate populations. |
| Create `harness/correction.py` | Benjamini-Hochberg FDR, Bonferroni t-floor, expected false positives. |
| Create `harness/placebo.py` | Random-label placebo: permute bucket membership, re-run the identical grid, judge the gap. |
| Create `harness/repro.py` | CLI: re-derive every anchor and diff it against the record. §13's Reproduction row. |
| Create `tests/test_harness.py` | 30 checks for the above. |
| Modify `tests/README.md` | Document the harness suite; retire the stale promise of Stage-4 RAG fixtures. |

---

## Task 1: Pin the recorded sample so the harness has something to be judged against

**Files:**
- Create: `tests/make_fixtures.py`
- Create: `harness/__init__.py`
- Create: `harness/fixtures.py`
- Create: `tests/fixtures/record.json` (via `tests/make_fixtures.py`, then hand-checked)
- Test: `tests/test_harness.py`

**Interfaces:**
- Consumes: `backtest.load_bars(symbol, tf, prefer)` → `(frame, source)`; `ledger.counted_pnls(trades)`, `ledger.simulate(bars, symbol, tf, persist=False)`.
- Produces: `harness.fixtures.RECORDED_WINDOW = ("2024-05-16", "2026-10-08")`, `FIXTURE_DIR`, `BARS_FILE`, `PNLS_FILE`, `RECORD_FILE`, `recorded_window() -> pd.DataFrame`, `recorded_pnls() -> list[float]`, `record() -> dict`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_harness.py`:

```python
"""Stage 4 harness checks.

Hermetic by construction: the recorded GC=F 1h window and the 602 counted
trade P&Ls are pinned in tests/fixtures/, so no check touches logs/forex.db
or the network. That is what makes the §13 reproduction row a real gate — a
suite that reads a growing archive cannot reproduce a fixed number.
"""

import json
import os
import sys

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


def test_missing_fixture_names_the_builder(tmp_path):
    # The loader must tell a fresh clone what to run, not just raise.
    try:
        fixtures._load_window(os.path.join(tmp_path, "nope.csv.gz"))
    except FileNotFoundError as exc:
        assert "make_fixtures.py" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python tests/test_harness.py`
Expected: `ModuleNotFoundError: No module named 'harness'`, 0/5 passed, exit code non-zero.

- [ ] **Step 3: Write the package marker and the loader**

Create `harness/__init__.py`:

```python
"""The measurement spine (ARCHITECTURE.md §7).

Imports nothing on purpose. Every entry point here is a CLI or a test, and
the GUI must not pay for a research stack it never calls.
"""
```

Create `harness/fixtures.py`:

```python
"""Pinned copies of the sample the record was measured on.

ARCHITECTURE.md §13 makes the harness prove itself against §3's numbers.
Those numbers were measured over GC=F 1h bars ending 2026-10-08, and the
live archive keeps growing past that date, so "reproduce the record" and
"read the archive" are contradictory instructions. The fix is to freeze the
recorded window: this module reads it out of tests/fixtures/, which
tests/make_fixtures.py writes once from the archive.

Nothing in this module imports the archive or the network.
"""

import gzip
import json
import os

import pandas as pd

FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests", "fixtures",
)
BARS_FILE = os.path.join(FIXTURE_DIR, "gc1h_recorded_window.csv.gz")
PNLS_FILE = os.path.join(FIXTURE_DIR, "ledger_1h_counted_pnls.json")
RECORD_FILE = os.path.join(FIXTURE_DIR, "record.json")

# The window §3 measured, inclusive of both endpoints by calendar date.
RECORDED_WINDOW = ("2024-05-16", "2026-10-08")
SYMBOL = "GC=F"
TF = "1h"

_BUILD_HINT = "run: python tests/make_fixtures.py"


def _load_window(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing fixture {os.path.basename(path)} - {_BUILD_HINT}")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        frame = pd.read_csv(fh)
    frame.index = pd.to_datetime(frame["time"], utc=True)
    frame.index.name = "time"
    return frame[["Open", "High", "Low", "Close"]].sort_index()


def recorded_window():
    """The frozen GC=F 1h bars of §3, as a contract-compliant frame."""
    return _load_window(BARS_FILE)


def recorded_pnls():
    """The 602 counted 1h trade P&Ls, ordered by exit time then id."""
    if not os.path.exists(PNLS_FILE):
        raise FileNotFoundError(
            f"missing fixture {os.path.basename(PNLS_FILE)} - {_BUILD_HINT}")
    with open(PNLS_FILE, encoding="utf-8") as fh:
        return json.load(fh)["pnls"]


def record():
    """The §2/§3 anchor values, transcribed from ARCHITECTURE.md by hand."""
    with open(RECORD_FILE, encoding="utf-8") as fh:
        return json.load(fh)
```

- [ ] **Step 4: Write the fixture builder**

Create `tests/make_fixtures.py`:

```python
"""Freeze the sample ARCHITECTURE.md §3 was measured on.

Run once, offline, from a repository whose archive already holds the window:

    python tests/make_fixtures.py

It reads logs/forex.db through backtest.load_bars, slices the recorded
window, and writes three files into tests/fixtures/. The bars and the trade
P&Ls come from the archive; record.json is transcribed by hand from the
document, because a fixture generated by the code under test would only
prove that the code agrees with itself.
"""

import gzip
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd  # noqa: E402

import backtest  # noqa: E402
import ledger  # noqa: E402
from harness import fixtures  # noqa: E402

# §2 and §3 verbatim, so the reproduction gate argues against the document
# rather than against a re-measurement.
RECORD = {
    "source": "ARCHITECTURE.md sections 2 and 3, verified against "
              "logs/forex.db on 2026-12-01",
    "window": {
        "first": "2024-05-16",
        "last": "2026-10-08",
        # The document counts 13,721 rows; the same slice re-derived from the
        # archive holds 13,735. The band records that delta instead of
        # pretending the two numbers are the same measurement.
        "bars_documented": 13721,
        "bars_min": 13721,
        "bars_max": 13760,
    },
    "engulf": {
        "pattern": "bullish_engulfing", "horizon": 12,
        "wins": 353, "n": 643, "rate": 0.549, "base_p_up": 0.546,
        "tol_rate": 0.001, "tol_base": 0.001,
    },
    "ledger": {
        "n": 602, "mean": 1.0014, "ci_low": -0.06, "ci_high": 2.11,
        "tol_mean": 0.005, "tol_ci": 0.015,
    },
    "tuesday": {
        "horizon": 12, "n": 2813, "win_rate": 0.587, "mean_bps": 14.25,
        "t_naive": 7.70, "eff_n": 234, "t_honest": 2.2, "tol_t": 0.05,
    },
    "buckets": {
        # 24 open-hour + 5 weekday buckets; naive two-sided t at p<0.05.
        "m": 29, "naive_clear": {"1": 3, "4": 6, "12": 6},
        "expected_false_positives": 1.45,
    },
    "rollover": {
        # §3 trap 2: the emptiest bucket carries the largest apparent edge.
        "hour": 21, "horizon": 12, "n": 171, "mean_bps": 22.39,
        "documented_bps": 22, "other_hours_n": 595,
    },
}


def main():
    os.makedirs(fixtures.FIXTURE_DIR, exist_ok=True)

    frame, source = backtest.load_bars(fixtures.SYMBOL, fixtures.TF)
    print(f"loaded {len(frame)} bars from {source}")
    last = pd.Timestamp(fixtures.RECORDED_WINDOW[1], tz="UTC") + pd.Timedelta(
        hours=23, minutes=59)
    pinned = frame[(frame.index >= pd.Timestamp(fixtures.RECORDED_WINDOW[0], tz="UTC"))
                   & (frame.index <= last)]
    print(f"pinned window: {len(pinned)} bars "
          f"{pinned.index[0]} -> {pinned.index[-1]}")

    out = pinned.copy()
    out["time"] = out.index.strftime("%Y-%m-%d %H:%M:%S+00:00")
    with gzip.open(fixtures.BARS_FILE, "wt", encoding="utf-8") as fh:
        out[["time", "Open", "High", "Low", "Close"]].to_csv(fh, index=False)
    size = os.path.getsize(fixtures.BARS_FILE)
    print(f"wrote {fixtures.BARS_FILE} ({size/1024:.0f} KiB)")

    trades = ledger.simulate(pinned, symbol=fixtures.SYMBOL, tf=fixtures.TF,
                             persist=False)
    pnls = ledger.counted_pnls(trades)
    lo, hi = ledger.expectancy_interval(pnls)
    print(f"counted trades: {len(pnls)} of {len(trades)}  "
          f"mean {sum(pnls)/len(pnls):.4f}  CI [{lo:.2f}, {hi:.2f}]")
    with open(fixtures.PNLS_FILE, "w", encoding="utf-8") as fh:
        json.dump({"pnls": pnls, "ordered_by": "exit_ts then id",
                   "source": "ledger.simulate over the pinned window"},
                  fh, indent=2)

    with open(fixtures.RECORD_FILE, "w", encoding="utf-8") as fh:
        json.dump(RECORD, fh, indent=2, sort_keys=True)
    print(f"wrote {fixtures.RECORD_FILE}")

    # Fail loudly if the freeze did not capture the record it claims to.
    assert len(pinned) == len(fixtures.recorded_window()), "fixture did not round-trip"
    assert len(pnls) == RECORD["ledger"]["n"], (
        f"counted trades {len(pnls)} != record {RECORD['ledger']['n']}")
    assert abs(lo - RECORD["ledger"]["ci_low"]) < RECORD["ledger"]["tol_ci"]
    assert abs(hi - RECORD["ledger"]["ci_high"]) < RECORD["ledger"]["tol_ci"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Generate the fixtures and run the test**

Run: `python tests/make_fixtures.py`
Expected: prints the pinned bar count (13,735), `counted trades: 602 of 3789`, `CI [-0.06, 2.11]`, three `wrote ...` lines, exit 0.

Run: `python tests/test_harness.py`
Expected: `5/5 passed`.

- [ ] **Step 6: Verify the fixtures are real data, not a re-derivation**

Create `logs/_s4probe.py` that reads `tests/fixtures/gc1h_recorded_window.csv.gz` with stdlib `gzip` and `csv` only (no pandas, no `harness` import), counts the data rows, and prints the first and last `time` fields. Run it, then confirm: the row count equals `len(fixtures.recorded_window())`, and both timestamps fall inside 2024-05-16 → 2026-10-08. If the raw count disagrees with the pandas loader, the fixture is wrong and Step 5's passes mean nothing. Delete `logs/_s4probe.py` before committing.

- [ ] **Step 7: Commit**

```bash
git add harness/__init__.py harness/fixtures.py tests/make_fixtures.py tests/fixtures tests/test_harness.py
git commit -m "test(harness): freeze the recorded sample the spine must reproduce"
```

---

## Task 2: `harness/splits.py` — purged walk-forward with embargo

**Files:**
- Create: `harness/splits.py`
- Test: `tests/test_harness.py` (append)

**Interfaces:**
- Consumes: nothing outside the stdlib and numpy.
- Produces: `walk_forward(n, *, folds=5, min_train=0, purge=0, embargo=0) -> list[dict]` with keys `fold, train, test, purge, embargo, gap`; `label_overlap(train, test, horizon) -> int`; `describe(fold) -> str`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_harness.py`)

```python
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


def test_zero_purge_leaks_the_label_window():
    folds = splits.walk_forward(1000, folds=4, min_train=200, purge=0)
    overlaps = [splits.label_overlap(f["train"], f["test"], 12) for f in folds]
    assert overlaps == [12, 12, 12, 12], overlaps


def test_purge_equal_to_the_horizon_removes_every_overlap():
    for horizon in (1, 4, 12, 24):
        folds = splits.walk_forward(2000, folds=5, min_train=400, purge=horizon)
        assert [splits.label_overlap(f["train"], f["test"], horizon)
                for f in folds] == [0] * 5, horizon


def test_embargo_widens_the_gap_without_touching_the_test_block():
    a = splits.walk_forward(1000, folds=3, min_train=200, purge=12)
    b = splits.walk_forward(1000, folds=3, min_train=200, purge=12, embargo=40)
    assert [f["test"][0] for f in a] == [f["test"][0] for f in b]
    assert [len(f["train"]) for f in b] == [len(f["train"]) - 40 for f in a]
    assert b[0]["gap"] == 52 and a[0]["gap"] == 12


def test_impossible_geometry_raises_naming_the_numbers():
    for kwargs in ({"n": 50, "folds": 5, "min_train": 200},
                   {"n": 300, "folds": 5, "min_train": 290},
                   {"n": 0, "folds": 2, "min_train": 1},
                   {"n": 500, "folds": 0, "min_train": 10}):
        try:
            splits.walk_forward(**kwargs)
        except ValueError as exc:
            assert str(kwargs["n"]) in str(exc) or "folds" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_describe_reports_the_gap_a_reader_could_audit():
    f = splits.walk_forward(900, folds=3, min_train=150, purge=12, embargo=6)[0]
    text = splits.describe(f)
    assert "train=" in text and "test=" in text and "gap=18" in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python tests/test_harness.py`
Expected: 5 passed, 7 failed with `ImportError: cannot import name 'splits'` — the appended checks must fail on the missing module, not silently.

- [ ] **Step 3: Write `harness/splits.py`**

```python
"""Purged walk-forward folds with an embargo gap (ARCHITECTURE.md §7).

A triple-barrier label on bar i is decided by bars i+1 .. i+horizon, so two
adjacent labels share almost all of their information. Walk-forward alone
does not fix that: putting the boundary at bar t still leaves the rows at
t-horizon .. t-1 answering with bars that live inside the test block. Purge
removes them.

Two gaps, both applied between train and test:

  purge    >= the label horizon. Kills label-window overlap outright.
  embargo  >= the longest feature lookback. Features are serially correlated
           on their own, and Stage 5 sets this number per feature module.

Random K-fold is deliberately absent. Training on rows that *follow* the
test block, with overlapping labels and autocorrelated returns, makes an
"out-of-sample" score an in-sample one; §3 measured how large that error is
(naive t=7.70 for a Tuesday effect whose honest t is ~2.2).
"""

import numpy as np


def walk_forward(n, *, folds=5, min_train=0, purge=0, embargo=0):
    """Expanding-window folds; the last fold's test block runs to `n - 1`.

    Returns one dict per fold: {"fold", "train", "test", "purge", "embargo",
    "gap"} where train/test are integer index arrays and gap = purge +
    embargo is the empty stretch between them.
    """
    if folds < 1:
        raise ValueError(f"folds must be >= 1, got {folds}")
    if purge < 0 or embargo < 0 or min_train < 0:
        raise ValueError(
            f"min_train/purge/embargo must be non-negative, got "
            f"{min_train}/{purge}/{embargo}")

    gap = purge + embargo
    first_test = min_train + gap
    if n <= first_test:
        raise ValueError(
            f"n={n} leaves no test block: min_train={min_train} + gap={gap} "
            f"already reaches {first_test}")

    room = n - first_test
    block = room // folds
    if block < 1:
        raise ValueError(
            f"n={n}: {room} bars cannot split into {folds} test blocks")

    out = []
    for k in range(folds):
        test_start = first_test + k * block
        test_end = test_start + block if k < folds - 1 else n
        train_end = test_start - gap
        out.append({
            "fold": k,
            "train": np.arange(0, max(0, train_end), dtype=int),
            "test": np.arange(test_start, test_end, dtype=int),
            "purge": purge,
            "embargo": embargo,
            "gap": gap,
        })
    return out


def label_overlap(train, test, horizon):
    """Count of training label windows that reach into the test block.

    Zero means the split is purged for that horizon. Positive means the
    model can see part of the answer, and the number says by how many rows.
    """
    if horizon <= 0 or len(train) == 0 or len(test) == 0:
        return 0
    return max(0, int(train[-1] + horizon - test[0]))


def describe(fold):
    """One audit line a reader can check against their own split."""
    return (f"fold {fold['fold']}: train={len(fold['train'])} "
            f"[{fold['train'][0]}..{fold['train'][-1]}] "
            f"test={len(fold['test'])} "
            f"[{fold['test'][0]}..{fold['test'][-1]}] "
            f"gap={fold['gap']} (purge={fold['purge']} "
            f"embargo={fold['embargo']})")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python tests/test_harness.py`
Expected: `12/12 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/splits.py tests/test_harness.py
git commit -m "feat(harness): purged walk-forward folds with embargo"
```

---

## Task 3: `harness/metrics.py` — statistics that survive overlapping windows

**Files:**
- Create: `harness/metrics.py`
- Create: `harness/grid.py`
- Test: `tests/test_harness.py` (append)

**Interfaces:**
- Consumes: `ledger.expectancy_interval` (the live bootstrap), `labels.triple_barrier.forward_returns`, `patterns.WARMUP`; the fixture frame from Task 1.
- Produces: `metrics.effective_n(n, overlap)`, `metrics.hit_rate(vals)`, `metrics.profit_factor(vals)`, `metrics.max_drawdown(vals)`, `metrics.newey_west_se(vals, lags) -> (se, lags_used)`, `metrics.block_mean_ci(vals, *, block, n_boot, seed) -> (lo, hi)`, `metrics.fast_stats(vals, *, horizon) -> dict`, `metrics.summary(vals, **kw) -> dict`; `grid.BUCKETS`, `grid.bucket_masks(index, warmup, n) -> list[(key, mask)]`, `grid.grid_stats(closes, index, horizon, *, alpha) -> list[dict]`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_harness.py`)

```python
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
    # Every 3 consecutive bars are the same shock, so a horizon-3 label
    # series carries ~3 copies of each value. iid resampling breaks that
    # apart and reports a tighter interval than the data supports.
    vals = np.repeat([1.0, -1.0, 2.0, -2.0, 3.0, -3.0], 3)
    lo_i, hi_i = metrics.iid_mean_ci(vals, n_boot=2000, seed=0)
    lo_b, hi_b = metrics.block_mean_ci(vals, block=3, n_boot=2000, seed=0)
    width_iid = hi_i - lo_i
    width_block = hi_b - lo_b
    assert width_block > 1.5 * width_iid, (width_iid, width_block)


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


def test_lags_default_to_one_less_than_the_horizon():
    vals = np.array([0.5, -0.2, 0.9, 0.1, -0.6, 0.3, 0.4, -0.1] * 4)
    s12 = metrics.fast_stats(vals, horizon=12)
    assert s12["lags"] == 11
    assert s12["eff_n"] == len(vals) // 12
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
    # The whole point of the module: the corrected t is far smaller.
    assert s["t_nw"] < rec["t_naive"] / 2, s["t_nw"]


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
    # Weekdays have ~5x the rows of one hour; if the tail were not trimmed
    # the two would be inconsistent with the record.
    assert abs(rows["weekday 1"]["n"] - 2813) < 20
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python tests/test_harness.py`
Expected: 12 passed, 10 failed (`ImportError: cannot import name 'grid'`).

- [ ] **Step 3: Write `harness/metrics.py`**

```python
"""Statistics that stay honest when the windows overlap (ARCHITECTURE.md §7).

§3's first trap: a 12-bar forward return on hourly bars shares 11 of its 12
bars with the row before it. n is then a fiction and every naive t-stat is
inflated by roughly sqrt(horizon). Two corrections are reported side by side
with the naive number, never instead of it:

  Newey-West   - Bartlett-kernel HAC standard error, lags = horizon - 1.
  block CI     - circular moving-block bootstrap, block length = horizon, so
                 each resample keeps the within-window dependence intact.

The iid interval is `ledger.expectancy_interval` itself, imported rather than
rewritten: Guard #3's live verdict and this research tool must not end up
with two bootstrap implementations that disagree by a seed.
"""

import math

import numpy as np
from scipy import stats as sps

from ledger import expectancy_interval as iid_mean_ci  # noqa: F401  (re-export on purpose)

Z_95 = 1.959964


def _clean(vals):
    a = np.asarray(vals, dtype=float).ravel()
    return a[~np.isnan(a)]


def effective_n(n, overlap):
    """Independent sample size once each observation shares `overlap` bars."""
    return max(1, int(n // max(1, overlap)))


def hit_rate(vals):
    """Share of strictly-positive outcomes. A zero is a miss."""
    a = _clean(vals)
    return float((a > 0).mean()) if a.size else 0.0


def profit_factor(vals):
    """Gross wins / gross losses, with the ledger's inf/0 conventions."""
    a = _clean(vals)
    win = float(a[a > 0].sum())
    loss = float(-a[a <= 0].sum())
    if loss > 0:
        return win / loss
    return float("inf") if win > 0 else 0.0


def max_drawdown(vals):
    """Peak-to-trough of the cumulative P&L walk, in the series' own units."""
    equity = peak = dd = 0.0
    for v in _clean(vals):
        equity += float(v)
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    return dd


def newey_west_se(vals, lags):
    """HAC standard error of the mean and the lag count actually used."""
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    x = a - a.mean()
    total = float((x * x).sum()) / n
    used = min(int(lags), n - 1)
    for k in range(1, used + 1):
        weight = 1.0 - k / (used + 1.0)
        total += 2.0 * weight * (float((x[k:] * x[:-k]).sum()) / n)
    return math.sqrt(max(total, 0.0) / n), used


def block_mean_ci(vals, *, block, n_boot=2000, seed=0):
    """Circular moving-block bootstrap CI for the mean.

    Blocks start at any index and wrap around, so every observation is
    resampled with equal probability and each block keeps `block` consecutive
    bars of dependence. Seeded, so a report's interval is reproducible.
    """
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    length = max(1, min(int(block), n))
    n_blocks = math.ceil(n / length)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks, 1))
    idx = (starts + np.arange(length)[None, None, :]) % n
    means = a[idx].reshape(n_boot, -1)[:, :n].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def fast_stats(vals, *, horizon=1, lags=None):
    """Location, spread and both t-statistics for one candidate population.

    No bootstrap here: this runs over the whole bucket grid, and 29
    bootstraps would cost seconds for numbers nobody reads in a table.
    """
    a = _clean(vals)
    n = a.size
    if n < 2:
        raise ValueError(f"need at least 2 outcomes, got {n}")
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    se_naive = sd / math.sqrt(n)
    t_naive = mean / se_naive if se_naive > 0 else 0.0
    used = (horizon - 1) if lags is None else int(lags)
    if used <= 0:
        # Zero lags means the Bartlett sum is just gamma_0, which is the
        # population variance where naive uses the sample one. Reporting two
        # numbers that differ by sqrt(n/(n-1)) would read like a correction,
        # so with no overlap the naive SE *is* the HAC SE. Say that exactly.
        se_nw, lags_used = se_naive, 0
    else:
        se_nw, lags_used = newey_west_se(a, used)
    t_nw = mean / se_nw if se_nw > 0 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se_naive": se_naive,
        "t_naive": float(t_naive),
        "p_naive": float(2 * sps.t.sf(abs(t_naive), n - 1)),
        "lags": lags_used,
        "se_nw": se_nw,
        "t_nw": float(t_nw),
        "p_nw": float(2 * sps.t.sf(abs(t_nw), n - 1)),
        "eff_n": effective_n(n, horizon),
        "hit_rate": hit_rate(a),
    }


def summary(vals, *, horizon=1, n_boot=2000, seed=0):
    """fast_stats plus both confidence intervals and the trade-curve shape."""
    a = _clean(vals)
    out = dict(fast_stats(a, horizon=horizon))
    out.update({
        "total": float(a.sum()),
        "profit_factor": profit_factor(a),
        "max_drawdown": max_drawdown(a),
        "ci_iid": iid_mean_ci(a.tolist(), n_boot=n_boot, seed=seed),
        "ci_block": block_mean_ci(a, block=max(1, horizon),
                                  n_boot=n_boot, seed=seed),
        "n_boot": n_boot,
        "seed": seed,
    })
    return out
```

- [ ] **Step 4: Write `harness/grid.py`**

```python
"""The bucket grid §3 measured: 24 open hours + 5 weekdays.

A bucket is a candidate population, nothing more. Which of them survive the
noise is `correction.py`'s question, not this module's.

Forward returns come from labels.forward_returns so there is exactly one
definition of the sign and one arithmetic (log of close-to-close), and the
warmup/tail masking matches backtest.base_rates: rows
[WARMUP, n - horizon) are the evaluable ones.
"""

import numpy as np

from labels import triple_barrier as tb
from patterns import WARMUP

HOURS = tuple(f"hour {h}" for h in range(24))
WEEKDAYS = tuple(f"weekday {d}" for d in range(5))
BUCKETS = HOURS + WEEKDAYS


def forward(closes, horizon):
    """log(c[i+horizon] / c[i]) aligned on bar i, NaN where unknowable."""
    return tb.forward_returns(np.asarray(closes, dtype=float),
                              horizons=(horizon,))[horizon]


def bucket_masks(index, *, warmup=WARMUP, n=None):
    """(key, boolean mask) per bucket, warmup rows already excluded."""
    n = len(index) if n is None else int(n)
    hours = np.array([t.hour for t in index], dtype=int)
    weekdays = np.array([t.weekday() for t in index], dtype=int)
    live = np.arange(n) >= int(warmup)
    out = []
    for h in range(24):
        out.append((f"hour {h}", live & (hours == h)))
    for d in range(5):
        out.append((f"weekday {d}", live & (weekdays == d)))
    return out


def grid_stats(closes, index, horizon, *, warmup=WARMUP):
    """One row per bucket with the naive and the overlap-corrected t-stat."""
    from harness import metrics

    closes = np.asarray(closes, dtype=float)
    fwd = forward(closes, horizon)
    rows = []
    for key, mask in bucket_masks(index, warmup=warmup, n=len(closes)):
        vals = fwd[mask]
        vals = vals[~np.isnan(vals)]
        if vals.size < 2:
            rows.append({"key": key, "n": int(vals.size), "mean": float("nan"),
                         "mean_bps": float("nan"), "t_naive": float("nan"),
                         "p_naive": float("nan"), "t_nw": float("nan"),
                         "p_nw": float("nan"), "eff_n": int(vals.size)})
            continue
        s = metrics.fast_stats(vals, horizon=horizon)
        rows.append({"key": key, "n": s["n"], "mean": s["mean"],
                     "mean_bps": s["mean"] * 1e4, "t_naive": s["t_naive"],
                     "p_naive": s["p_naive"], "t_nw": s["t_nw"],
                     "p_nw": s["p_nw"], "eff_n": s["eff_n"],
                     "hit_rate": s["hit_rate"]})
    return rows
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python tests/test_harness.py`
Expected: `22/22 passed`. If `test_block_bootstrap_widens_when_the_overlap_is_real` fails on the width ratio, print both widths and re-check the fixture series construction before touching `block_mean_ci`.

- [ ] **Step 6: Measure the new numbers the record does not hold**

Run: `python - <<'PY'` is unreliable here; use a scratch probe `logs/_s4probe.py`:

```python
import os, sys
sys.path.insert(0, os.getcwd())
from harness import fixtures, grid, metrics

frame = fixtures.recorded_window()
rows = grid.grid_stats(frame["Close"].to_numpy(), frame.index, 12)
t = {r["key"]: r for r in rows}["weekday 1"]
print("Tuesday naive t %.2f -> NW t %.2f (lags 11, eff_n %d)"
      % (t["t_naive"], t["t_nw"], t["eff_n"]))
print("naive p<.05 buckets:", sum(1 for r in rows if r["p_naive"] < .05),
      " NW p<.05 buckets:", sum(1 for r in rows if r["p_nw"] < .05))
```

Record both figures: they go into the commit message and the Stage 6 report is the first place they become a claim. Delete the probe.

- [ ] **Step 7: Commit**

```bash
git add harness/metrics.py harness/grid.py tests/test_harness.py
git commit -m "feat(harness): overlap-aware metrics and the §3 bucket grid"
```

---

## Task 4: `harness/correction.py` — the grid cannot be believed uncorrected

**Files:**
- Create: `harness/correction.py`
- Test: `tests/test_harness.py` (append)

**Interfaces:**
- Consumes: nothing outside stdlib/numpy/scipy.
- Produces: `benjamini_hochberg(pvals, alpha=0.05) -> dict{m, alpha, qvalues, rejected, n_rejected, max_rank}`; `bonferroni_t_floor(m, df, alpha=0.05) -> float`; `expected_false_positives(m, alpha=0.05) -> float`; `correct_grid(rows, p_key="p_naive", alpha=0.05, min_n=200) -> dict{m, alpha, p_key, t_key, naive_clear, bh_clear, floor_clear, expected_false_positives, survivors, thin_survivors, rows}` where `rows` are `grid.grid_stats` dicts and each returned row gains `qvalue, t_floor, clears_bh, clears_floor`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_harness.py`)

```python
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


def test_bonferroni_floor_rises_with_the_number_of_trials():
    t29 = correction.bonferroni_t_floor(29, 2800)
    t1 = correction.bonferroni_t_floor(1, 2800)
    assert t29 > t1 > 1.95
    assert 3.2 < t29 < 3.5, t29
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


def test_correct_grid_on_the_recorded_h12_population():
    rec = fixtures.record()["buckets"]
    frame = fixtures.recorded_window()
    rows = grid.grid_stats(frame["Close"].to_numpy(), frame.index, 12)
    out = correction.correct_grid(rows)
    assert out["m"] == rec["m"]
    assert out["naive_clear"] == rec["naive_clear"]["12"]
    # Hand-derived from §3's six p-values: only the weakest (21:00 vs 18:00,
    # p=0.0129) fails its q<=0.05 test, so five survive BH, not six.
    assert out["bh_clear"] == 5, out["bh_clear"]
    assert out["bh_clear"] < out["naive_clear"]
    keys = [r["key"] for r in out["survivors"]]
    assert "weekday 1" in keys and "hour 21" in keys, keys
    assert "hour 18" not in keys, keys
    # §3 trap 2, stated in code: the thin bucket is named, not averaged away.
    assert out["thin_survivors"] == ["hour 21"], out["thin_survivors"]
    assert math.isclose(out["expected_false_positives"], 1.45, abs_tol=1e-9)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python tests/test_harness.py`
Expected: 22 passed, 8 failed (`ImportError: cannot import name 'correction'`).

- [ ] **Step 3: Write `harness/correction.py`**

```python
"""Multiple-comparison correction (ARCHITECTURE.md §7, §3 trap 3).

§3 measured 29 buckets and found 3 / 6 /6 clearing p<0.05 at horizons 1 / 4
/ 12 against ~1.5 expected by chance alone. Selecting those winners and
banking them is how a grid search manufactures a false discovery: with 29
independent tests at 5% you expect 1.45 of them to pass while the model has
no edge at all.

Two floors are reported for every grid:
  benjamini_hochberg  - FDR across the whole grid; the primary correction.
  bonferroni_t_floor  - the |t| a bucket must clear to survive a family-wise
                        correction. Sharper than BH for a single candidate,
                        and it is what a report reads out loud.
"""

import numpy as np
from scipy import stats as sps


def expected_false_positives(m, alpha=0.05):
    """How many buckets pass by chance when nothing has an edge."""
    if m < 0:
        raise ValueError(f"m must be >= 0, got {m}")
    return m * alpha


def benjamini_hochberg(pvals, alpha=0.05):
    """Step-up FDR control. Returns adjusted q-values and the decision set.

    q-values are forced monotone in p by scanning from the largest p
    downwards, which is what makes "q <= alpha" equal to the step-up rule
    rather than a per-row comparison.
    """
    p = np.asarray(pvals, dtype=float)
    m = p.size
    if m == 0:
        return {"m": 0, "alpha": alpha, "qvalues": [], "rejected": [],
                "n_rejected": 0, "max_rank": 0}
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(f"p-values must be in 0..1, got {p.min()}..{p.max()}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in 0..1, got {alpha}")

    order = np.argsort(p, kind="stable")
    rank_of = np.empty(m, dtype=int)
    rank_of[order] = np.arange(1, m + 1)
    q = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m, 0, -1):
        i = int(order[rank - 1])
        running = min(running, float(p[i]) * m / rank)
        q[i] = running

    rejected = q <= alpha
    passed = [int(rank_of[i]) for i in range(m) if rejected[i]]
    return {
        "m": m,
        "alpha": alpha,
        "qvalues": [float(x) for x in q],
        "rejected": [bool(x) for x in rejected],
        "n_rejected": int(rejected.sum()),
        "max_rank": max(passed) if passed else 0,
    }


def bonferroni_t_floor(m, df, alpha=0.05):
    """Two-sided |t| a single bucket must clear to survive m tests."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    return float(sps.t.ppf(1.0 - alpha / (2.0 * m), df))


def correct_grid(rows, p_key="p_naive", alpha=0.05, min_n=200):
    """Judge a grid.grid_stats table as a family, not as 29 separate stories.

    Each row carries its own Bonferroni |t| floor, because the degrees of
    freedom differ by bucket: the 21:00 rollover bar needs a far larger
    statistic than a 2,813-row weekday bucket to claim the same thing. A
    single grid-wide floor would quietly forgive the thin buckets, which is
    exactly how §3 trap 2 survived.

    Thin buckets are named, never averaged away: `thin_survivors` lists the
    rows that clear BH while sitting under `min_n` observations.
    """
    usable = [r for r in rows if not np.isnan(r.get(p_key, float("nan")))]
    m = len(usable)
    out = benjamini_hochberg([r[p_key] for r in usable], alpha=alpha)
    t_key = "t_naive" if p_key == "p_naive" else "t_nw"
    scored = []
    for i, row in enumerate(usable):
        floor = bonferroni_t_floor(m, max(1, row["n"] - 1), alpha) if m else float("nan")
        scored.append({**row, "qvalue": out["qvalues"][i], "t_floor": floor,
                       "clears_bh": bool(out["rejected"][i]),
                       "clears_floor": bool(abs(row[t_key]) > floor)})
    survivors = [r for r in scored if r["clears_bh"]]
    return {
        "m": m,
        "alpha": alpha,
        "p_key": p_key,
        "t_key": t_key,
        "naive_clear": sum(1 for r in usable if r[p_key] < alpha),
        "bh_clear": len(survivors),
        "floor_clear": sum(1 for r in scored if r["clears_floor"]),
        "expected_false_positives": expected_false_positives(m, alpha),
        "survivors": survivors,
        "thin_survivors": [r["key"] for r in survivors if r["n"] < min_n],
        "rows": scored,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python tests/test_harness.py`
Expected: `30/30 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/correction.py tests/test_harness.py
git commit -m "feat(harness): BH FDR and a Bonferroni t-floor for the candidate grid"
```

---

## Task 5: `harness/placebo.py` + `harness/repro.py` — leak detector and the §13 gate

**Files:**
- Create: `harness/placebo.py`
- Create: `harness/repro.py`
- Test: `tests/test_harness.py` (append)
- Modify: `tests/README.md`

**Interfaces:**
- Consumes: `harness.grid.grid_stats`, `harness.correction.correct_grid`, `harness.metrics.fast_stats`, `harness.metrics.iid_mean_ci`, `harness.fixtures`, `backtest.run`, `backtest.base_rates`.
- Produces: `placebo.permute_groups(group_ids, *, seed=0) -> np.ndarray`, `placebo.survivor_counts(values, group_ids, *, horizon, alpha, n_perm, seed) -> list[int]`, `placebo.max_abs_t(values, group_ids, *, horizon, n_perm, seed) -> list[float]`, `placebo.verdict(real_survivors, counts, *, m_buckets, alpha=0.05) -> (label, detail)`; `repro.main(argv=None) -> int`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_harness.py`)

```python
from harness import placebo, repro  # noqa: E402


def test_permutation_preserves_bucket_sizes_exactly():
    ids = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3] * 7)
    perm = placebo.permute_groups(ids, seed=11)
    assert sorted(perm.tolist()) == sorted(ids.tolist())
    assert np.bincount(perm) == np.bincount(ids)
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
    # Shuffling destroys the bucket's identity, so no permuted grid may come
    # near it. This is the assertion that would fail on a leaking pipeline.
    assert max(perm_t) < 4.0, max(perm_t)
    assert len(perm_t) == 25
    assert placebo.max_abs_t(vals, ids, n_perm=5, seed=5) == perm_t[:5]


def test_pure_noise_sits_at_the_chance_floor():
    rng = np.random.default_rng(9)
    n, k = 1500, 29
    ids = rng.integers(0, k, size=n)
    vals = rng.normal(0.0, 1.0, size=n)
    counts = placebo.survivor_counts(vals, ids, horizon=1, n_perm=40, seed=3)
    assert len(counts) == 40
    assert max(counts) <= k
    assert np.mean(counts) <= correction.expected_false_positives(k) + 1.5, counts


def test_verdict_names_a_grid_that_cannot_distinguish_signal_from_shuffle():
    label, detail = placebo.verdict(2, [2, 3, 1, 2], m_buckets=29)
    assert label == "noise" and "vs 2 real" in detail
    label, detail = placebo.verdict(9, [1, 1, 1, 1], m_buckets=29)
    assert label == "clean", detail
    label, detail = placebo.verdict(9, [8, 8, 8, 8], m_buckets=29)
    assert label == "inflated", detail


def test_repro_reports_every_recorded_anchor():
    lines = repro.anchors()
    assert [ln["key"] for ln in lines][:16] == repro.KEYS
    assert len(lines) == 19, "16 record anchors plus 3 new, labelled claims"
    assert all(ln["ok"] for ln in lines), [ln for ln in lines if not ln["ok"]]
    assert all(ln["extra"] == "new" for ln in lines[16:])


def test_repro_exits_zero_when_the_record_holds():
    assert repro.main([]) == 0
```

(`metrics` and `correction` are already imported by Task 3/Task 4's blocks; the placebo tests reuse them rather than re-importing.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `python tests/test_harness.py`
Expected: 30 passed, 6 failed (`ImportError: cannot import name 'placebo'`).

- [ ] **Step 3: Write `harness/placebo.py`**

```python
"""Random-label placebo test (ARCHITECTURE.md §7, §13).

Re-run the identical grid on bucket memberships shuffled between bars, so
the buckets keep their sizes but any real time-of-day structure is destroyed.
If the permuted grid still produces survivors at the rate the real one does,
the survivors come from the pipeline, not from the market: the cheapest leak
detector available, and the one that cannot be argued with.
"""

import numpy as np

from harness import correction, metrics


def permute_groups(group_ids, *, seed=0):
    """Shuffle which bucket each row belongs to, preserving bucket sizes."""
    ids = np.asarray(group_ids)
    return np.random.default_rng(seed).permutation(ids)


def _permuted_rows(values, group_ids, seed, horizon):
    """One permuted grid, in the shape `correct_grid` consumes."""
    perm = permute_groups(group_ids, seed=seed)
    rows = []
    for b in np.unique(perm):
        vals_b = values[perm == b]
        if vals_b.size < 2:
            continue
        s = metrics.fast_stats(vals_b, horizon=horizon)
        rows.append({"key": f"bucket {b}", "n": s["n"], "mean": s["mean"],
                     "mean_bps": s["mean"] * 1e4, "t_naive": s["t_naive"],
                     "p_naive": s["p_naive"], "t_nw": s["t_nw"],
                     "p_nw": s["p_nw"], "eff_n": s["eff_n"]})
    return rows


def _prepared(values, group_ids):
    values = np.asarray(values, dtype=float)
    ids = np.asarray(group_ids)
    keep = (ids >= 0) & ~np.isnan(values)
    vals, base_ids = values[keep], ids[keep]
    if int(base_ids.max()) + 1 < 2:
        raise ValueError(
            f"need >= 2 buckets, got {int(base_ids.max()) + 1 if base_ids.size else 0}")
    return vals, base_ids


def survivor_counts(values, group_ids, *, horizon=1, alpha=0.05,
                    n_perm=200, seed=0):
    """BH survivor count for `n_perm` permuted assignments.

    Deterministic for a given seed: a report that says "the placebo was clean"
    has to be re-runnable, or the claim is a vibe.
    """
    vals, base_ids = _prepared(values, group_ids)
    return [correction.correct_grid(_permuted_rows(vals, base_ids, seed + i,
                                                   horizon), alpha=alpha)["bh_clear"]
            for i in range(int(n_perm))]


def max_abs_t(values, group_ids, *, horizon=1, n_perm=200, seed=0):
    """Largest |t| anywhere in each permuted grid.

    The blunt half of the placebo: survivor counts depend on how many buckets
    happen to pass BH, whereas this asks whether permutation can reproduce the
    strongest statistic the real grid produced. A pipeline that leaks cannot
    answer no.
    """
    vals, base_ids = _prepared(values, group_ids)
    out = []
    for i in range(int(n_perm)):
        rows = _permuted_rows(vals, base_ids, seed + i, horizon)
        out.append(max(abs(r["t_naive"]) for r in rows))
    return out


def verdict(real_survivors, counts, *, m_buckets, alpha=0.05):
    """Is the pipeline able to tell a real grid from a shuffled one?"""
    if not len(counts):
        return "insufficient", "no permutations were run"
    top = int(max(counts))
    mean = float(np.mean(counts))
    floor = correction.expected_false_positives(m_buckets, alpha)
    if top >= real_survivors:
        return "noise", (f"permuted grid reached {top} survivors vs "
                         f"{real_survivors} real (chance floor {floor:.1f})")
    if mean > floor + 1.5:
        return "inflated", (f"permuted grid averages {mean:.2f} survivors, "
                            f"chance floor is {floor:.1f} - the pipeline "
                            f"over-rejects")
    return "clean", (f"permuted grid max {top} < {real_survivors} real; "
                     f"mean {mean:.2f} vs floor {floor:.1f}")
```

- [ ] **Step 4: Write `harness/repro.py`**

```python
"""Does the spine agree with the record? (ARCHITECTURE.md §13)

    python -m harness.repro
    python -m harness.repro --json logs/repro.json

Re-derives every number §2/§3 states, from the pinned fixtures, and prints
RECORD / DERIVED / DELTA per line. Nothing here is a new claim: it is the
gate that says whether the machinery that produces the next claim can be
trusted with it. Exits 1 on any miss.
"""

import argparse
import json
import os
import sys

import numpy as np

from harness import correction, fixtures, grid, metrics
import backtest

# The order the table prints in, and the order the test asserts.
KEYS = ["window.bars", "engulf.n", "engulf.rate", "engulf.base",
        "ledger.n", "ledger.mean", "ledger.ci_low", "ledger.ci_high",
        "tuesday.n", "tuesday.win_rate", "tuesday.mean_bps",
        "tuesday.t_naive", "tuesday.eff_n",
        "buckets.clear", "rollover.n", "rollover.mean_bps"]


def _line(key, record, derived, tol):
    ok = abs(float(derived) - float(record)) <= tol
    return {"key": key, "record": record, "derived": derived,
            "delta": float(derived) - float(record), "ok": bool(ok),
            "extra": None}


def anchors():
    window = fixtures.recorded_window()
    rec = fixtures.record()
    closes = window["Close"].to_numpy()
    n_bars = len(window)

    base = backtest.base_rates(window, (rec["engulf"]["horizon"],))
    res = backtest.run(window, (rec["engulf"]["horizon"],))
    cell = res["per_pattern"][rec["engulf"]["pattern"]][rec["engulf"]["horizon"]]

    e = rec["engulf"]
    lg = rec["ledger"]
    tu = rec["tuesday"]
    pnls = fixtures.recorded_pnls()
    lo_ci, hi_ci = metrics.iid_mean_ci(pnls)

    corrected = correction.correct_grid(grid.grid_stats(closes, window.index,
                                                        tu["horizon"]))
    rows = {r["key"]: r for r in corrected["rows"]}
    tuesday = rows["weekday 1"]

    lines = [
        # The document counted 13,721 rows; the frozen slice holds a few more
        # from the same days. The tolerance is the disclosed band, so the
        # delta prints as a delta instead of being tuned away.
        _line("window.bars", rec["window"]["bars_documented"], n_bars,
              rec["window"]["bars_max"] - rec["window"]["bars_documented"]),
        _line("engulf.n", e["n"], cell["n"], 0),
        _line("engulf.rate", e["rate"], cell["wins"] / cell["n"], e["tol_rate"]),
        _line("engulf.base", e["base_p_up"], base[e["horizon"]]["p_up"], e["tol_base"]),
        _line("ledger.n", lg["n"], len(pnls), 0),
        _line("ledger.mean", lg["mean"], float(np.mean(pnls)), lg["tol_mean"]),
        _line("ledger.ci_low", lg["ci_low"], lo_ci, lg["tol_ci"]),
        _line("ledger.ci_high", lg["ci_high"], hi_ci, lg["tol_ci"]),
        _line("tuesday.n", tu["n"], tuesday["n"], 0),
        _line("tuesday.win_rate", tu["win_rate"], tuesday["hit_rate"], 0.001),
        _line("tuesday.mean_bps", tu["mean_bps"], tuesday["mean_bps"], 0.05),
        _line("tuesday.t_naive", tu["t_naive"], tuesday["t_naive"], tu["tol_t"]),
        _line("tuesday.eff_n", tu["eff_n"], tuesday["eff_n"], 0),
        _line("buckets.clear", rec["buckets"]["naive_clear"][str(tu["horizon"])],
              corrected["naive_clear"], 0),
        _line("rollover.n", rec["rollover"]["n"], rows["hour 21"]["n"], 0),
        _line("rollover.mean_bps", rec["rollover"]["mean_bps"],
              rows["hour 21"]["mean_bps"], 0.05),
    ]
    assert [ln["key"] for ln in lines] == KEYS, [ln["key"] for ln in lines]

    # New, unpinned claims: printed as context, never asserted as record. A
    # Stage 6 report may promote them once they have been read, not before.
    for key, value in (("tuesday.t_nw", tuesday["t_nw"]),
                       ("tuesday.t_floor", tuesday["t_floor"]),
                       ("buckets.bh_clear", corrected["bh_clear"])):
        lines.append({"key": key, "record": "not in the record",
                      "derived": value, "delta": None, "ok": True,
                      "extra": "new"})
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Re-derive ARCHITECTURE.md section 2/3 anchors and diff "
                    "them against the record.")
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args(argv)

    try:
        lines = anchors()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    rec = fixtures.record()
    print("\nHarness reproduction check - ARCHITECTURE.md section 3 record")
    print(f"  sample : {rec['window']['first']} -> {rec['window']['last']}, "
          f"{rec['source']}")
    print(f"\n    {'anchor':<22} {'record':>12} {'derived':>12} {'delta':>10}")
    failed = 0
    for ln in lines:
        mark = "" if ln["ok"] else "  <-- MISS"
        record = ln["record"]
        record = f"{record:.4f}" if isinstance(record, float) else f"{record}"
        print(f"    {ln['key']:<22} {record:>12} {ln['derived']:>12.4f} "
              f"{(ln['delta'] if ln['delta'] is not None else 0):>10.4f}{mark}"
              + ("   [new]" if ln.get("extra") else ""))
        failed += 0 if ln["ok"] else 1

    print(f"\n  {len(lines) - failed}/{len(lines)} anchors agree with the "
          f"record.")
    print("  Bars: the documented 13,721 rows vs the pinned slice differ by "
          f"{len(fixtures.recorded_window()) - rec['window']['bars_documented']}; "
          "every other number above is exact.")

    if args.json:
        path = os.path.dirname(args.json)
        if path:
            os.makedirs(path, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(lines, fh, indent=2, sort_keys=True)
        print(f"  wrote {args.json}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run the CLI and the suite**

Run: `python -m harness.repro`
Expected: all 16 record anchors agree (0 misses), followed by the three `[new]` rows: Tuesday's Newey-West t, the BH survivor count, the Bonferroni floor. Exit 0.

Run: `python tests/test_harness.py`
Expected: `36/36 passed`.

- [ ] **Step 6: Run every other suite unchanged**

Run each in order: `python tests/test_labels.py`, `python tests/test_archive.py`, `python tests/test_backtest.py` if present, `python tests/test_rag.py`, and `python backtest.py --tf 1h` to confirm the pattern engine's own numbers still print.
Expected: every suite reports full passes, and `backtest.py` still reproduces 353/643 at +12.

- [ ] **Step 7: Repair the stale README promise**

`tests/README.md` currently defers RAG fixture hermeticity to "Stage 4 — the same task as pinning fixtures for the scoring harness". Pinning fixtures for a suite that §12 item 9 deletes is wasted work; replace that sentence with the honest one: the harness fixtures are pinned for the harness, and `test_rag.py` keeps reading the live DB until the RAG path is retired. Add a `## test_harness.py — the Stage 4 gate` section naming the fixture files, what each is for, and the one-line rebuild command.

- [ ] **Step 8: Commit**

```bash
git add harness/placebo.py harness/repro.py tests/test_harness.py tests/README.md
git commit -m "feat(harness): placebo test and the section 13 reproduction gate"
```

---

## Verification Summary

| Task | Deliverable | Checks | Cumulative |
|---|---|---|---|
| 1 | fixtures + loader | 5 | 5 |
| 2 | splits | 7 | 12 |
| 3 | metrics + grid | 10 | 22 |
| 4 | correction | 8 | 30 |
| 5 | placebo + repro CLI | 6 | 36 |

Full-suite state after Stage 4: `test_harness.py 36/36`, `test_labels.py 29/29`, plus the pre-existing suites unchanged.

## Deliberately not in this plan

- **`report.py`** — §12 item 6, Stage 6, and it is gated on this stage passing. The golden-report fixture (§13) belongs there.
- **`features/`** — §12 item 5, Stage 5. The harness is validated here against the *record*, which needs no features; adding them now would make the reproduction gate test the features as well as the spine.
- **Model fitting, calibration, the baseline ladder** — Stage 7 (§9). The isotonic/Platt reliability check in §13 cannot exist before there is a probability to calibrate; the harness's placebo and purge rows can, and they are here.
- **Deflated Sharpe Ratio** — §7 offers it as an alternative to the reality-check floor; `bonferroni_t_floor` is the simpler one and is enough to reject §3's Tuesday. Revisit only if Stage 6's grid needs the stronger correction.
- **Persisting harness output** — `eval_results` comes with `report.py` so one schema covers the whole record, including `model_id` and `cost_version` (Stage 7's write).
- **Fixing `ledger.load_bars` duplicating `backtest.load_bars`** — real duplication, found while measuring; out of scope, noted for Stage 5 where both are consumed.
