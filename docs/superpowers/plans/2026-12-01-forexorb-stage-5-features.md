# ForexOrb Stage 5 — `features/` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Deviation from the usual plan shape, declared up front:** this plan is executed
> inline in the session that wrote it (credit economy, agreed 2026-12-01), so the
> steps name the *interface and the assertion* rather than pasting a full
> implementation body. A fresh subagent would need more; a reader who is also the
> implementer needs exactly this. Every test assertion is still concrete.

**Goal:** build the point-in-time feature matrix (`timing`, `volatility`,
`momentum`, `cross_asset`) that the harness can score, and prove with the §13
lookahead gate that no feature in it can see the future.

**Architecture:** `features/base.py` defines one contract — a named feature
carrying its own `lookback`, computed from the frame prefix only — and one
registry. Each family module registers functions against that contract;
`features.build(frame)` returns one tidy DataFrame on the frame's own index.
The longest registered lookback is exported so `harness.splits.walk_forward`
can buy its embargo from the feature set instead of a guessed number
(ARCHITECTURE.md §7: "embargo extends it by the longest feature lookback").
Nothing here decides whether an edge is real — that is the spine's job, and
Stage 5's last task hands its candidates to it.

**Tech Stack:** Python 3.11.9, numpy, pandas. No new dependencies (§13: scipy
1.17.1 and scikit-learn 1.9.1 already installed; neither is needed until
Stage 7). Standalone `[PASS]/[FAIL]` runners — pytest is not installed.

**Spec:** [ARCHITECTURE.md](../../../ARCHITECTURE.md) §5 (layering), §6 (gap
policy), §7 (harness), §12 item 5, §13 (the two tests this stage exists to
satisfy). Prior stages: [stage-4 plan](2026-12-01-forexorb-stage-4-harness.md).

## Global Constraints

- **Never read or print `.env` values.** Scratch probes go in gitignored
  `logs/_*.py` and are deleted before the task's commit.
- Multi-line `python -c` breaks under pyenv-win on Git Bash. Use a probe file.
- Commit per task. Push only when asked.
- **One fill/ATR model.** `ledger.atr` is the definition of ATR; `features`
  calls it per bar and never re-implements it, so `cost_model_version()` stays
  the only cost stamp and the single-source rule from Stage 4 survives.
- **One "went up" definition.** Strictly positive; zeros are misses
  (`harness.metrics.hit_rate`).
- Frame contract is inherited verbatim from `bars.py`/`backtest.load_bars`:
  tz-aware UTC `DatetimeIndex`, `Open/High/Low/Close`, NaN closes dropped,
  ascending.
- `features/__init__.py` imports nothing at module scope (same rule as
  `harness/__init__.py:1` — the GUI must not pay for a research stack).
- Every randomised routine takes an explicit `seed` and builds its own RNG.
- **A gap is never interpolated across silently** (§6). A feature that needs a
  bar which is absent is NaN, and the row carries its own staleness column.
- `harness.grid` is left exactly as it is even though it duplicates timing
  buckets: its numbers are pinned by `harness.repro`, and deduplicating it now
  would move a §3 anchor for a cosmetic win.

## Measured ground truth

Everything below was read off the machine on 2026-12-01, not assumed.

| Fact | Value | Consequence for this plan |
|---|---|---|
| Gold 1h bars in `logs/forex.db` | 14,556, `2024-05-16` → `2026-12-01 03:00` | The live slice; not reproducible, so results are reported on the pinned slice |
| Pinned evaluation slice | 13,735 bars, `2024-05-16` → `2026-10-08` | `harness.fixtures.recorded_window()` is the only bar source Stage 5 measures on |
| `ledger.atr(h, l, c, i, period=14)` | simple mean of true range over 14 bars ending at `i`; `None` while `i < period`; reads only bars ≤ `i` | causal by construction; the leading 14 bars have no ATR |
| `ATR_PERIOD` / `patterns.WARMUP` / `TREND_LOOKBACK` | 14 / 12 / 10 | existing lookbacks the registry must report, not reinvent |
| Session config | `ASIAN_START_HOUR=0`, `ASIAN_END_HOUR=5`, `LONDON_OPEN_HOUR=5`, `SESSION_END_HOUR=21`, `ROLLOVER_START_HOUR=21` | timing features read these, never a literal |
| DXY 1h coverage | 14,337 rows, from `2024-07-10`; **13,734 of 14,556** gold timestamps (94.4%) | cross-asset features exist only from 2024-07-10; before that, NaN |
| VIX 1h coverage | 9,984 rows; **8,829 of 14,556** (60.7%) | sparse peers must report their own staleness |
| `^TNX` 1h coverage | 4,187 rows, last bar 7.5 h behind gold | alignment age is a feature, not a detail |
| `news` table | 43 rows, cols `ts, event, importance, actual, forecast, source_url` | event features are **out of scope** — see "deliberately not in this plan" |
| `harness.splits.walk_forward` | `embargo` is a caller argument; `label_overlap` reports the leak | Task 6 wires `max_lookback()` into it |

## File Structure

| File | Responsibility |
|---|---|
| `features/__init__.py` | docstring only, zero imports (GUI-cheapness rule). |
| `features/base.py` | the `Feature` contract (name, family, lookback, fn), the registry, `build()`, `max_lookback()`, `families()`. |
| `features/timing.py` | calendar/session shape: hour, weekday, session membership, minutes into session, rollover flag. Stateless — index-only. |
| `features/volatility.py` | ATR(14) through `ledger.atr`, realised vol, Asian range width and close position inside it, bar range, gap distance. |
| `features/momentum.py` | backward N-bar returns, N-bar high/low distance, trend slope over `TREND_LOOKBACK`. |
| `features/cross_asset.py` | peer log-returns as-of each gold bar with an explicit alignment age, and gold-vs-peer relative strength. |
| `tests/test_features.py` | the §13 lookahead gate for every registered feature, the point-in-time peer test, the no-silent-interpolation test, and the splits embargo wiring. |

No file here computes a p-value. Stage 5 hands numbers to `harness/`; it does
not judge them.

---

## Task 1: the feature contract and registry

**Files:**
- Create: `features/__init__.py`
- Create: `features/base.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: nothing (this task defines what the others implement).
- Produces:
  - `Feature(name, family, lookback, fn, unit=None)` — `fn(frame) -> pd.Series`
    aligned to `frame.index`; `lookback` is in bars, and is the *minimum* number
    of prefix bars the feature needs to be correct at row `i`.
  - `register(fn=None, *, name, family, lookback, unit=None)` — decorator, also
    callable directly.
  - `REGISTRY: dict[str, Feature]`, `names(family=None)`, `families()`.
  - `build(frame, *, only=None) -> pd.DataFrame` — one column per feature,
    `df.index` is `frame.index`, columns sorted by `(family, name)`.
  - `max_lookback(features=None) -> int`.
  - `FrameError` raised when the frame breaks the contract.

- [ ] **Step 1: write the failing tests.** Five checks:
  1. `register` twice with the same name raises, and the message names the
     duplicate.
  2. `build` returns a column per registered name, sorted, on the input index.
  3. A frame with a naive (tz-unaware) index raises `FrameError` naming
     `tz`. A frame missing `Close` raises naming the column.
  4. `max_lookback` equals the largest registered `lookback`, and `0` for an
     empty selection — proven with a hand-built list, not with the live registry.
  5. `build(frame, only=["hour"])` computes exactly one feature: assert by
     passing a registry entry whose `fn` increments a counter.

- [ ] **Step 2: run it, watch it fail** (`python tests/test_features.py`) —
  `ModuleNotFoundError: No module named 'features'`.
- [ ] **Step 3: implement `base.py`.** Validation is a boundary check, not
  ceremony: tz-aware, ascending, `Close` present, `Open/High/Low` present when a
  requested feature declares it needs them. `build` calls each `fn` with the
  whole frame once — prefix slicing is the *test's* job, so the production path
  stays O(n) and the gate stays honest.
- [ ] **Step 4: run the tests to green.** Then add `features/__init__.py`
  (docstring only) and confirm `python -c "import features"` does not import
  pandas through this package.
- [ ] **Step 5: delete the probe file, commit** `features/ tests/test_features.py`.

---

## Task 2: `features/timing.py`

**Files:** Create `features/timing.py`; extend `tests/test_features.py`.

**Interfaces:**
- Consumes: `config.ASIAN_START_HOUR/ASIAN_END_HOUR/LONDON_OPEN_HOUR/SESSION_END_HOUR`,
  `marketdata.schedule.ROLLOVER_START_HOUR/ROLLOVER_END_HOUR`, `base.register`.
- Produces features: `hour`, `weekday`, `is_asian_window`, `is_london_window`,
  `hours_into_london`, `is_rollover`. `lookback=0` for every one of them — they
  read the timestamp, not the prices. That zero is the point: the embargo must
  not be inflated by features that cannot leak.

- [ ] **Step 1: tests.** Assert `is_asian_window` is true at 00:00–04:00 and
  false at 05:00 (the boundary the comment in `config.py:209` calls out), that
  `is_rollover` covers 21:00 only, and that `hours_into_london` is negative
  before the open rather than wrapping. No feature here may touch
  `frame["Close"]` — assert it by building a frame with `Close` set to NaN
  everywhere except the index and requiring identical output.
- [ ] **Step 2: implement.** Window membership uses half-open
  `[start, end)`; reuse the constants, add no literals.
- [ ] **Step 3: run green, commit.**

---

## Task 3: `features/volatility.py`

**Files:** Create `features/volatility.py`; extend `tests/test_features.py`.

**Interfaces:**
- Consumes: `ledger.atr`, `ledger.ATR_PERIOD`, `patterns.WARMUP`, `config`
  session hours, `base.register`.
- Produces features:
  - `atr14` — `ledger.atr` called per bar; `lookback = ATR_PERIOD`.
  - `bar_range` — `high - low`, `lookback = 0`.
  - `realised_vol12` — std of 1-bar returns over 12 bars ending at `i`,
    `lookback = 13`.
  - `asian_width` — Asian-session high−low **in points** (price units, not
    pips: §2's unit contradiction), `lookback = ASIAN_END_HOUR - ASIAN_START_HOUR`.
  - `asian_position` — where `close` sits in that range, 0..1, NaN when the
    range is 0 rather than a division by zero.
  - `gap_bars` — hours since the previous actual bar minus the expected 1, so a
    weekend reads 55 and a normal bar reads 0. `lookback = 1`.
- `atr14` must be validated against the reference loop rather than trusted:
  a test recomputes it inline from `ledger.atr` and requires exact equality.

- [ ] **Step 1: tests.** Include: `atr14` is NaN for the first `ATR_PERIOD`
  rows and equal to `ledger.atr` after; `gap_bars` at the first bar of a Monday
  is the weekend hole and is **not** coerced to 0; `asian_position` is NaN on a
  flat range; `asian_width` differs from `asian_width / tick_usd` (the §2 unit
  trap — assert the value is in price units by comparing to a hand-computed
  `high-low`).
- [ ] **Step 2: implement, run green, commit.**

---

## Task 4: `features/momentum.py`

**Files:** Create `features/momentum.py`; extend `tests/test_features.py`.

**Interfaces:**
- Consumes: `patterns.TREND_LOOKBACK`, `base.register`.
- Produces features: `ret1`, `ret4`, `ret12`, `ret24` (log returns over the
  *past* N bars, `lookback = N`), `dist_high24`/`dist_low24` (close minus the
  highest/lowest of the prior 24 bars, `lookback = 24`), `trend_slope10`
  (OLS slope over `TREND_LOOKBACK` bars, `lookback = TREND_LOOKBACK`).
- The N in these names is backward-looking only. `labels/triple_barrier.py`
  owns the forward returns; a feature named `fwd_*` here is a bug, and the
  registry scan in Task 6 asserts no feature name starts with `fwd`.

- [ ] **Step 1: tests.** On a strictly increasing synthetic frame: every `ret*`
  is positive, `dist_high24` is 0 only when the bar itself is the new high, and
  `trend_slope10` matches a `numpy.polyfit` reference to 1e-9. On a flat frame:
  returns are 0 (not NaN) and `dist_low24` is 0.
- [ ] **Step 2: implement, run green, commit.**

---

## Task 5: `features/cross_asset.py`

**Files:** Create `features/cross_asset.py`; extend `tests/test_features.py`.

**Interfaces:**
- Consumes: `config.PEERS`, `backtest.load_bars(symbol, tf)`, `base.register`.
- Produces, for each peer label in `config.INSTRUMENTS` with `role == "peer"`:
  - `<label>_ret1` — the peer's 1-bar log return at the most recent peer bar
    whose timestamp is **≤** the gold bar's, plus `<label>_age_min` — minutes
    between that peer stamp and the gold stamp. Coverage is never hidden:
    `^TNX` is 7.5 hours stale on the last gold bar, and that must be visible as
    a number, not silently forward-filled into equality.
  - `gold_vs_dxy_rsi_free` is not built. `dxy_ret12` and `gold_ret12` exist by
    then; relative strength is one subtraction, added only if a Stage 6 verdict
    asks for it.
- `load_bars` is called once per peer inside `build`, not per feature: register
  a family-level `preparer` in `base` (one entry, `setup(frame, ctx)`) rather
  than re-reading SQLite 6 × 14k times.

- [ ] **Step 1: tests.** The point-in-time test from §13 is the core one: take
  DXY over a window, compute the feature, then inject a *later* revision (change
  a price at a timestamp after the row under test, or append a new bar) and
  assert every value at or before the injection point is byte-identical. A
  second test appends a bar **before** the window and asserts the early values
  change — a feature that refuses to change when earlier data arrives is not
  causal, it is frozen. A third test uses a peer series with a deliberate hole
  and asserts `age_min` reports the hole instead of the value being copied from
  a stale bar without comment.
- [ ] **Step 2: implement.** As-of alignment via
  `pd.merge_asof(..., direction="backward", allow_exact_matches=True)` on
  tz-aware UTC stamps; no interpolation across the leading hole before the
  peer's first bar.
- [ ] **Step 3: run green, commit.** Report measured coverage per peer over the
  pinned slice in the commit message — that number is Stage 6's input.

---

## Task 6: the §13 lookahead gate and the embargo wiring

**Files:** Modify `tests/test_features.py`; modify `features/base.py` only if a
gate finds a real violation.

**Interfaces:**
- Consumes: everything above, `harness.fixtures.recorded_window`,
  `harness.splits.walk_forward`, `harness.grid.grid_stats`,
  `harness.correction.correct_grid`, `harness.placebo`.
- Produces: `test_no_feature_can_see_the_future` and
  `test_longest_lookback_purges_the_overlap`.

- [ ] **Step 1: the gate.** For every registered feature, over a strided sweep
  of `i` across the pinned slice (stride chosen so the check stays under ~10 s),
  assert `compute(frame.iloc[:i+1])` equals `compute(frame)[i]` — NaN must match
  NaN, and `rtol=1e-12`. Timing features must pass at *every* `i` including the
  first; price features must pass only from their declared `lookback`, which is
  the test that proves the declared number is honest: assert the feature is
  NaN at `lookback - 1` and finite at `lookback`.
- [ ] **Step 2: the leak that matters.** Add a negative control so the gate
  cannot pass vacuously (the memory lesson: a harness with no positive control
  proves nothing): register a deliberately forward-looking feature inside the
  test, assert the gate *catches* it, then unregister it.
- [ ] **Step 3: embargo wiring.** Assert
  `label_overlap(train, test, horizon)` is 0 for every fold when
  `purge=horizon, embargo=max_lookback()`, and that with `embargo=0` the same
  folds report a non-zero overlap. That is §7's claim, stated as a test.
- [ ] **Step 4: hand the new families to the spine.** One measured, reproducible
  read — no judgement written into `features/`:
  `grid_stats`-style bucketing of the pinned slice by tercile of `atr14` and by
  sign of `ret12`, scored at `horizon=12`, then `correct_grid` and
  `placebo.survivor_counts`. Print the numbers; commit them in the message.
  Expected and acceptable outcome: **nothing survives.** The plan's success
  criterion is the gate, not a discovery.
- [ ] **Step 5: full sweep** — `test_features`, `test_harness`, `test_labels`,
  `test_archive`, `test_schedule`, `test_units`, `test_bars_symbol`,
  `test_config` — and `python -m harness.repro` must still exit 0. Every stage-4
  anchor is unchanged or this task is not done.
- [ ] **Step 6: delete probes, commit.**

---

## Verification Summary

| Check | Command | Expected |
|---|---|---|
| Feature contract | `python tests/test_features.py` | all checks pass, including the planted forward-looking catch |
| §13 lookahead | same file | every feature equals its own prefix computation |
| §13 point-in-time | same file | injecting a later peer revision changes nothing at or before it |
| Embargo | same file | zero label overlap at `purge=12, embargo=max_lookback()` |
| Stage 4 untouched | `python -m harness.repro` | exit 0, 19/19 |
| Regression | `for t in ...; do python tests/$t.py; done` | config 14/14, units 10/10, bars_symbol 5/5, schedule 10/10, archive 20/20, labels 29/29, harness 46/46 |
| `test_rag.py` | `python tests/test_rag.py` | **13/21 expected** — live-DB fixture, documented in `tests/README.md`, not caused by this stage |

## Deliberately not in this plan

- **Event features (`events_features` from §11).** `news` holds 43 rows; any
  proximity feature is unmeasurable at that sample and would be decoration. The
  30-minute blackout stays a live guard until the calendar is populated, and §11
  is honoured in the only honest order: the feature earns its place after it has
  data, not before.
- **The `features` table in SQLite.** §5 shows it, but persisted features are
  keyed by a feature-list version that changes every time a feature changes, and
  nothing reads it until `daemon.py` (Stage 8). Computing on demand now and
  persisting when a runtime needs it avoids a cache that is stale by design.
- **Model fitting, calibration, thresholds** — Stage 7 (§9's ladder).
- **`report.py`** — Stage 6, which is also the alerts-vs-execution decision gate.
- **Merging `harness/grid.py`'s buckets with `features/timing.py`.** Real
  duplication, deliberate for now: `grid.py`'s output is the pinned §3 anchor and
  `harness.repro` fails if it moves. Fold them together in Stage 6, when
  `report.py` gives a reason for the two to agree.
- **MT5 spot re-measurement** (§14). GC=F is a futures proxy; every number here
  inherits that limit.
