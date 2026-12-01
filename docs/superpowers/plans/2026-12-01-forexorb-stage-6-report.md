# ForexOrb Stage 6 — `harness/report.py` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Deviation from the usual plan shape, declared up front** (same as Stage 5):
> this plan is executed inline in the session that wrote it — credit economy,
> agreed 2026-12-01 — so steps name the *interface and the assertion* rather than
> pasting full bodies. Every test assertion is still concrete.

**Goal:** produce the one ranked edge report ARCHITECTURE.md §7 promises — per
candidate its after-cost expectancy, its **corrected** significance, its
incremental contribution over the §9 baseline rungs that need no model, and its
sample caveats printed inline — so that §12 item 6's decision (alerts vs
execution) can be made on measured numbers instead of on preference.

**Architecture:** three pieces, all inside `harness/` because §7 lists
`report.py` as part of the spine and a claim that has not passed the spine is not
a result.

`harness/candidates.py` declares *what is being tested*: named populations
(bool masks over the pinned/live frame) built from `features/` — which kills the
timing-bucket duplication Stage 5 left in `harness/grid.py` by making `grid`
delegate to it. It also declares, once and in one place, which families are
**primary** (enter the Benjamini-Hochberg count) and which are **exploratory**
(shown, labelled, and never mixed into `m`). A report whose multiplicity is
implicit is a report that cannot be interpreted.

`harness/economics.py` turns a candidate population into trade numbers using
`labels.triple_barrier.label_frame` as the only source of P&L, because §8 puts
the cost *inside* the label: a candidate can never be paper-profitable and
untradeable in fact. Everything downstream is arithmetic on that array.

`harness/report.py` joins the two, adds the §9 rung 0-2 walk-forward yardstick
and the placebo verdict, ranks, prints the caveats, and writes the artifacts. It
**recommends**; it does not decide and it does not place an order — the decision
is the human's, and §11's `DEMO`-account rule stays the only execution gate.

**Tech Stack:** Python 3.11.9, numpy, pandas. `scipy`/`scikit-learn` still
unused (Stage 7). Standalone `[PASS]/[FAIL]` runners; pytest is not installed.

**Spec:** [ARCHITECTURE.md](../../../ARCHITECTURE.md) §7 (the report contract),
§8 (cost inside the label), §9 (rung 0-2 = the yardstick), §11 (limits that
consume this output), §12 item 6 (the decision gate), §13 ("Golden report":
`report.py` output diffed against a fixture). Prior stages:
[stage-4 plan](2026-12-01-forexorb-stage-4-harness.md),
[stage-5 plan](2026-12-01-forexorb-stage-5-features.md).

## Global Constraints

- **Never read or print `.env` values.** Scratch probes go in gitignored
  `logs/_*.py` and are deleted before the stage's final commit.
- Multi-line `python -c` breaks under pyenv-win on Git Bash. Use a probe file.
- Commit per task. Push only when asked.
- **`harness.repro` must exit 0 at every commit.** Its 19 anchors include
  `buckets.clear = 5`, which is computed from `grid.grid_stats`; the candidates
  merge has to leave that population byte-identical or the design doc's §3
  numbers die with it.
- **One definition of a trade.** `labels.triple_barrier` is the only P&L source.
  `ledger.simulate` (the pattern engine's structural stops) stays what it is:
  the old answer key, not a second economics engine.
- **Two definitions of "won", never conflated.** §3's 54.6% is the sign of a
  *gross forward return*; a triple-barrier hit is `net > 0` after the spread.
  Both appear in every table, each named.
- Multiplicity is declared, not implied: `m` is printed per family, exploratory
  rows are excluded from the BH count, and the number of horizons × sides ×
  `k` in the primary family is a constant in one file.
- Every randomised routine takes an explicit `seed`; the report is re-runnable
  and a re-run on the same data must produce a byte-identical JSON.
- The report writes files but changes no runtime state: no alert sent, no order
  placed, no guard consulted. Stage 8's `daemon.py` consumes it.

## Measured ground truth

Read off the machine on 2026-12-01 over the pinned 13,735-row `GC=F` 1h slice
(2024-05-16 04:00 → 2026-10-08 23:00). `k = 1.0` (target = 1 ATR, stop = 1 ATR),
LONG side, `ledger.ROUND_TRIP_USD = 0.71` = 7.1 ticks, `cost_version`
`68c08fae51df`, median `atr14` = **13.06 USD** on a median close of 3,396.60.

| quantity | value |
| --- | --- |
| breakeven hit rate at the median ATR | **0.5272** |
| always-LONG, `horizon=1` | n 13,720 · hit 0.4472 · mean net −1.057 USD (−10.6 ticks) · PF 0.741 · t_nw −11.56 |
| always-LONG, `horizon=4` | n 13,717 · hit 0.4720 · mean net −1.324 USD · PF 0.807 · t_nw −6.48 |
| always-LONG, `horizon=12` | n 13,709 · hit 0.4734 · mean net −1.522 USD · PF 0.817 · t_nw −4.72 |
| always-LONG, `horizon=24` | n 13,697 · hit 0.4733 · mean net −1.477 USD · PF 0.826 · t_nw −4.05 |
| reason mix at `h=24` | tp 6,435 · sl 7,200 · time 62 · ambiguous 215 · unusable 38 |
| gross direction at `h=12` | +4.8 bps/bar, hit 54.55%, t_naive 5.54, **t_nw 1.94**, eff_n 1,143 |
| `atr14` tercile cuts | 8.62 / 17.61 |
| Stage 5's best gross buckets | low-ATR/up +11.1 bps, mid-ATR/up +12.4 bps — placebo verdict `noise` |
| label cost | `label_frame` 0.6-1.1 s per side per horizon on 13,735 rows |

The shape of the answer is already visible and the plan does not prejudge it:
the drift is real but its corrected t is 1.94, while an undirected long costs
1.1-1.5 USD per trade against a 13 USD target. **A candidate must beat a 52.7%
net hit rate to be worth an order**, and no unconditional population does. What
the report has to establish is whether any *conditional* population does, with
the multiplicity of asking on the record.

## File Structure

| File | Responsibility |
|---|---|
| `harness/candidates.py` | Named populations + the primary/exploratory declaration + `m` accounting. No statistics. |
| `harness/economics.py` | Population → trade numbers (net/gross, hit, PF, maxDD, block CI, breakeven). No judgement. |
| `harness/report.py` | Join, rank, judge (BH + floor + placebo + ladder), print caveats, write artifacts, CLI. |
| `harness/grid.py` | Modified to delegate its hour/weekday masks to `candidates`; its output must not change. |
| `tests/test_report.py` | §13's "Golden report" row, the ladder's no-peek rule, and the arithmetic of both new modules. |
| `logs/report_*.json` / `.csv` | Artifacts (gitignored `logs/`), the input to the Stage 6 decision and Stage 7's baseline. |

---

## Task 1: `harness/candidates.py` — what is being tested, in one place

**Files:** Create `harness/candidates.py`; modify `harness/grid.py`.

**Interfaces:**
- Consumes: `features.base.build/names`, `config` session hours, `patterns.WARMUP`,
  `marketdata.schedule.ROLLOVER_*`.
- Produces:
  - `PRIMARY_HORIZONS = (12, 24)`, `SIDES = ("LONG", "SHORT")`, `K_DEFAULT = 1.0`,
    `EXPLORATORY_HORIZONS = (1, 4)`, `EXPLORATORY_K = (1.5, 2.0)`.
  - `populations(frame, *, ctx=None, terciles=("atr14", "ret12", "asian_width",
    "realised_vol12", "bar_range")) -> list[(key, mask, meta)]` — every mask the
    report will test: the 24 `hour H` and 5 `weekday D` (via `timing_masks`),
    `is_rollover`, `is_asian_window`, `is_london_window`, terciles `f:tierN`
    (3 per named feature) and sign buckets `f:pos`/`f:neg` for `ret12`. Crossed
    populations (hour × weekday) are deliberately absent: §3 measured 29
    buckets as *29 ways to ask the same question* and the BH count is the price
    of asking; multiplying them would buy 145 more tests to find an interaction
    nobody has evidence for. `meta` carries `family` (`timing` / `state` /
    `cross_asset`), `feature`, and `level`.
  - `timing_masks(index) -> list[(key, mask)]` — the 24+5 the §3 grid uses,
    same keys, same warmup rule.
  - `n_tests(*, horizons=PRIMARY_HORIZONS, sides=SIDES) -> int` and
    `families(keys) -> dict[family, int]`.

- [ ] **Step 1: tests.** Assert `timing_masks` returns 29 keys whose masks equal
  `grid.bucket_masks`' for the same index (the dedup is proven, not claimed);
  that every mask is a bool array of frame length; that no population has fewer
  than `MIN_N` rows on the pinned slice *unless* it is the rollover bucket, which
  is allowed and must be named as thin; that tercile cuts are computed from
  causal values only (no use of `fwd` anywhere in the module — grep-level test:
  `forward` does not appear in the file); and `n_tests` equals
  `len(populations) × len(horizons) × len(sides)`.
- [ ] **Step 2: implement, run green, run `python -m harness.repro`.** If the
  buckets anchor moves, the delegation is wrong — fix the delegation, not the
  record.
- [ ] **Step 3: commit** with the measured population count per family.

## Task 2: `harness/economics.py` — the after-cost arithmetic of a population

**Files:** Create `harness/economics.py`; extend `tests/test_report.py`.

**Interfaces:**
- Consumes: `labels.triple_barrier.label_frame` (only P&L source),
  `harness.metrics.summary/effective_n/block_mean_ci`, `config.tick_usd`,
  `ledger.ROUND_TRIP_USD/cost_model_version`.
  - **`label_frame` is not extended.** It returns `net` but not `gross`
    (`labels/triple_barrier.py:159-168`), and `gross` is not a second quantity:
    `net = gross − ROUND_TRIP_USD` by construction at
    `labels/triple_barrier.py:65`. Carrying both would let the two drift, so
    `economics.py` derives `gross = net + ledger.ROUND_TRIP_USD` and a test
    requires the gap between `mean_net_usd` and `mean_gross_usd` to equal the
    cost exactly. The `atr` argument comes from
    `features.base.build(frame)["atr14"]`, which is `ledger.atr` per bar
    (`features/volatility.py:34-40`) — one ATR model for the target, the
    breakeven and the tick conversion.
- Produces:
  - `label_bank(frame, *, sides=SIDES, horizons=PRIMARY_HORIZONS, k=K_DEFAULT)
    -> dict[(side, horizon)] = label_frame output` — computed once per run,
    sliced per population afterwards. Labels depend only on bars, never on a
    population, so this must be a cache, not a recompute.
  - `economics(net, *, atr, horizon, tick_usd) -> dict` with `n`, `hits`
    (`net > 0`), `hit_rate`, `mean_net_usd`, `mean_net_ticks`, `mean_net_bps`,
    `mean_gross_usd`, `profit_factor`, `max_drawdown_usd`, `ci_block` (from
    `metrics.block_mean_ci`, seeded), `t_naive`, `t_nw`, `eff_n`,
    `breakeven_hit` = `0.5 + ROUND_TRIP_USD / (2 · median atr)`,
    `edges` = `hit_rate − breakeven_hit`, `cost_version`.
  - `rows_for(pop, bank, ...) -> list[dict]` — one row per
    (population, side, horizon).

- [ ] **Step 1: tests.** Hand-built labels: a 6-bar frame where the barrier
  outcome is known by construction, asserting `mean_net_usd` equals
  `mean(gross) − ROUND_TRIP_USD` exactly and that `breakeven_hit` moves the way
  the formula says when ATR doubles; `hit_rate` counts `net > 0` and a net of
  exactly 0 is a miss (Stage 4's one-definition rule); `max_drawdown` on a
  known sequence; the CI is reproducible for a fixed seed and *wider* than the
  iid interval when the overlap is real; `label_bank` calls `label_frame`
  `len(sides) × len(horizons)` times for any number of populations (a counter
  injected through a fake — the cache must be observable).
- [ ] **Step 2: implement, run green.** Then the reconciliation: the always-LONG
  `h=24` row over the full slice must reproduce **−1.477 USD / hit 0.4733 /
  PF 0.826** from the table above. That is this task's acceptance test, written
  as an assertion against the pinned fixture.
- [ ] **Step 3: commit.**

## Task 3: judgement — corrected significance and the placebo, per family

**Files:** Create `harness/report.py` (judgement only; the ladder lands in Task 4
and the CLI in Task 5, same file); extend `tests/test_report.py`.

**Interfaces:**
- Consumes: `harness.correction.correct_grid`, `harness.placebo`,
  `economics` rows.
- Produces `judge(rows, *, alpha=0.05, min_n=200) -> dict` adding to each row
  `qvalue`, `clears_bh`, `t_floor`, `clears_floor`, and returning
  `{"m_primary", "m_exploratory", "bh_clear", "floor_clear",
  "expected_false_positives", "thin_survivors", "placebo": {...}}`.
  - BH runs on the **Newey-West** p-value (`p_key="p_nw"`) over primary rows
    only. Stage 5 measured that BH on naive p over 12-bar overlapping labels
    over-rejects twelvefold against its own chance floor; a report that scored
    naive p would be printing §3 trap 1 as a finding.
  - The placebo permutes *within* the same mask set (`placebo.permute_groups`)
    for the same `m`, with `n_perm=200, seed=0`, and its survivor count and
    max|t| are stored next to the real ones. The report's verdict for a
    candidate is `evidence` only if the permuted grid does not reproduce its
    survivor count.

- [ ] **Step 1: tests.** On a synthetic grid with a planted effect, `judge`
  ranks the planted row first, marks it `clears_bh`, and the placebo's survivor
  maximum stays below the real count; on a pure-noise grid nothing is
  `clears_bh` and the verdict is `noise`; exploratory rows never change `m`
  (assert by adding one and requiring identical qvalues); a row with `n < 200`
  that clears is listed in `thin_survivors` rather than dropped.
- [ ] **Step 2: implement, run green, commit.**

## Task 4: the §9 rung 0-2 yardstick, walk-forward

**Files:** Modify `harness/report.py`; extend `tests/test_report.py`.

**Interfaces:**
- Consumes: `harness.splits.walk_forward` with
  `purge=horizon, embargo=features.base.max_lookback()`, `economics`,
  `candidates`.
- Produces `ladder(frame, bank, pops, *, horizon, folds=5, min_train=2000)
  -> dict` with, **out-of-sample only**:
  - `rung0_do_nothing`: 0.0 by definition, always present as the bar.
  - `rung1_base_rate`: trade every test row in the direction the training block
    favoured (majority of its `net` signs).
  - `rung2_best_timing`: the single timing population with the best training
    mean net, applied to the test block.
  - `incremental`: for every reported candidate, its OOS mean net minus
    `rung2_best_timing`'s OOS mean net, so a candidate that only restates
    "trade Tuesdays" reads as 0.
- [ ] **Step 1: tests.** The no-peek rule is the whole task: a frame whose
  *test* block was mutated after the ladder ran must not change any rung's
  *training* choice — assert by picking rung 2 on a train-only copy and
  requiring the same pick when the test block is flipped upside down; folds use
  the Stage 5 embargo (`_span_clear` from `tests/test_features.py` semantics:
  gap ≥ horizon + max_lookback); rung 1's direction equals the training
  majority; `rung0` is exactly 0.0.
- [ ] **Step 2: implement, run green, commit.** If the ladder costs more than
  ~30 s over the pinned slice, report it in the commit message rather than
  silently shrinking the grid.

## Task 5: `harness/report.py` CLI, ranking, caveats, artifacts

**Files:** Modify `harness/report.py` — add `build_report`, `rank`, `caveats`,
`write` and the CLI on top of the Tasks 3-4 bodies; extend
`tests/test_report.py`; create `tests/fixtures/report_v1.json`.

**Interfaces:**
- Consumes: everything above, `harness.fixtures`, `marketdata.archive.staleness`,
  `config`.
- Produces:
  - `build_report(frame, *, ctx=None, alpha=0.05, seed=0) -> dict` — rows,
    ladder, judgement, caveats, provenance (`cost_version`, window, rows,
    `features` list hash, git commit when available).
  - `rank(rows)` — by `mean_net_ticks` descending among primary rows, then by
    `n`; the sort key is written into the JSON so the order is auditable.
  - `caveats(...) -> list[str]` — the inline honesty block, and the plan names
    its contents: the 21:00 rollover population and its n; every population
    under `MIN_N`; `ambiguous` counts; peer coverage and median
    `age_min` per label from Stage 5; `staleness()` of the archive the run read;
    both hit-rate definitions; the fact that GC=F is a futures proxy (§14).
  - `write(row_dicts, *, json_path, csv_path)` and
    `python -m harness.report [--tf 1h] [--symbol GC=F] [--fixture] [--json P]
    [--csv P] [--top N]`.
  - The last stdout block is `DECISION EVIDENCE`, printing for each side:
    best candidate's `mean_net_ticks`, its CI, whether it clears the
    §7 BH+floor+placebo test, the rung-2 delta, and a plain-language line
    saying which of {do nothing, alerts, execution} the numbers currently
    support. **It prints evidence and a recommendation; the decision stays
    with the user.**

- [ ] **Step 1: golden test.** §13's "Golden report" row: `build_report` over
  `harness.fixtures.recorded_window()` is written to `tests/fixtures/report_v1.json`
  and the test re-derives it and diffs the ranked key list, the top-5 rows, `m`,
  and every `clears_*` flag. Determinism is part of the test: two calls in one
  process give identical dicts, so any unseeded RNG shows up immediately.
- [ ] **Step 2: run on the live archive** (no `--fixture`) and on the pinned
  slice. Both must complete; the live run's caveats must name the staleness of
  whatever it read.
- [ ] **Step 3: commit** with the measured top rows and the decision-evidence
  text in the message.

## Task 6: documentation, sweep, and the decision gate handed back

- [ ] **Step 1: `tests/README.md`** gains a `test_report.py` section: what the
  golden fixture pins, why BH runs on `p_nw`, and that a changed cost model
  invalidates the golden file by design (`cost_version` is inside it).
- [ ] **Step 2: ARCHITECTURE.md §12** item 6 gets a one-line status: built,
  with the measured verdict. No other prose change — §3's numbers are the
  record, and this stage does not rewrite them.
- [ ] **Step 3: full sweep** — `config 14/14, units 10/10, bars_symbol 5/5,
  schedule 10/10, archive 20/20, labels 29/29, harness 46/46, features 36/36,
  report N/N`, and `python -m harness.repro` exit 0 with 19/19.
- [ ] **Step 4: delete `logs/_*.py` probes, commit.**
- [ ] **Step 5: present the decision evidence to the user** and stop. Stage 7
  (model ladder rungs 3-4) does not start until the alerts-vs-execution call is
  made, because the two need different artifacts: an alert needs a *correct
  ranking*, execution needs a *cost-cleared expectancy* and §11's risk limits.

## Verification Summary

| Check | Command | Expected |
|---|---|---|
| Candidates dedup | `python tests/test_report.py` | `timing_masks` == `grid.bucket_masks` |
| §3 record intact | `python -m harness.repro` | exit 0, 19/19, `buckets.clear` unchanged |
| Economics reconciliation | same file | always-LONG h=24 = −1.477 USD, hit 0.4733, PF 0.826 |
| Ladder no-peek | same file | mutating the test block cannot change rung 2's pick |
| Golden report | same file | diff vs `tests/fixtures/report_v1.json` clean, twice in a row |
| Live run | `python -m harness.report` | completes, caveats name archive staleness |
| Regression | per-file loop | every earlier suite at its prior count |
| `test_rag.py` | `python tests/test_rag.py` | 13/21 expected, unchanged, documented |

## Deliberately not in this plan

- **Rungs 3-4 of the ladder** (LogisticRegression, HistGradientBoosting).
  Stage 7. The report measures against rungs 0-2 precisely so that Stage 7 has
  a bar to clear rather than a blank page.
- **Any execution authority.** `report.py` never imports `broker.py`, never
  reads a guard, and never sends a Telegram message. §11's `DEMO`-account rule
  remains the only thing standing between a verdict and an order.
- **Re-measuring the cost model.** `HALF_SPREAD=0.28 / SLIPPAGE=0.15` were
  measured once on MetaQuotes-Demo in one session; §14's MT5 spot
  re-measurement is still owed and the report prints `cost_version` so a future
  change is visible rather than absorbed.
- **Event features.** `news` still holds 43 rows; a proximity column would be
  decoration with a p-value attached.
- **`daemon.py`, alert routing, and the deletions** — §12 items 8 and 9.
- **Rewriting `autotrade.py`'s guards.** They consume this report's output; the
  rewrite waits for the decision this stage exists to inform.
