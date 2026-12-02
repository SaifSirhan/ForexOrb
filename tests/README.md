# tests/

Standalone regression suites for the alert pipeline, the data archive, the
label engine, and the Stage 4 measurement harness. Run any of them either way:

    python tests/test_rag.py      # standalone, no pytest needed
    python -m pytest tests/       # if pytest is installed

`test_rag.py` covers the code-level P2.8 checks: 2.8.1 (injection role
sequence), 2.8.2 (CI reuse from `ledger.wilson_interval`), 2.8.3
(insufficient-sample honesty), 2.8.4 (lookahead exclusion), 2.8.6
(caching), plus the RAG failure modes. It also covers the WS1.2 base-rate
annotation (footer shape, insufficient-sample wording, two-pattern cap,
cache reuse, footer kept out of the model's text) and the WS1.3 prior
pre-filter (causal `prior_at` exactness, `classify_prior` thresholds,
`prior_status` stamping, `stats(only_counted=True)`, and Guard #3's
filtered query reporting its exclusions).

**P2.8.5 (counterfactual) and P2.8.7 (ablation) are deliberately absent.**
They need a live DeepSeek call and measure model *behaviour*, not code
correctness, so they are not regression checks. They were a one-time
finding, documented in the project's notes: with a real chart, identical
`Bias:`/`Confidence:` output across RAG-off, RAG-on, and a deliberately
absurd 99% injected base rate, while the RAG block was verifiably in the
prompt (+121 prompt tokens). Conclusion recorded at the time: the retrieved
base rates reach the model but do not move its structured decision, so RAG
is decorative on this model. Re-run those two by hand if the model changes.

## `test_rag.py` is not hermetic — read this before trusting a red run

Unlike `test_archive.py`, which injects both its fetcher and its database,
`test_rag.py` reads the live `logs/forex.db` and asks it for a fixture
(`_first_pattern_with_sample`: "a candlestick pattern on the newest closed
bar with at least `MIN_SAMPLE` occurrences"). When the market currently
prints no pattern on that bar, the fixture is `None` and the checks that
depend on it fail as *"need a detected pattern"*, *"expected a non-empty
block"*, *"no RAG block in the outgoing messages"* — the code under test is
fine, the sample is absent.

Measured 2026-12-01: 13/21 against the freshly seeded archive (`detect_all`
returned nothing on the newest closed 1h bar at 03:00 UTC) and 21/21 against
`logs/forex.pre-archive-2026-12-01.db` with the same code. The archive
seeding is what moved the fixture, not a change to `rag.py`.

The fix is to pin the frame — build a synthetic series known to contain a
pattern with a known sample size, the way `test_archive._frame` builds its
bars — instead of praying the market cooperates on the day the suite runs.

Stage 4 pinned fixtures for *its own* gate (`tests/fixtures/`, see
`test_harness.py` below) and deliberately did **not** extend them to
`test_rag.py`: this suite exercises the prompt-building path that Stage 5 is
expected to retire along with the RAG layer, so pinning its live-DB fixture
would be work thrown away. Until that retirement, compare a red `test_rag`
run against `logs/forex.pre-archive-2026-12-01.db` before reading it as a
regression. The harness was checked that way on 2026-12-01: with all five
`harness/` modules present, `test_rag.py` still failed only on the
live-data fixture (`grep harness tests/test_rag.py` returns nothing — no
Stage 4 file is on its import path).

## `test_labels.py` — the Stage 3 answer key

    python tests/test_labels.py

Pure arithmetic on synthetic frames, except
`test_cli_reports_the_class_distribution`, which reads whatever `GC=F` 1h
history `logs/forex.db` holds and prints `[skip]` when the archive is too
short to label. It checks the *shape* of the summary (counts add up, every
bar is accounted for, `cost_version` is stamped), never the market's
numbers, so a fresh seed cannot turn it red.

The suite also holds the causality guards for the `ledger` helpers the labels
reuse (`ledger.atr`, `ledger.entry_price`, `ledger.exit_price`), because the
labels are only as honest as that shared fill model.

## `test_harness.py` — the Stage 4 gate

    python tests/test_harness.py     # 46 checks, all synthetic
    python -m harness.repro          # 19 anchors, reads the pinned fixtures

This suite is the opposite of `test_rag.py`: **hermetic by construction**.
The statistical checks build their own series (a seeded random walk, a grid
with a planted effect, a pure-noise grid) and assert the *invariants* — a
purged fold's train never reaches into its test block, the block bootstrap
widens when the overlap is real, Newey-West moves with the sign of the
autocorrelation, permutation conserves bucket sizes, and the two corrections
disagree in the documented direction: on the recorded 29-bucket grid 6 rows
clear p<0.05 naive, 5 survive Benjamini-Hochberg, and 1 clears the Bonferroni
floor. Nothing here can turn red because the market had a quiet week.

`harness.repro` is the other half: it re-derives every number ARCHITECTURE.md
§2/§3 quotes and exits non-zero on a miss, so a future change to the fill
model or the pattern engine that moves a documented figure fails loudly
instead of silently invalidating the design doc.

### Fixtures in `tests/fixtures/`

| File | Purpose |
| --- | --- |
| `gc1h_recorded_window.csv.gz` | 13,735 `GC=F` 1h OHLC rows sliced to the documented 2024-05-16 → 2026-10-08 window. Loaded by `harness.fixtures.recorded_window()`; the only bar source the harness trusts. |
| `ledger_1h_counted_pnls.json` | The 602 counted per-round-trip P&Ls `ledger.simulate` produces over that exact slice, with the ordering stamp. Lets the metrics tests work on real trade arithmetic without re-running the engine. |
| `record.json` | The hand-transcribed §2/§3 answer key — window, engulf, ledger, Tuesday, bucket, and rollover anchors, each with its own tolerance. Written by the builder, read by `harness.fixtures.record()` and `harness.repro`. |

Rebuild all three:

    python tests/make_fixtures.py

The builder reads `logs/forex.db`, re-slices, re-simulates, and **asserts the
round-trip still matches `record.json`** before writing — so a rebuild cannot
quietly drift the record. It fails loudly if it does.

### One measured consequence of pinning

`backtest.py --tf 1h` reads the *live* archive, which now holds ~820 bars
past the recorded window, so it reports 681 bullish-engulfing events at +12
(53.9%) where the record says 643 (54.9%). That is drift in the data, not a
regression in the code — which is precisely the reason the recorded numbers
moved into a fixture. Compare a live `backtest.py` run against
`python -m harness.repro`: the former answers "what does the archive say
today", the latter answers "does the code still produce what the design doc
claims".

## `test_features.py` — the Stage 5 gate

    python tests/test_features.py     # 36 checks, ~20 s

Twenty-nine of them are synthetic. The last seven are ARCHITECTURE.md §13's
lookahead row run against the pinned 13,735-row `GC=F` 1h slice:
`build(frame.iloc[:i+1])[-1] == build(frame)[i]` for every registered feature at
32 prefixes (`GATE_STRIDE = 431`, deliberately not a multiple of 24 or 7 so the
sweep lands on a different hour and weekday each time instead of testing one
hour 32 times). Measured: **0 breaks over 31 features, 12.3 s.**

Three things stop that green from being earned by an empty test:

* `test_a_planted_forward_look_is_caught_by_the_same_gate` registers
  `Close.shift(-1)/Close - 1` inside the test, runs it through the *same*
  helper, requires the disagreement, and unregisters it in a `finally`. Caught
  on 32/32 prefixes; at row 0 the full build says −0.0005 and the prefix build
  says NaN.
* `test_no_feature_is_defined_before_it_declares` requires NaN in the first
  `lookback` rows, and `test_a_declared_lookback_is_not_padding` requires the
  ten price features to *start* on exactly their declared row — a padded
  lookback inflates the embargo and hides nothing.
* The peer columns are gated against a prefix-cut peer context (`_ctx_at`): a
  peer frame sliced to what could have been read at bar `i` is different context
  from the whole archive, and gating the whole archive against every prefix
  would pass trivially. **This is the one non-hermetic input in the file** — it
  reads `logs/forex.db` through `cross_asset.load_peers`. With no peers archived
  the sweep drops those 12 columns and still covers every other family; the
  cross-asset causality tests above stay hermetic.

### What the embargo is for

`test_the_embargo_is_what_separates_the_two_spans` states §7's sentence as a
number instead of a sentence. A train row spans `[t − lookback, t + horizon]`
and a test row spans `[j − lookback, j + horizon]`. With `purge=horizon,
embargo=0`, `label_overlap` is 0 for all five folds and the spans still share
bars in all five; with `embargo=base.max_lookback()` (=24) both are clear.
Without any purge, `label_overlap` is exactly `horizon` — so the wired result
is the wiring, not the split.

### The measured spine read (Stage 5's output, not a discovery)

Grid: terciles of `atr14` (cuts at 8.62 and 17.61 points) × sign of `ret12`,
scored at `horizon=12` on the pinned slice — 6 buckets, 200 seeded permutations.

| statistic | value |
| --- | --- |
| unconditional | +4.8 bps/bar, hit 54.55%, n 13,723, t_naive 5.54, **t_nw 1.94**, eff_n 1,143 |
| BH on naive p | 4 clear at p<0.05, 3 survive BH, 3 clear the per-bucket Bonferroni floor |
| BH on Newey-West p | **2** survive: low-ATR/up +11.1 bps (n 2,767, t_nw 3.54), mid-ATR/up +12.4 bps (n 2,443, t_nw 2.83) |
| placebo, naive p | permuted survivors max 6, mean 3.23 against a 0.30 chance floor → verdict `noise` |
| placebo, NW p | permuted survivors max 2, mean 0.18 vs 2 real → verdict `noise` |
| max&#124;t&#124; permutation | real 8.82 naive / 3.54 NW, best of 200 permutations 5.95 / 3.38 → calibrated p 0.005 |

Nothing survives, and the two halves of that sentence carry different weight.
The permuted grid never reproduces the strongest statistic (p 0.005), but it
does reproduce the *survivor count* on both p-keys, which is what a grid
decision is made of — so the pipeline cannot distinguish these two buckets from
luck at this sample. The naive column is the more useful result: a shuffled grid
averages 3.23 BH survivors where chance says 0.30, i.e. twelvefold over-rejection
on 12-bar overlapping labels. That is §3 trap 1 measured on the new features
instead of argued about. `atr14` and `ret12` are Stage 6 inputs, not findings.

### Peer coverage on the pinned slice

`<label>_ret1` is non-NaN for 94.1% of the window on DXY, Crude and Silver,
94.0% on US10Y, 100% on SPX and VIX. The 810 missing rows have one cause: the
first four archives begin 2024-07-10, eight weeks after the window opens. Median
`age_min` is 0 for the four CME/FX feeds and 450 (SPX) / 460 (US10Y) because
those only print inside the US session; worst-case age is 3,180–5,610 minutes,
which is weekends. Stage 6 has to decide whether a 450-minute-old peer print
counts as context or as noise.

## `test_report.py` — the Stage 6 gate

    python tests/test_report.py     # 50 checks
    python -m harness.report        # the §7 report on the live archive
    python -m harness.report --fixture   # the same report on the pinned window

Sections mirror the modules: 18 population checks on a hand-built feature
frame (partition arithmetic, the alias rule, the causal flag), 10 after-cost
arithmetic checks (the always-LONG reconciliation against the plan's measured
ground truth −1.477 USD / hit 0.4733 / PF 0.826 lives here), 7 judgement
checks, 7 ladder checks, 8 report checks.

**Why BH runs on `p_nw`, not the naive p.** Stage 5 measured it (table above):
on 12-bar overlapping labels a *shuffled* grid averages 3.23 BH survivors
against a 0.30 chance floor on naive p — twelvefold over-rejection — so BH on
naive p would print §3 trap 1 as a finding. The report therefore judges the
primary family on the Newey-West p-value, keeps the per-row Bonferroni |t|
floor (per-row degrees of freedom: the thin 21:00 bucket needs a larger
statistic than a 2,813-row weekday bucket), and refuses the naive column as a
decision basis.

**The ladder's no-peek test.** `test_mutating_the_test_block_cannot_change_rung_2s_pick`
negates every label in the final fold's test block and requires rung 2's picks
to be byte-identical. Only the *final* fold: with an expanding window, earlier
test blocks become part of later training prefixes, so mutating them is
training contamination, not a peek — the one block no training prefix ever
sees is the last one.

### What the golden fixture pins

`tests/fixtures/report_v1.json` is one full `build_report()` over the pinned
13,735-row window. The test rebuilds it in-process and diffs: the full ranked
`(key, side, horizon)` order, the top-5 rows byte-identical, `m_primary`,
`bh_clear`, every primary row's `clears_bh`/`clears_floor` flags, and the
caveats list. Cross-process agreement with a committed artifact is the
determinism proof — two in-process builds would cost ~2 minutes for the same
information.

**A changed cost model invalidates the golden file by design.**
`cost_version` is inside the provenance block (`68c08fae51df` for
HALF_SPREAD 0.28 / SLIPPAGE 0.15); re-measure the spread and the fixture's
labels, means and verdicts are no longer the record — regenerate it
deliberately, never silently:

```python
from harness import fixtures, report
report.write(report.build_report(fixtures.recorded_window()),
             json_path="tests/fixtures/report_v1.json")
```

### The Stage 6 measured read

On the pinned window (m=192 primary tests): naive 70 clears, BH 49,
Bonferroni-floor 16, against 9.6 expected by chance — and the placebo verdict
is **noise**: cycle-spun label banks reach 58 BH survivors vs 49 real
(max-|t| permutation p 0.015). The live-archive run agrees (65 vs 68 spun).
The grid's survivor count cannot be told apart from a shuffled alignment, so
the DECISION EVIDENCE block recommends *do nothing* on both sides and the
alerts-vs-execution decision is handed back with exactly that evidence. The
ranked top rows (SHORT, high-ATR terciles, +15.6 ticks/trade) do not clear
BH; the rows that do clear are negative-expectancy. Ladders, purged
walk-forward with purge=horizon and embargo=24: LONG rung 1 −0.445 USD vs
rung 2 −0.822 USD (picks hour 18/19), SHORT rung 1 −1.705 vs rung 2 −0.429
(picks hour 21/11) — nothing beats its own base rate after costs.

### One measured consequence: the grid skips the iid interval

`metrics.summary(iid=False)` exists because the ledger's percentile bootstrap
is a Python loop: 49 populations × 2,000 resamples × ~4,500-row buckets cost
~9 minutes per build for an interval no statistic in `judgement` reads. The
grid's uncertainty story is the block CI (numpy, 2,000 resamples, block =
horizon) plus Newey-West; `test_iid_interval_defers_to_the_ledger` still
holds — any single candidate that deserves the full-precision interval calls
`metrics.summary` with `iid=True` and gets the ledger's exact implementation.

## `test_desk_evidence.py` — the GUI evidence panel's content

    python tests/test_desk_evidence.py     # 7 checks

The desk ([gui.py](../gui.py)) is viewer-only now, and its evidence panel
renders lines built by [desk_evidence.py](../desk_evidence.py). This suite
covers that pure layer: the not-built pointer naming the one report command,
the grid/placebo/per-side verdict lines on a JSON-shaped report (nulls, not
NaN — the round trip a real `report.json` took), `load_report`'s tolerance
of missing/broken files, the cost line, the staleness lines, and the
alert-only mode line. No QApplication is constructed — the Qt wiring is
checked by hand.




## `test_paper.py` — the forward paper-trade log (ARCHITECTURE.md §10)

    python tests/test_paper.py     # 18 checks

No network and no shared database: every entry point takes a connection the
test built, a state path in a temp dir, and an alert CSV path. The fixture
series are synthetic on purpose — a rule booked on real gold bars is evidence,
and evidence belongs in `logs/forex.db`, not in a test.

What it pins, in the order the risk sits:

- `describe_rule` refuses a tercile cut. `candidates.ladder_eligible` only
  returns causal populations, so a quantile key reaching the forward log means
  the caller picked something it was told not to pick — that raises rather than
  leaking a whole-sample statistic into a per-bar decision.
- `in_rule` reads one bar's own feature row, never the sample around it.
- `pick` refuses a thin archive (`MIN_FIT_BARS`) and freezes `cost_version` with
  the rule, so a re-costed ledger cannot inherit an old verdict.
- `open_fills` is idempotent, skips the newest bar (its fill has not printed),
  and books the timing rung only inside the picked population.
- `resolve_fills` leaves a short-horizon row pending, and the stored net is the
  stored fill pair to the cent — entry and exit are both quoted through the
  spread, so the costs are inside the label rather than subtracted later (§8).
- `cells` keeps fills in bar order. `ledger.expectancy_verdict` splits by
  position and documents that the input must already be ordered by exit time,
  so a sort here would corrupt the verdict, not just the display.
- `pick` starts `last_booked_ts` at the newest bar it could see, and
  `open_alert_fills` ignores breaks that predate the refit.
- **A refit does not rewrite history.**
  `test_a_stale_state_refits_without_rewrite_forward_history` is the whole point
  of the design: without it, a daily refit re-books the training prefix as
  "forward" fills and the six-month sample silently becomes the in-sample table
  again.

## `test_events.py` — the calendar context layer's cadence

    python tests/test_events.py    # 11 checks

Hermetic: `fetch_calendar_any`/`fetch_dxy`/`fetch_10y`/`_save_calendar`/
`_load_cached` are all stubbed, so nothing here reaches the network or
`logs/forex.db`. The suite exists because of a measured console symptom: the desk
printed `[events] finnhub calendar unavailable: calendar HTTP 403` on every 5-minute
news tick. That 403 is a fact about this install — the key is present (40 chars)
and `calendar/economic` is not entitled to it, which is why the keyless biquote
branch is what fills the cache (measured: 7 gold-relevant rows, ADP 2026-12-02,
NFP and Unemployment 2026-12-04). Three fixes, each pinned by the mutation that
removes it:

- `refresh_if_stale` now honours `FETCH_INTERVAL_MIN`. Before the fix,
  `_last_calendar_fetch` was **write-only** — no reader, so the function fetched
  on every call and the desk's 300 s timer outran a 30 min interval by six.
  Removing the gate fails `test_the_first_call_fetches_and_the_window_blocks_the_rest`
  ("a call inside the interval fetched again") and
  `test_quotes_are_skipped_with_the_calendar` (`(3, 3)` instead of `(1, 1)`).
- `_log_once` makes an identically-failing provider print once per process.
  Reverting it fails `test_a_repeated_provider_failure_prints_one_line`
  ("the failure printed 5 times").
- The chain asks biquote before Finnhub, so a healthy keyless provider costs no
  keyed request at all. Reverting the order fails three checks —
  `test_biquote_answers_first_and_finnhub_is_never_asked`,
  `test_the_keyed_provider_is_only_asked_when_biquote_misses` and
  `test_a_repeated_provider_failure_prints_one_line` — which is the point: the
  order is behaviour, not preference.

Also pinned: an answer from the first provider short-circuits the chain with no
output at all, a raise in every provider returns `[]` instead of escaping, an
empty result keeps the cached rows and does **not** overwrite the news table,
`calendar_available()` is fail-closed before any answer and after
`2 × FETCH_INTERVAL_MIN`, and `test_the_news_timer_is_faster_than_the_fetch_interval`
records the relationship the gate depends on (source-level read of
`NEWS_REFRESH_MS` in `gui.py`).

## `test_runtime.py` — one collection pass

    python tests/test_runtime.py   # 14 checks

The pass runs unattended for days, so the suite is mostly about failure: an
injected sync that raises, an alert check that raises, a thin archive, a
per-symbol fetch error. Each must land in `report["errors"]` while the other
steps still run, and the connection the caller passed must still be open.
`alert_csv` is injected so a test never reads the operator's real
`logs/alerts.csv`. `format_line` is checked as one line with named errors, and
`main`'s exit code is checked against the report — a scheduled task that
always exits 0 is indistinguishable from one that never ran.

## `test_tray.py` — the resident shell

    python tests/test_tray.py      # 13 checks

`QT_QPA_PLATFORM=offscreen`, a temp state file and a stubbed `runtime.collect`.
The worker thread is drained with `processEvents()` under a deadline, so the
signal has to arrive through the event loop for the check to pass — that is the
evidence the Qt wiring works, not that the code compiles. Covered: pause
surviving a restart, one pass at a time under a double click, a failing pass
leaving the timer running, only a new bar or an error making a notification,
that `--no-alerts` reaches `runtime.collect` (the first version of the worker
read the tray's own flag only for the menu and the state file, so the
suppressed pass still messaged Telegram — the check fails with
`[{'alerts': True}]` when the forwarding is removed), and two source-level
guards — `headless_loop` calls the same `runtime.collect` with the same flag,
and nothing in the tray imports the broker/execution path.
