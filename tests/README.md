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

