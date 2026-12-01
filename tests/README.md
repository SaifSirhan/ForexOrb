# tests/

Regression checks for the RAG layer. Run either way:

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
That is Stage 4 work — the same task as pinning fixtures for the scoring
harness — and Stage 5 is expected to retire this suite with the RAG path.
Until then, compare a red `test_rag` run against the pre-archive DB before
reading it as a regression.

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

