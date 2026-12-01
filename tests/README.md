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
