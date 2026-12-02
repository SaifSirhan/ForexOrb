# ForexOrb Architecture

**Status:** target architecture, approved 2026-12-01. Supersedes the Stage-0 model in
[README.md](README.md) and the single-path design in [config.py](config.py).
**No code in this document is implemented yet.** Implementation order is in §12.

---

## 1. What this system is for

Read gold market data headlessly, compute a feature matrix under strict point-in-time
discipline, fit and validate a model that estimates the probability that a trade taken
*now* is profitable after costs, and emit that as a ranked, evidence-backed signal.

### What it explicitly does not claim

- It does not **predict price**. No model here can, reliably. It estimates the
  probability that a specific setup clears a specific cost, on a specific instrument,
  within a horizon — with a confidence interval attached.
- It does not produce a directional edge until one survives §7. The measured
  expectation, stated before the work rather than after, is that **timing/volatility is
  learnable and direction is thin**. Both numbers in §3 support that.
- It does not place orders. Execution is a later layer behind a decision the harness
  makes, not one a human hard-codes.

---

## 2. Why it was rebuilt (measured, not felt)

The prior system looked "too safe". The guards were a real but secondary cause. Verified
against `logs/forex.db` on 2026-12-01:

| Cause | Evidence |
|---|---|
| Nothing was running | `bars` newest row **2026-10-08**, i.e. 54 days stale. yfinance returns current data (verified live to 2026-11-30), so the feed is fine and the **loop is absent**. [monitor.py:4](monitor.py#L4) states it: *"GUI-only: there is no daemon and nothing runs while the app is closed."* |
| No live signal ever existed | All **5,173** `signals` rows have `source='ledger'` with reasons like `ledger entry (opposite signal)`. The table is a **simulation by-product**, not a signal log. |
| The AI path never fired | 11 scans total → 10 unparseable `bias`, 1 `NEUTRAL`, **0 actionable LONG/SHORT**. [tests/README.md](tests/README.md) records the finding itself: DeepSeek returned identical `Bias:`/`Confidence:` with RAG off, RAG on, and a fake 99% base rate — *"RAG is decorative on this model."* |
| Signal ingestion 0% useful | `telegram_signals`: **86 rows, 86 `rejected`**. Queue tail is marketplace spam, not trade calls. |
| Guard #2 is a total block | [autotrade.py:42](autotrade.py#L42) requires confidence ≥ 4. Distribution across 5,173 signals: conf 4 = **78**, conf 5 = **1** (1.5%). In the 1h counted sample: **zero**. |
| Guard #3 refused on bookkeeping | 15m: *"stale cost model (1388 rows not at 68c08fae51df)"* — a missed `ledger.py --report`, not an edge failure. |
| Guard #3 refused on a hair | 1h: mean **+1.00/trade**, bootstrap 95% CI **[−0.06, +2.11]**, n=602. Straddles zero by 0.06. Unproven, not disproven. |
| Guard #1 blocked by auth | MT5 `initialize()` → `(-6, 'Terminal: Authorization failed')`. |
| Believed data feed does not exist | `FMP_API_KEY` / `BUSINESSQUANT_API_KEY`: **0 code references**, both probe 403. `FINNHUB_API_KEY`: calendar **403**, `quote?symbol=GC=F` returns all zeros. |
| Three disconnected decision paths | [forex_alert.py](forex_alert.py) — the live loop per [Procfile](Procfile) — **never imports** [engine.py](engine.py), despite engine's docstring claiming *"the live loop calls it"*. ORB alerter, pattern engine, and vision scan score the same market three different ways. |

### Known defect to resolve during migration

`config.py` and `ledger.py` disagree on the unit of a "point" by **10×**:
[config.py:58](config.py#L58) defines `PIP_SIZE_BY_PAIR = {"GC=F": 0.10}` ("1 point = 0.10 USD");
[ledger.py:62](ledger.py#L62) defines "1 pt = 0.01 USD". `range_pips` in the CSV and `pnl`
in the ledger are therefore not comparable. Fix: one canonical price-unit constant,
derived per instrument, referenced by both.

---

## 3. Measured baseline — the numbers this design must beat

Recorded so they never have to be re-derived. Sample: GC=F 1h, 13,721 bars,
2024-05-16 → 2026-10-08. Round-trip cost ≈ 0.71 USD ≈ **1.7 bps** (basis points quoted
against the ~$4,200 gold price of late 2026; convert with the price at the bar, not a
constant).

**Timing carries most of the information.** Mean bar range (high−low) by open hour, UTC:

| Hour | Avg range | Hour | Avg range |
|---|---|---|---|
| 13:00 / 14:00 | **65.1 bps** | 21:00 | 30.6 bps *(n=171, artifact — see below)* |
| 12:00 | 54.2 bps | 20:00 | 29.4 bps |
| 01:00 | 52.5 bps | 04:00 | **25.7 bps** |

A **2.5× spread** in movement from the clock alone: deterministic, model-free, and the
most reliable fact in the dataset.

**Candlestick patterns have no measurable directional edge.** `bullish_engulfing`, 1h,
horizon +12: **353/643 = 54.9%** wins against a unconditional baseline `p_up` of
**54.6%**. The apparent profitability of the existing system is gold's 2024–26 uptrend,
not pattern skill. Net of costs, the honest 1h figure is **+1.00 USD/trade (≈2.4 bps)**.

**Two traps that produced false confidence, both of which §7 exists to block:**

1. *Overlapping windows inflate significance.* Tuesday at +12h: +14.25 bps, win 58.7%,
   n=2,813, **t=7.70**. With a 12-bar overlapping horizon the effective independent
   sample is ~234, so the honest t is ~**2.2**. Every naive t-stat on k-bar forward
   returns is inflated by roughly √k.
2. *The best bucket is often the emptiest one.* The largest apparent edge (+22 bps) sits
   at 21:00 with n=171 versus ~595 for every other hour — the thin-liquidity daily
   rollover bar. Not a trade.

**Multiple-comparison check.** 29 buckets tested: 3 / 6 / 6 cleared p<0.05 at
horizons 1 / 4 / 12, against ~1.5 expected by pure chance. There is more signal than
noise — but not enough to select the winners and bank them.

---

## 4. Data sources — what actually works

| Source | State | Role here |
|---|---|---|
| **yfinance** | working, current | Primary OHLC for target + peers. Caps: 15m→60d, 1h→730d, 1D→max |
| **biquote** | working, keyless (67 US events verified) | **Primary** macro calendar (was fallback) |
| **MT5** | package 5.0.5430 present, `initialize()` fails auth | Optional deep intraday + execution, only after manual terminal login |
| Finnhub | calendar 403, GC=F quote returns zeros | Last-resort fallback only — asked when biquote returns nothing |
| FMP | all endpoints 403 "Legacy Endpoint" | **Deleted** — no subscription |
| BusinessQuant | 403, needs email+password absent from `.env` | **Deleted** |
| DeepSeek | working | Optional prose-explainer only. **Zero decision authority** |

Consequence: yfinance intraday depth is finite, so the **append-only archive (§6) is a
correctness requirement, not a convenience** — it is the only way 15m history grows past
60 days.

---

## 5. Layering

```
                  ┌────────────────────────────────────────────┐
   headless       │ daemon.py   APScheduler, fires on bar close │
                  └───────────────────┬────────────────────────┘
                                      │ one bar closed
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
  marketdata/                   features/                      model/
  archive  → SQLite bars   timing volatility momentum    score:  P(win), expected R
  context  → peers + macro macro cross_asset events           threshold = cost-derived
  store    → features table       │                             │
        └───────────────┬─────────┘                             │
                        ▼                                       │
                   labels/  ◄── triple-barrier, costs baked in   │
                        │                                       │
                        ▼                                       ▼
                  harness/  ══ the single source of truth ══  alert/
                  splits metrics correction overfit report   telegram
                      │
                      ▼
                 eval_results  →  ranked edge report
```

**The one invariant, carried forward from [engine.py:3](engine.py#L3):** one place
decides what a signal is. Here that is `harness/`. Live scoring loads the *fitted
artifact* the harness produced — it never re-implements the logic. If a second copy of
the decision appears, the report stops describing the live system.

---

## 6. `marketdata/` — the archive

Keeps the existing frame contract from [bars.py](bars.py) verbatim, because it is good
and everything downstream depends on it: tz-aware UTC `DatetimeIndex`, columns
`Open/High/Low/Close`, NaN closes dropped, sorted ascending.

**`archive.py`** — append-only monotonic growth.
- Reads `MAX(ts)` per (symbol, tf); requests only what is missing; upserts.
- Never lets two instruments share a series. [bars.py:244](bars.py#L244) already stores
  rows under the instrument that *supplied* them — spot XAUUSD and GC=F differ by a
  $5–15 basis and their bars do not align. **Preserved.**
- Retains [bars.py:113](bars.py#L113) `probe_broker_offset`: MT5 stamps bars in *server*
  time (UTC+2/+3, DST-shifting); measured, snapped to the nearest hour, not hardcoded.
- Gap policy: measured on 1h data, 95.5% of consecutive diffs are exactly 1h and the max
  is 80h (weekends). Gaps beyond the expected interval are legitimate, not errors — but
  features must never interpolate across one silently.

**`context.py`** — peers and macro into the *same* `bars` table under their own symbols:
`DX-Y.NYB`, `^TNX`, `SI=F`, `CL=F`, `^GSPC`, `^VIX`. Reuses the frame contract; adds no
new data shape.

**`events.py`** — kept as the calendar provider, with biquote asked first and
Finnhub kept as a fallback it should never need to reach. Retains the
`limit=1000` lesson from
[events.py:66](events.py#L66): biquote silently truncates to a 200-row page and dropped
NFP entirely.

**Staleness gate — the fix for the bug that made this project look dead.** If the newest
bar is older than 2× the expected interval, the run is marked `DEGRADED`: it emits **no
alerts** and says why. Alerting on 54-day-old data is worse than alerting on nothing.

---

## 7. `harness/` — the spine

Everything else is an input to this. A claim is only a result once it passes here.

| Module | Job | Why it is mandatory |
|---|---|---|
| `splits.py` | **Purged walk-forward with embargo.** Purge removes any training row whose label window overlaps a test row; embargo extends it by the longest feature lookback | Triple-barrier labels overlap by construction. Without purging, the model peeks at the answer §3 measured as t=7.70. Random K-fold is banned outright. |
| `metrics.py` | Hit rate, mean return/trade, profit factor, max drawdown — with **moving-block bootstrap / Newey-West** CIs | §3 trap 1. Naive t-stats on autocorrelated overlapping returns are fiction. |
| `correction.py` | **Benjamini-Hochberg FDR** across the whole candidate grid, plus a deflated-Sharpe / reality-check floor | §3 trap 3: 6-of-29 buckets cleared p<0.05 where 1.5 are expected. Uncorrected grid search *guarantees* false discoveries. |
| `overfit.py` | Nested CV; feature-count vs OOS degradation curve; **random-label placebo test** | The cheapest leak detector available: re-run the identical pipeline on shuffled labels. Any surviving "edge" is a bug in the pipeline, not a discovery. |
| `report.py` | One ranked edge report | See below |

`report.py` output per candidate, and this is the deliverable the whole design exists to
produce:

- univariate edge (mean net bps/trade, hit rate, n)
- **corrected** significance — BH-adjusted, non-overlapping sample size
- incremental OOS contribution *after* the §9 baseline ladder
- which horizon and regime it lives in
- **sample caveats printed inline**, never silently averaged away — the 21:00 rollover
  bucket and every n below a stated floor are named in the report, not hidden in a total

---

## 8. `labels/` — the answer key

"Predict the best time and signal" needs a fixed definition of being right. Primary
label: **triple-barrier**.

For a candidate at bar `i`: enter at bar `i+1` open, adjusted against the direction,
then whichever hits first —

1. profit target at `+k · ATR(14)`,
2. stop at `−1 · ATR(14)`,
3. time barrier at `h` bars → neutral,

yielding `+1 / −1 / 0`. One object encodes direction, entry timing, **and** exit —
which is what "best time and signal" actually means — and the ATR scaling adapts to the
2.5× volatility spread in §3 automatically instead of needing a fixed point target.

Costs are applied **inside the label** via the existing fill model
([ledger.py:64](ledger.py#L64) `HALF_SPREAD=0.28`, `SLIPPAGE=0.15`, next-bar-open fill),
so a label can never be paper-profitable and untradeable in fact. `cost_version`
([ledger.py:76](ledger.py#L76)) is retained: rows priced under an old cost model are
excluded from training, which is exactly the mechanism that correctly caught the 1,388
stale 15m rows.

Secondary labels: raw forward log-return at `h ∈ {1,4,12,24}` for the base-rate tables.

---

## 9. `model/` — baselines before complexity

Complexity must be earned, in this order. Each stage must beat the previous one
**out-of-sample** to survive; otherwise it is deleted:

```
0  do nothing                    → the bar every model must clear after costs
1  base-rate majority            → is direction even better than always-long?
2  best single timing rule       → from the report, e.g. trade only 12:00-15:00
3  LogisticRegression            → interpretable, linear
4  HistGradientBoostingClassifier→ interactions, if and only if it beats 2 and 3
```

Stage 2 is the honest anchor, and §3 says it is a *strong* opponent: hourly gold has
provable conditional structure and no proven directional skill. A model that cannot beat
"know when the market moves" has not found a tradeable edge, whatever its in-sample
accuracy says.

Requirements:

- **Calibration is mandatory, not optional.** Isotonic (or Platt) on out-of-sample
  folds. A raw gradient-boosting 0.62 has no meaning; sizing depends on it. Verified with
  a reliability diagram per fold.
- **Action threshold is derived from cost and payoff, never 0.5.** Trade only when
  implied expectancy exceeds the round-trip cost given the target/stop ratio.
- Every persisted prediction records `model_id`, feature-list version, training-window
  hash and `cost_version` — so an alert can always name *which* model spoke.

---

## 10. `daemon.py` — headless runtime (shipped as `runtime.py` + `tray.py`)

Replaces the GUI-only model. Uses APScheduler 3.11.3 (already installed and already used
by [forex_alert.py](forex_alert.py)).

On each bar close:
```
archive.append → staleness gate → features.build → labels.refresh
               → model.score → threshold check → alert.emit → row persisted
```

- The stale `--once` / `--loop` CLI shape in [forex_alert.py](forex_alert.py) is replaced
  by one entry point. The ORB check becomes **one more feature**, not a parallel oracle.
- [config.py](config.py) is rewritten: it is still literally Stage 0 — one instrument
  (`PAIRS = ["GC=F"]`, [config.py:5](config.py#L5)), one timeframe, one hardcoded 00–05
  window. Replaced by instrument and timeframe registries with per-instrument price units.
- Telegram stays as the outbound channel. [telegram_reader.py](telegram_reader.py) (0/86
  accepted) is **out of scope** for this redesign and stays parked until there is a real
  channel worth parsing.
- The GUI keeps its chart and history views; it stops being the thing that makes the
  system run at all.
  **Status (2026-12-01): GUI is viewer-only.** The AUTO-TRADE ON/OFF + STOP controls
  are gone from [gui.py](gui.py) — §11 retired the guard chain and the accepted
  §12 item 6 verdict is alert-only, so there is no execution path to arm
  ([autotrade.py](autotrade.py) stays on disk, unreferenced by the desk). The DeepSeek
  watch is relabelled BIAS WATCH and wires into nothing — bias flips post a chat
  bubble, commentary only. A new evidence panel ([desk_evidence.py](desk_evidence.py))
  sits under the controls: the report verdict from `logs/report.json` (one click
  builds it via `python -m harness.report`), archive staleness, the per-round-trip
  cost, and the alert-only mode line. Chart, alert table, chat, and the manual trade
  panel are unchanged.

**Status (2026-12-01): the runtime is `runtime.py` + `tray.py`, and it books a
forward paper log.** Three files, no APScheduler — the loop is a `QTimer` in the
tray and a `while True` in `--headless`, both calling the same Qt-free pass:

- [runtime.py](runtime.py) — one pass: `archive.sync_all` → `paper.tick` →
  `forex_alert.run_check` → `archive.staleness`, all on one clock. Every step is
  wrapped, so a dead feed lands in `report["errors"]` instead of stopping the
  archiver; `python -m runtime` exits non-zero when a pass had errors, which is
  what a Task Scheduler task needs to be distinguishable from one that never ran.
- [paper.py](paper.py) — §9 rung 1 and rung 2 booked forward into
  `paper_fills` ([store.py](store.py)), plus the ORB alert history as its own
  rung. `paper.tick` refits at most daily (`REFIT_MAX_AGE_H`), freezes the chosen
  rule + `cost_version` in `logs/paper_state.json`, and from that point books
  only bars printed **after** the refit: the pick is made on data it can never
  later be scored against. `python paper.py --status` prints each cell's n, hit
  rate, net/trade and `ledger.expectancy_verdict` — the same §9 gate, on live
  data, needing 30 resolved trades per side with both halves agreeing.
- [tray.py](tray.py) — the resident shell: tray icon, status line, Collect now,
  Pause (persisted, so it survives a restart), Open desk, Build report. No main
  window, alert-only, `--headless` for a console or a scheduled task, and
  `--no-alerts` for a pass that archives and books without touching Telegram.

Measured on the live archive at first run: 14,556 `GC=F` 1h bars, cost version
`68c08fae51df`. Rung 1 is negative after costs on both sides (LONG −1.477,
SHORT +0.126 USD/trade); the daily pick froze LONG `hour 19` (−0.016, n=621) and
SHORT `hour 7` (+1.233, n=625). Those are the in-sample winners the §7 placebo
called noise — the forward log is the only remaining way to answer them, and it
now accumulates with the desk closed.

---

## 11. Risk limits, replacing the five guards

The static [autotrade.py](autotrade.py) chain is retired. Its intent was right, its
implementation hand-picked thresholds that block everything. Replaced by limits derived
from the model's own output:

| Before | After |
|---|---|
| `confidence >= 4` (1.5% pass rate) | calibrated `P(win)` vs the cost-derived action threshold |
| ledger edge `n>=60`, CI>0, both halves | the §7 harness verdict for *that specific feature*, recomputed per run |
| hard 30-min event blackout | `events_features` as a learned input; the blackout survives only if it earns it |
| `2 × BASE_UNIT` daily loss | ATR-scaled per-trade risk, portfolio exposure cap, circuit breaker on realised drawdown |

The "demo account" check is the **one guard kept verbatim**: no live order while the
account is not `DEMO`, and the toggle disables itself on failure. [broker.py](broker.py)'s
own re-check is unchanged — this layer never bypasses it.

---

## 12. Migration order

This is **two plans, not one.** Stages 1–4 are the measurement foundation and end at a
usable answer on their own; stages 5–9 are the search and the model, and should not start
until the harness is known to reproduce §3. Do not attempt all nine in one pass.

1. Fix the unit contradiction (§2) and rewrite `config.py` registries. Nothing is
   measurable until the units agree.
2. `marketdata/archive.py` + staleness gate. **Start collecting immediately** — the
   archive is the long pole; history only accumulates with wall-clock time.
3. `labels/triple_barrier.py` against existing 1h data.
4. `harness/` — splits, metrics, correction, placebo. Validate it reproduces the §3
   numbers before trusting it with new ones.
5. `features/` — timing + volatility first (proven), then macro, then peers.
6. `report.py`. **Decision gate: only now, with evidence, choose alerts vs execution.**
   **Status (Stage 6, 2026-12-01): built.** Measured verdict on the pinned window —
   m=192 primary tests, BH 49 / floor 16 clears vs 9.6 expected, placebo verdict
   `noise` (spun labels reach 58 survivors vs 49 real), both ladders negative after
   costs → the evidence currently supports **do nothing** on both sides; the
   alerts-vs-execution call stays with the user, and Stage 7 waits for it.
7. `model/` baseline ladder.
8. `daemon.py`, then alerts.
9. Delete: vision/PNG capture, `rag.py` as grounding, FMP/BusinessQuant keys from
   `.env.example`, Finnhub calendar path.

---

## 13. Testing

| Test | Proves |
|---|---|
| **Lookahead**: `f.compute(df[:i+1]) == f.compute(df)[i]` for every feature, every `i` | Extends the discipline already stated in [patterns.py:5](patterns.py#L5) to all feature modules |
| **Point-in-time**: macro feature value at `t` unchanged when a later revision is injected | A CPI reference month is not knowable before release |
| **Purge correctness**: no label window in train overlaps the test block | §7 |
| **Placebo**: shuffled labels produce no surviving edge | §7 — fails loudly if the pipeline leaks |
| **Reproduction**: harness re-derives §3's 54.9%-vs-54.6% and CI `[−0.06,+2.11]` | The measurement spine agrees with the record |
| **Calibration**: reliability diagram within tolerance per fold | §9 |
| **Staleness**: a frozen archive yields `DEGRADED` and zero alerts | §6 — the bug that started this |
| **Golden report**: `report.py` output diffed against a fixture | Silent metric drift |
| **Forward booking**: a refit books nothing from the training prefix, the newest bar stays pending, a tercile cut raises instead of leaking quantiles | §10 — the forward sample cannot be re-litigated after the fact |
| **Pass resilience**: a dead feed, a failed alert or a thin archive is reported in `errors` and the rest of the pass still runs | §10 — unattended code may not die quietly |

Existing [tests/test_rag.py](tests/test_rag.py) retires with the RAG path. `scipy 1.17.1`
and `scikit-learn 1.9.1` are already installed — **no new dependencies required.**

---

## 14. Honest limits

- yfinance is a free, delayed, aggregate feed and GC=F is a **futures proxy for spot
  gold**, not the traded instrument. Anything that survives must be re-measured on MT5
  spot data before it justifies real money.
- Sample: ~13.7k hourly bars of **one bull market**. Timing seasonality measured here is
  robust; any directional result is conditional on that regime and will decay.
- Expected outcome, stated now so it cannot be rationalised later: a **modest edge
  concentrated in *when* to trade**, with *which way* near coin-flip unless macro
  features independently earn it. If the harness finds no directional edge after §7,
  that is the answer, and the correct build is a timing/volatility alert system.
- This is research tooling, not financial advice, and no stage of it makes that claim
  in an alert.
