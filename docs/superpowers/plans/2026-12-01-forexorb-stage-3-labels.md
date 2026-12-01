# Stage 3 — Triple-Barrier Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `labels/` — the answer key that says, for any bar and any side, whether a trade opened there actually made money after costs — so Stage 4's harness has something honest to score features against.

**Architecture:** A pure-function layer over the OHLC frame contract, sitting between `features/` and `harness/` (ARCHITECTURE.md §5). `label_at` resolves one candidate (target / stop / time barrier, costs applied *inside* the label); `label_frame` walks a whole series into numpy arrays aligned with the input; `forward_returns` provides the secondary cost-free labels. The label engine does not own a fill model or a true-range calculation — it imports the live system's (`ledger.entry_price`, `ledger.exit_price`, `ledger.atr`, `ledger.ROUND_TRIP_USD`) so the research answer key and the bot's money mean the same thing. Labels are derived data: nothing is persisted.

**Tech Stack:** Python 3.11.9 (pyenv-win), numpy, pandas, stdlib `sqlite3` via `store`. **No new dependencies.** Tests are standalone scripts (`[PASS]/[FAIL]` + `N/M passed`), because pytest is not installed in this environment.

**Spec:** `ARCHITECTURE.md` — §8 (the label definition, verbatim), §5 (layering), §12 item 3 ("`labels/triple_barrier.py` against existing 1h data"), §13 (the lookahead and staleness rows the tests here implement).

## Global Constraints

- No new packages. Everything this plan uses is already installed: numpy, pandas, sqlite3.
- Cost constants come from `ledger` only: `HALF_SPREAD = 0.28`, `SLIPPAGE = 0.15`, `ROUND_TRIP_USD = 0.71`. **Never re-declare them in `labels/`** — the whole point of §3's measured baseline is that one fill model exists.
- True range comes from `ledger.atr` only. A second TR implementation is how two "ATRs" start disagreeing.
- A price unit is `config.tick_usd(symbol)`, never the word "pip". Labels are reported in **USD**; the bps conversion needs the bar's price and belongs to the harness/report, not here (ARCHITECTURE.md §3: "convert with the price at the bar, not a constant").
- The frame contract is fixed: tz-aware UTC index named `time`, columns `Open`/`High`/`Low`/`Close` (`bars.py:7-8`). Read it with `patterns.as_arrays(frame)`, which returns `(o, h, l, c)`.
- Detectors and labels are causal by construction: the value computed at index `i` may read bars `<= i` for the *decision* and `> i` only for the *answer*. Anything else is lookahead, and §3 lists it as the top cause of false findings.
- No persistence. Labels are recomputed from `bars` in seconds; a stored copy is a second source of truth that goes stale against the cost model. `meta["cost_version"]` (from `ledger.cost_model_version()`) is stamped on every result so a *later* artifact can be validated.
- Run everything from the repo root (`C:\Users\USER\Forex-orb`). `config.LOG_DIR` is the relative path `"logs"`, so a probe run from elsewhere reads a different (empty) database.
- Multi-line `python -c` breaks under pyenv-win on Git Bash (`IndentationError: ... || goto :error`). Put scratch probes in `logs/_*.py` (gitignored) and delete them afterwards.
- Never print or read `.env` values. Nothing in this plan needs them.
- Commit after every task with the message given in that task's last step. Do not push — the user pushes when they ask.
- Existing suites must stay green after every task: `python tests/test_labels.py`, `tests/test_archive.py`, `tests/test_config.py`, `tests/test_units.py`, `tests/test_schedule.py`, `tests/test_bars_symbol.py`.

## File Structure

| Path | Action | Responsibility |
| --- | --- | --- |
| `ledger.py` | modify (`:269`, `:275`, `:294`, and the 5 call sites at `:321`, `:507`, `:515`, `:528`, `:550`) | Promote the three helpers the labels need from private to public: `entry_price`, `exit_price`, `atr`. One fill model, one true range, now importable without reaching into a module's underscore internals. |
| `labels/__init__.py` | create | Package marker. Deliberately imports nothing, so `import labels` stays as cheap as the GUI-thread rule in `config.py` demands. |
| `labels/triple_barrier.py` | create | §8's answer key: `label_at` (one candidate), `label_frame` (a whole series, aligned arrays), `summarize` (class distribution sanity), `forward_returns` (secondary labels), `main` (CLI over stored bars). |
| `tests/test_labels.py` | create | Standalone suite for all four, plus the causality guards for the promoted `ledger` helpers. |
| `tests/README.md` | modify | Record the new suite, and move the "pin the fixtures" task from this stage to Stage 4 where the scoring harness lives. |

**Naming decided here so every task agrees:** sides are the strings `"LONG"` / `"SHORT"` (the values `ledger.entry_price` already branches on); reasons are `"tp"`, `"sl"`, `"time"` for resolved labels and `"no_atr"`, `"short"` for bars that cannot be resolved; the unresolved reason string for a resolved bar is `""`.

---

### Task 1: Promote the shared fill and ATR helpers in `ledger.py`

**Files:**
- Modify: `ledger.py:269` (`_entry_price` → `entry_price`), `:275` (`_exit_price` → `exit_price`), `:294` (`_atr` → `atr`), call sites `:321`, `:507`, `:515`, `:528`, `:550`
- Create: `tests/test_labels.py` (skeleton + the causality tests for `atr`)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `ledger.atr(h, l, c, i, period=ledger.ATR_PERIOD) -> float | None`, `ledger.entry_price(open_px, direction) -> float`, `ledger.exit_price(raw_px, direction) -> float`. Behaviour is unchanged; only visibility is.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_labels.py`. The header mirrors `tests/test_archive.py` (root on `sys.path`, same runner at the bottom). The four `atr` tests below are the lookahead guard for the helper the labels depend on:

```python
"""Triple-barrier labels (Stage 3).

Pure arithmetic over synthetic frames: no network, no live database, no
shared state. The one test that reads stored bars is the CLI smoke check in
test_cli_reports_the_class_distribution, and it degrades to a skip when the
archive is empty rather than failing on a machine that has never seeded.
"""

import os
import sys
import math
from datetime import datetime, timezone

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import ledger  # noqa: E402
import patterns  # noqa: E402
from labels import triple_barrier as tb  # noqa: E402


def _flat(n, level=4000.0, rng=10.0, o=None, c=None):
    """Arrays of `n` bars with a constant true range of exactly `rng`.

    High is level+rng/2, low is level-rng/2, open and close sit on level, so
    every bar's TR is max(rng, rng/2, rng/2) = rng and ATR(14) is `rng` from
    bar 14 onward. Hand-computable expectations depend on this.
    """
    o = level if o is None else o
    c = level if c is None else c
    return (np.array([o] * n, dtype=float),
            np.array([level + rng / 2] * n, dtype=float),
            np.array([level - rng / 2] * n, dtype=float),
            np.array([c] * n, dtype=float))


def test_atr_is_none_before_the_period():
    o, h, l, c = _flat(20)
    assert ledger.atr(h, l, c, ledger.ATR_PERIOD - 1) is None
    assert abs(ledger.atr(h, l, c, ledger.ATR_PERIOD) - 10.0) < 1e-9


def test_atr_of_a_flat_range_is_that_range():
    o, h, l, c = _flat(40, level=4000.0, rng=10.0)
    assert abs(ledger.atr(h, l, c, 30) - 10.0) < 1e-9


def test_atr_reads_no_bar_after_i():
    """The causality proof: appending a violent bar must not move an earlier
    ATR. This is ARCHITECTURE.md §13's lookahead test in its smallest form -
    f.compute(series[:i+1]) == f.compute(series)[i] - and it is the property
    that lets the same function run live and over history."""
    o, h, l, c = _flat(40)
    before = ledger.atr(h, l, c, 30)
    h_wide = np.append(h, 9000.0)
    l_wide = np.append(l, 1000.0)
    c_wide = np.append(c, 5000.0)
    assert ledger.atr(h_wide, l_wide, c_wide, 30) == before


def test_stop_level_still_uses_the_shared_atr():
    """The rename must not change the live path: ledger's own ATR stop is
    entry_px - ATR_MULT * atr, computed up to the signal bar."""
    o, h, l, c = _flat(40)
    i = 30
    stop = ledger._stop_level(ledger.STOP_ATR, None, "LONG", 4000.0,
                              o, h, l, c, i)
    assert abs(stop - (4000.0 - ledger.ATR_MULT * ledger.atr(h, l, c, i))) < 1e-9


def test_entry_and_exit_prices_are_the_live_fills():
    """Public names, unchanged arithmetic: entry worsens by half-spread plus
    slippage, exit worsens by half-spread, on the correct side."""
    cost = ledger.HALF_SPREAD + ledger.SLIPPAGE
    assert abs(ledger.entry_price(4000.0, "LONG") - (4000.0 + cost)) < 1e-12
    assert abs(ledger.entry_price(4000.0, "SHORT") - (4000.0 - cost)) < 1e-12
    assert abs(ledger.exit_price(4010.0, "LONG")
               - (4010.0 - ledger.HALF_SPREAD)) < 1e-12
    assert abs(ledger.exit_price(3990.0, "SHORT")
               - (3990.0 + ledger.HALF_SPREAD)) < 1e-12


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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python tests/test_labels.py`
Expected: `ModuleNotFoundError: No module named 'labels'` — the import at the top kills the whole suite before any assertion runs. That is the red state; do not "fix" it by moving the import.

- [ ] **Step 3: Rename the helpers and update every call site**

In `ledger.py`, rename the three definitions, keeping each docstring exactly as written (they carry the reasoning, not just the contract):

- `:269` `def _entry_price(open_px, direction):` → `def entry_price(open_px, direction):`
- `:275` `def _exit_price(raw_px, direction):` → `def exit_price(raw_px, direction):`
- `:294` `def _atr(h, l, c, i, period=ATR_PERIOD):` → `def atr(h, l, c, i, period=ATR_PERIOD):`

Update the five internal call sites — `:321` (`atr = _atr(h, l, c, i)` → `atr = atr(h, l, c, i)`; if that reads as shadowing inside `_stop_level`, name the local `atr_val` and use it in the two lines below), `:507`, `:515`, `:550` (`_exit_price(...)` → `exit_price(...)`), `:528` (`_entry_price(...)` → `entry_price(...)`).

Then prove no underscore references survive:

Run: `grep -rn "_entry_price\|_exit_price\|_atr(" *.py tests/*.py`
Expected: no output. (A lingering `_atr(` would also match `bar_atr(`-style names — read the lines, don't trust the count.)

- [ ] **Step 4: Create the package marker**

`labels/__init__.py`:

```python
"""Answer keys: given bars, what would have happened.

Nothing is imported here on purpose. `labels.triple_barrier` is the module
that does work; the package stays side-effect-free so importing it is as
cheap as importing `config` (see the GUI-thread rule in config.py).
"""
```

- [ ] **Step 5: Create the module with only what Task 1 needs**

`labels/triple_barrier.py` — docstring, imports and the constants. Later tasks add functions to this file:

```python
"""Triple-barrier labels (ARCHITECTURE.md §8).

For a candidate decision at bar `i` and a side, the label answers the only
question that matters: if the live engine had taken this trade, would it have
finished green? Entry is the next bar's open, and the first of a volatility
target, a volatility stop, or a time barrier ends the trade.

Costs are inside the label, not subtracted later. That is the difference
between this file and `backtest.outcome`, which reports the raw forward move:
a label that ignores the round trip grades the strategy on a game where the
house does not take a cut, and §3 measured that cut at 0.71 USD against a
~1.00 USD honest edge. So a barrier touch worth 0.40 USD is labelled a loss
here, on purpose.

The label engine owns no market assumptions. The fill comes from
`ledger.entry_price` / `ledger.exit_price`, the volatility from
`ledger.atr`, and the unit from the same constants the live ledger writes, so
a research verdict and a P&L statement cannot drift apart by definition.

    from labels import triple_barrier as tb
    lab = tb.label_frame(frame, "LONG", k=1.0, horizon=24)

Nothing here does I/O except `main()`.
"""

import numpy as np

import ledger
import patterns

K_DEFAULT = 1.0
HORIZON_DEFAULT = 24
# The default pair mirrors the live engine's own volatility knobs
# (ledger.ATR_MULT, ledger.MAX_HOLD_BARS) so the first answer key asks a
# question the bot is already shaped to answer. Stage 6 sweeps k and horizon
# on the OOS segment; a value chosen here would be a guess wearing a number.
STOP_MULT = 1.0

SIDE_LONG = "LONG"
SIDE_SHORT = "SHORT"
SIDES = (SIDE_LONG, SIDE_SHORT)

REASON_TP = "tp"
REASON_SL = "sl"
REASON_TIME = "time"
REASON_NO_ATR = "no_atr"     # bar i is inside the ATR warmup
REASON_SHORT = "short"       # the horizon runs past the end of the data
REASONS_RESOLVED = (REASON_TP, REASON_SL, REASON_TIME)
REASONS_UNRESOLVED = (REASON_NO_ATR, REASON_SHORT)
```

- [ ] **Step 6: Run the suite**

Run: `python tests/test_labels.py`
Expected: `5/5 passed`

Run: `python tests/test_units.py` and `python tests/test_archive.py`
Expected: unchanged counts, all green — this proves the rename didn't break the ledger or archive paths.

- [ ] **Step 7: Commit**

```bash
git add ledger.py labels/__init__.py labels/triple_barrier.py tests/test_labels.py
git commit -m "refactor(ledger): publish the fill and ATR helpers labels need

Stage 3's triple-barrier labels must reuse the live fill model rather than
re-declare it; importing underscore names across packages is not reuse.
Behaviour unchanged."
```

---

### Task 2: Resolve one candidate — `label_at`

**Files:**
- Modify: `labels/triple_barrier.py` (append after the constants)
- Test: `tests/test_labels.py` (append)

**Interfaces:**
- Consumes: `ledger.atr`, `ledger.entry_price`, `ledger.exit_price`, `ledger.ROUND_TRIP_USD` (Task 1).
- Produces: `label_at(o, h, l, c, i, side, *, k=K_DEFAULT, horizon=HORIZON_DEFAULT) -> dict`. On success the dict has `ok=True` and keys `i, side, reason, label, ambiguous, atr, entry_i, exit_i, entry_px, exit_px, gross, net, bars_held`. On failure: `ok=False` and keys `i, side, reason` where reason is `"no_atr"` or `"short"`. `label` is `+1 / -1 / 0` — the sign of **net**, never of the raw move.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_labels.py`. All of these use `i = 20` on a 60-bar flat
series, so ATR is exactly 10.0 and, for a LONG with the defaults,
`entry_px = 4000 + 0.28 + 0.15 = 4000.43`, `tp = 4000.43 + 10.0 = 4010.43`,
`sl = 4000.43 - 10.0 = 3990.43`. Because the barriers hang off the *fill* and
both fills carry a half-spread, a target touch nets exactly
`k*ATR - HALF_SPREAD` (9.72) and a stop out nets
`-(STOP_MULT*ATR + HALF_SPREAD)` (-10.28) - the slippage and the entry
half-spread cancel against the exit half-spread.

```python
def _arrays(n=60, **kw):
    return _flat(n, **kw)


def test_flat_market_is_a_loss_because_costs_are_inside_the_label():
    """The single most important property in this file. Nothing moved, so the
    trade returns exactly the round trip to the spread and slippage. A label
    that reads this as a scratch (-0 rather than -1) is what made the old
    system look better than it was."""
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["ok"] is True
    assert res["reason"] == "time"
    assert res["label"] == -1
    assert abs(res["net"] + ledger.ROUND_TRIP_USD) < 1e-9
    assert res["exit_i"] == 20 + tb.HORIZON_DEFAULT
    assert res["bars_held"] == tb.HORIZON_DEFAULT - 1


def test_entry_is_the_next_bar_open():
    """Bar i is the decision; the fill is bar i+1's open. Anchoring barriers
    at the open rather than the close of the signal bar is the difference
    between a trade you could have taken and a chart you admire."""
    o, h, l, c = _arrays()
    o = o.copy()
    o[21] = 4100.0
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert abs(res["entry_px"] - (4100.0 + ledger.HALF_SPREAD + ledger.SLIPPAGE)) < 1e-9
    assert res["entry_i"] == 21


def test_target_hit_first_is_a_win():
    o, h, l, c = _arrays()
    h = h.copy()
    h[22] = 4050.0                      # clears tp = 4010.43
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "tp"
    assert res["label"] == 1
    assert res["exit_i"] == 22
    assert abs(res["net"] - (tb.K_DEFAULT * 10.0 - ledger.HALF_SPREAD)) < 1e-9


def test_stop_hit_first_is_a_loss():
    o, h, l, c = _arrays()
    l = l.copy()
    l[23] = 3950.0                      # clears sl = 3990.43
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "sl"
    assert res["label"] == -1
    assert res["exit_i"] == 23
    assert abs(res["net"] + (tb.STOP_MULT * 10.0 + ledger.HALF_SPREAD)) < 1e-9


def test_one_bar_touching_both_levels_is_scored_as_the_stop():
    """Order inside a bar is unobservable. Assuming the good fill would
    inflate every label in exactly the direction a researcher wants, so the
    pessimistic branch is the default and the count stays visible."""
    o, h, l, c = _arrays()
    h = h.copy(); l = l.copy()
    h[22] = 4050.0
    l[22] = 3950.0
    res = tb.label_at(o, h, l, c, 20, "LONG")
    assert res["reason"] == "sl"
    assert res["ambiguous"] is True
    assert res["label"] == -1
    assert abs(res["net"] + (tb.STOP_MULT * 10.0 + ledger.HALF_SPREAD)) < 1e-9


def test_short_mirrors_the_barriers():
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, 20, "SHORT")
    assert abs(res["entry_px"] - (4000.0 - ledger.HALF_SPREAD - ledger.SLIPPAGE)) < 1e-9
    assert res["reason"] == "time"
    assert abs(res["net"] + ledger.ROUND_TRIP_USD) < 1e-9

    l = l.copy()
    l[22] = 3950.0                      # clears the short target 3990.43 - 10
    res = tb.label_at(o, h, l, c, 20, "SHORT")
    assert res["reason"] == "tp"
    assert res["label"] == 1


def test_touch_of_a_target_too_small_to_cover_costs_is_not_a_win():
    """label is the sign of NET, so a target inside the spread is a loss."""
    o, h, l, c = _arrays()
    h = h.copy()
    h[22] = 4005.0                      # k=0.02 -> tp = 4000.63, touched
    res = tb.label_at(o, h, l, c, 20, "LONG", k=0.02)
    assert res["reason"] == "tp"
    assert res["label"] == -1
    assert res["net"] < 0


def test_exactly_break_even_is_neither_a_win_nor_a_loss():
    """The sign rule has three branches, and the zero one matters: a trade
    that returns precisely the costs is not evidence of anything."""
    res = tb._finish(i=0, side="LONG", entry_i=1, entry_px=0.0, o=[0.0, 0.0],
                     exit_i=2, raw=ledger.ROUND_TRIP_USD, reason="tp",
                     ambiguous=False, atr=1.0)
    assert res["label"] == 0
    assert res["net"] == 0.0


def test_no_label_inside_the_atr_warmup():
    o, h, l, c = _arrays()
    res = tb.label_at(o, h, l, c, ledger.ATR_PERIOD - 1, "LONG")
    assert res["ok"] is False
    assert res["reason"] == "no_atr"


def test_no_label_when_the_horizon_runs_past_the_data():
    """A candidate whose outcome is not yet knowable must not be labelled
    neutral. Stage 4's walk-forward splits depend on `ok=False` being the only
    honest answer for a trailing window."""
    o, h, l, c = _arrays(n=30)
    res = tb.label_at(o, h, l, c, 20, "LONG", horizon=24)
    assert res["ok"] is False
    assert res["reason"] == "short"


def test_net_is_always_gross_minus_the_round_trip():
    for side in ("LONG", "SHORT"):
        for k in (0.02, 1.0, 2.5):
            o, h, l, c = _arrays()
            res = tb.label_at(o, h, l, c, 20, side, k=k)
            assert res["ok"] is True
            assert abs(res["net"] - (res["gross"] - ledger.ROUND_TRIP_USD)) < 1e-9, (side, k)


def test_unknown_side_raises():
    """"BUY" silently read as SHORT would flip every label in the file."""
    o, h, l, c = _arrays()
    try:
        tb.label_at(o, h, l, c, 20, "BUY")
    except ValueError:
        return
    raise AssertionError("expected ValueError for an unrecognised side")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python tests/test_labels.py`
Expected: every new test fails with `AttributeError: module 'labels.triple_barrier' has no attribute 'label_at'`; the 5 Task-1 tests still pass (`5/17 passed`).

- [ ] **Step 3: Write `label_at` and `_finish`**

Append to `labels/triple_barrier.py`:

```python
def _finish(*, i, side, entry_i, entry_px, o, exit_i, raw, reason,
            ambiguous, atr):
    """Assemble a resolved label.

    `raw` is the untouched price the barrier was printed at (a barrier level
    that was touched, or the closing bar's close for a time exit). Both fills
    come from ledger so the cost arithmetic lives in one place; `gross` is the
    same trade with the costs taken back out, which is what the old
    backtester reported and what the report in Stage 7 shows side by side.
    """
    exit_px = ledger.exit_price(raw, side)
    open_px = float(o[entry_i])
    gross = (raw - open_px) if side == SIDE_LONG else (open_px - raw)
    net = gross - ledger.ROUND_TRIP_USD
    return {
        "ok": True,
        "i": i,
        "side": side,
        "reason": reason,
        "label": 1 if net > 0 else (-1 if net < 0 else 0),
        "ambiguous": ambiguous,
        "atr": atr,
        "entry_i": entry_i,
        "exit_i": exit_i,
        "entry_px": entry_px,
        "exit_px": exit_px,
        "gross": gross,
        "net": net,
        "bars_held": exit_i - entry_i,
    }


def label_at(o, h, l, c, i, side, *, k=K_DEFAULT, horizon=HORIZON_DEFAULT):
    """Label one candidate decision at bar `i` for `side`.

    Barriers are measured from the fill (`ledger.entry_price` of bar i+1's
    open), not from bar i's close, because that is the level the live engine
    is long or short at. With `stop_mult` fixed at 1.0 the stop here is the
    same level `ledger._stop_level` places under `STOP_ATR` at `ATR_MULT=1.0`,
    so the answer key invalidates a trade where the bot would.

    The position is observed on bars i+1 .. i+horizon inclusive: a barrier not
    touched in that window closes at bar i+horizon's close. That indexing
    matches `backtest.outcome`'s `c[i + step]`, so the time barrier and the
    secondary forward return at the same horizon describe the same closing
    bar. The maximum hold is therefore `horizon - 1` bars after the fill.
    """
    if side not in SIDES:
        raise ValueError(
            f"side must be one of {SIDES}, got {side!r}. A typo read as the "
            f"opposite side would silently invert every label.")
    n = len(c)
    if i + 1 >= n or i + horizon > n - 1:
        return {"ok": False, "i": i, "side": side, "reason": REASON_SHORT}
    atr = ledger.atr(h, l, c, i)
    if atr is None:
        return {"ok": False, "i": i, "side": side, "reason": REASON_NO_ATR}

    entry_i = i + 1
    entry_px = ledger.entry_price(float(o[entry_i]), side)
    if side == SIDE_LONG:
        tp = entry_px + k * atr
        sl = entry_px - STOP_MULT * atr
    else:
        tp = entry_px - k * atr
        sl = entry_px + STOP_MULT * atr

    for j in range(entry_i, i + horizon + 1):
        if side == SIDE_LONG:
            hit_tp = h[j] >= tp
            hit_sl = l[j] <= sl
        else:
            hit_tp = l[j] <= tp
            hit_sl = h[j] >= sl
        if hit_sl:
            # Covers both the clean stop and the same-bar double touch: the
            # loss branch wins either way, and `ambiguous` records that the
            # bar did not discriminate.
            return _finish(i=i, side=side, entry_i=entry_i, entry_px=entry_px,
                           o=o, exit_i=j, raw=sl, reason=REASON_SL,
                           ambiguous=bool(hit_tp), atr=atr)
        if hit_tp:
            return _finish(i=i, side=side, entry_i=entry_i, entry_px=entry_px,
                           o=o, exit_i=j, raw=tp, reason=REASON_TP,
                           ambiguous=False, atr=atr)

    return _finish(i=i, side=side, entry_i=entry_i, entry_px=entry_px, o=o,
                   exit_i=i + horizon, raw=float(c[i + horizon]),
                   reason=REASON_TIME, ambiguous=False, atr=atr)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python tests/test_labels.py`
Expected: `17/17 passed`

- [ ] **Step 5: Commit**

```bash
git add labels/triple_barrier.py tests/test_labels.py
git commit -m "feat(labels): resolve one triple-barrier candidate

Costs are applied inside the label, same-bar double touches resolve to the
stop, and a bar whose horizon has not elapsed yet reports ok=False rather
than a neutral label."
```

---

### Task 3: Walk a whole series — `label_frame` and `summarize`

**Files:**
- Modify: `labels/triple_barrier.py` (append)
- Test: `tests/test_labels.py` (append)

**Interfaces:**
- Consumes: `label_at` (Task 2), `patterns.as_arrays(frame)`.
- Produces: `label_frame(frame, side, *, k=K_DEFAULT, horizon=HORIZON_DEFAULT, symbol=None) -> dict` of arrays all of length `len(frame)` — `ok` (bool), `label` (int), `net` (float, NaN where unusable), `reason` (object array of str), `exit_i` (int, -1), `bars_held` (int, -1), `elapsed_h` (float, NaN) — plus a `meta` dict. `summarize(lab) -> dict` of counts and means for the sanity check.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_labels.py`. `math` is already imported at the top of the file; add the helper alongside `_flat`:

```python
def _frame(rows, start="2026-01-05 00:00", minutes=60):
    """A contract-valid frame from (o, h, l, c) tuples. `rows` may be
    shorter than the label horizon, which is how the tail tests work."""
    idx = pd.date_range(start, periods=len(rows), freq=f"{minutes}min",
                        tz="UTC")
    return pd.DataFrame({"Open": [r[0] for r in rows],
                         "High": [r[1] for r in rows],
                         "Low": [r[2] for r in rows],
                         "Close": [r[3] for r in rows]}, index=idx)


def _flat_rows(n, level=4000.0, rng=10.0):
    return [(level, level + rng / 2, level - rng / 2, level) for _ in range(n)]


def test_label_frame_arrays_match_the_input_length():
    lab = tb.label_frame(_frame(_flat_rows(50)), "LONG")
    for key in ("ok", "label", "net", "reason", "exit_i", "bars_held",
                "elapsed_h"):
        assert len(lab[key]) == 50, key


def test_label_frame_marks_the_unusable_bars_by_reason():
    """Warmup bars and the trailing horizon are both unusable, for different
    reasons, and neither is allowed to look like a neutral time exit."""
    frame = _frame(_flat_rows(40))
    lab = tb.label_frame(frame, "LONG", horizon=10)
    assert not lab["ok"][:ledger.ATR_PERIOD].any()
    assert set(lab["reason"][:ledger.ATR_PERIOD]) == {tb.REASON_NO_ATR}
    assert not lab["ok"][-10:].any()
    assert set(lab["reason"][-10:]) == {tb.REASON_SHORT}
    assert lab["ok"][ledger.ATR_PERIOD:-10].all()


def test_label_frame_matches_label_at():
    frame = _frame(_flat_rows(45))
    o, h, l, c = patterns.as_arrays(frame)
    lab = tb.label_frame(frame, "SHORT", k=1.5, horizon=12)
    for i in (ledger.ATR_PERIOD, 25, len(frame) - 13):
        res = tb.label_at(o, h, l, c, i, "SHORT", k=1.5, horizon=12)
        assert lab["label"][i] == res["label"], i
        assert lab["reason"][i] == res["reason"], i
        assert abs(lab["net"][i] - res["net"]) < 1e-12, i


def test_elapsed_hours_follow_the_clock_not_the_bar_count():
    """Gold does not trade on weekends. A label that holds one bar after the
    fill can sit open for days, and Stage 7's report has to be able to say so.
    This test exists because bar-count arithmetic is silent about it.

    Rows 0-15 are hourly from Mon 2026-01-05 00:00 to 15:00; rows 16-17 jump
    to Fri 2026-01-09 00:00 and 01:00. The signal at bar 14 fills at 15:00 and
    closes at the next-but-one row, so one bar held is 81 hours elapsed."""
    rows = _flat_rows(18)
    idx = pd.date_range("2026-01-05 00:00", periods=16, freq="h", tz="UTC")
    idx = idx.append(pd.DatetimeIndex(
        ["2026-01-09 00:00", "2026-01-09 01:00"], tz="UTC"))
    frame = pd.DataFrame({"Open": [r[0] for r in rows],
                          "High": [r[1] for r in rows],
                          "Low": [r[2] for r in rows],
                          "Close": [r[3] for r in rows]}, index=idx)
    lab = tb.label_frame(frame, "LONG", horizon=2)
    assert bool(lab["ok"][14]) is True
    assert lab["exit_i"][14] == 16
    assert lab["bars_held"][14] == 1
    assert abs(lab["elapsed_h"][14] - 81.0) < 1e-9
    assert abs(lab["elapsed_h"][15] - 1.0) < 1e-9    # an ordinary hourly hold


def test_meta_stamps_the_provenance():
    lab = tb.label_frame(_frame(_flat_rows(40)), "LONG", symbol="GC=F")
    assert lab["meta"]["cost_version"] == ledger.cost_model_version()
    assert lab["meta"]["symbol"] == "GC=F"
    assert lab["meta"]["k"] == tb.K_DEFAULT
    assert lab["meta"]["horizon"] == tb.HORIZON_DEFAULT


def test_summarize_accounts_for_every_bar():
    lab = tb.label_frame(_frame(_flat_rows(60)), "LONG")
    s = tb.summarize(lab)
    assert s["n_bars"] == 60
    assert s["n_usable"] + s["n_unusable"] == 60
    assert sum(v["n"] for v in s["by_reason"].values()) == s["n_usable"]
    assert s["unusable_by"][tb.REASON_NO_ATR] == ledger.ATR_PERIOD
    assert s["unusable_by"][tb.REASON_SHORT] == tb.HORIZON_DEFAULT
    # A flat series never leaves the range, so every resolved label is a
    # time-barrier loss of exactly the round trip.
    assert s["by_reason"]["time"]["n"] == s["n_usable"]
    assert abs(s["by_reason"]["time"]["mean_net"] + ledger.ROUND_TRIP_USD) < 1e-9
    assert s["ambiguous"] == 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python tests/test_labels.py`
Expected: 6 new failures with `AttributeError: ... no attribute 'label_frame'` (`17/23 passed`).

- [ ] **Step 3: Write `label_frame` and `summarize`**

Append to `labels/triple_barrier.py`:

```python
def label_frame(frame, side, *, k=K_DEFAULT, horizon=HORIZON_DEFAULT,
                symbol=None):
    """Label every bar in `frame` for one side, as arrays aligned to the rows.

    The arrays keep their length even where a label cannot be resolved, and
    `ok` says so per bar. A harness that filters on `ok` and a harness that
    does not produce different backtests, so the mask has to be returned
    rather than implied by shortening the output.

    `elapsed_h` is wall-clock hours between fill and exit, which is where the
    weekend hides: the barrier arithmetic is in bars, the cost of carrying a
    position across a closure is not.
    """
    o, h, l, c = patterns.as_arrays(frame)
    n = len(o)
    stamps = frame.index
    out = {
        "ok": np.zeros(n, dtype=bool),
        "label": np.zeros(n, dtype=int),
        "net": np.full(n, np.nan, dtype=float),
        "reason": np.array([""] * n, dtype=object),
        "exit_i": np.full(n, -1, dtype=int),
        "bars_held": np.full(n, -1, dtype=int),
        "elapsed_h": np.full(n, np.nan, dtype=float),
        "ambiguous": np.zeros(n, dtype=bool),
    }
    for i in range(n):
        res = label_at(o, h, l, c, i, side, k=k, horizon=horizon)
        out["reason"][i] = res["reason"]
        if not res["ok"]:
            continue
        out["ok"][i] = True
        out["label"][i] = res["label"]
        out["net"][i] = res["net"]
        out["exit_i"][i] = res["exit_i"]
        out["bars_held"][i] = res["bars_held"]
        out["ambiguous"][i] = res["ambiguous"]
        out["elapsed_h"][i] = (
            (stamps[res["exit_i"]] - stamps[res["entry_i"]]).total_seconds()
            / 3600.0)
    out["meta"] = {
        "side": side, "k": k, "horizon": horizon, "symbol": symbol,
        "cost_version": ledger.cost_model_version(), "n": n,
    }
    return out


def summarize(lab):
    """Class distribution and mean net per reason — the sanity check.

    This is not a performance claim. It answers "did the barrier parameters
    produce a degenerate answer key": a table that is 100% time exits says k
    is too wide for this volatility, and a `ambiguous` count near the tp count
    says the bars cannot resolve the question being asked.
    """
    ok = lab["ok"]
    reason = lab["reason"]
    by_reason = {}
    for name in REASONS_RESOLVED:
        mask = ok & (reason == name)
        count = int(mask.sum())
        by_reason[name] = {
            "n": count,
            "wins": int((mask & (lab["label"] > 0)).sum()),
            "losses": int((mask & (lab["label"] < 0)).sum()),
            "zeros": int((mask & (lab["label"] == 0)).sum()),
            "mean_net": (float(np.mean(lab["net"][mask])) if count else None),
        }
    usable = int(ok.sum())
    elapsed = lab["elapsed_h"][ok]
    return {
        "n_bars": int(len(ok)),
        "n_usable": usable,
        "n_unusable": int(len(ok)) - usable,
        "unusable_by": {name: int(((~ok) & (reason == name)).sum())
                        for name in REASONS_UNRESOLVED},
        "ambiguous": int(lab["ambiguous"].sum()),
        "p95_elapsed_h": (float(np.percentile(elapsed, 95))
                          if usable else None),
        "max_elapsed_h": (float(np.max(elapsed)) if usable else None),
        "by_reason": by_reason,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python tests/test_labels.py`
Expected: `23/23 passed`

- [ ] **Step 5: Commit**

```bash
git add labels/triple_barrier.py tests/test_labels.py
git commit -m "feat(labels): label a whole series with aligned arrays

Unusable bars keep their slot and name their reason (warmup vs unfinished
horizon) so a harness must mask deliberately instead of inheriting neutral
labels, and elapsed hours expose the weekend that bar counting hides."
```

---

### Task 4: Secondary labels — `forward_returns`

**Files:**
- Modify: `labels/triple_barrier.py` (append)
- Test: `tests/test_labels.py` (append)

**Interfaces:**
- Consumes: `patterns.as_arrays(frame)`, `backtest.base_rates(bars, horizons)`.
- Produces: `forward_returns(frame_or_close, horizons=(1, 4, 12, 24)) -> dict[int, np.ndarray]` — each array aligned to the input rows, `NaN` where `i + h` is past the end or the base close is not positive.

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_returns_are_exact_log_returns():
    c = [100.0, 110.0, 121.0, 100.0]
    out = tb.forward_returns(np.array(c), horizons=(1, 2))
    assert abs(out[1][0] - math.log(110.0 / 100.0)) < 1e-12
    assert abs(out[2][0] - math.log(121.0 / 100.0)) < 1e-12
    assert abs(out[1][2] - math.log(100.0 / 121.0)) < 1e-12


def test_forward_returns_align_to_the_signal_bar():
    """out[h][i] is what happens h bars *after* bar i. The tail has no
    answer, and it must read NaN rather than a stale or zero value."""
    out = tb.forward_returns(np.arange(1.0, 11.0), horizons=(3,))
    assert len(out[3]) == 10
    assert math.isnan(out[3][7]) and math.isnan(out[3][9])
    assert not math.isnan(out[3][6])
    assert abs(out[3][6] - math.log(10.0 / 7.0)) < 1e-12


def test_forward_returns_accept_a_frame():
    out = tb.forward_returns(_frame(_flat_rows(20)), horizons=(1,))
    assert len(out[1]) == 20
    assert abs(out[1][5]) < 1e-12          # flat closes -> zero log return


def test_forward_returns_tolerate_a_bad_row():
    """An archived close of 0 or less is corrupt data, not a domain error at
    2am. NaN propagates so the harness drops the bar instead of crashing or
    reporting -inf as a colossal loss."""
    out = tb.forward_returns(np.array([100.0, 0.0, 110.0, 120.0]),
                             horizons=(1, 2))
    assert math.isnan(out[1][0])          # the target close is corrupt
    assert math.isnan(out[1][1])          # the base close is corrupt
    assert math.isnan(out[2][1])
    assert abs(out[1][2] - math.log(120.0 / 110.0)) < 1e-12


def test_forward_returns_reproduce_the_existing_base_rate():
    """Guard against the drift ARCHITECTURE.md §3 was written about: two
    definitions of "did it go up" that quietly disagree. The sign of a log
    return over the same window backtest.base_rates counts must give that
    function's p_up exactly, on the same bars."""
    import backtest
    rows = []
    for i in range(120):
        mid = 4000.0 + 30.0 * math.sin(i / 5.0)
        rows.append((mid, mid + 2.0, mid - 2.0, mid))
    frame = _frame(rows)
    expected = backtest.base_rates(frame, [4])[4]
    r = tb.forward_returns(frame, horizons=(4,))[4]
    c = patterns.as_arrays(frame)[3]
    ups = total = 0
    for i in range(patterns.WARMUP, len(frame) - 4):
        total += 1
        if r[i] > 0:
            ups += 1
    assert total == expected["n"], (total, expected["n"])
    assert abs(ups / total - expected["p_up"]) < 1e-12
    assert 0.2 < expected["p_up"] < 0.8       # not a degenerate all-ups frame
    assert abs(math.log(c[13] / c[9]) - r[9]) < 1e-12
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python tests/test_labels.py`
Expected: 5 new failures with `AttributeError: ... 'forward_returns'` (`23/28 passed`).

- [ ] **Step 3: Write `forward_returns`**

Append to `labels/triple_barrier.py`:

```python
def forward_returns(closes, horizons=(1, 4, 12, 24)):
    """Cost-free forward log-returns at each horizon, aligned to the signal bar.

    The triple barrier answers "would this trade have been green after the
    spread", which is the right label for a signal. It is the wrong label for
    learning *directional magnitude*, because a binary outcome throws away how
    far price moved and the class balance is cost-dependent. So the harness
    gets both: these returns are the regression targets §8's secondary labels.

    `closes` is either the close array or a frame (contract columns). NaN
    marks a bar whose outcome is not knowable yet, and a bar whose base or
    target close is not a positive number - corrupt archived rows must read as
    "no answer", never as a huge loss.
    """
    if hasattr(closes, "columns"):
        c = patterns.as_arrays(closes)[3]
    else:
        c = np.asarray(closes, dtype=float)
    n = len(c)
    out = {}
    for step in horizons:
        arr = np.full(n, np.nan, dtype=float)
        if step < n:
            base = c[:n - step]
            nxt = c[step:]
            good = (base > 0) & (nxt > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = np.full(len(base), np.nan, dtype=float)
                np.log(nxt[good] / base[good], out=vals[good])
            arr[:n - step] = vals
        out[step] = arr
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python tests/test_labels.py`
Expected: `28/28 passed`

Run: `python tests/test_units.py`
Expected: unchanged, all green (this task asserts an equivalence with `backtest.base_rates` but changes no production code there).

- [ ] **Step 5: Commit**

```bash
git add labels/triple_barrier.py tests/test_labels.py
git commit -m "feat(labels): cost-free forward returns as secondary labels

Log returns at h=1,4,12,24 give the harness a magnitude target alongside the
binary barrier label; a test pins their sign to backtest.base_rates so the
repo keeps one definition of 'did it go up'."
```

---

### Task 5: Run the labels against the real 1h archive and report

This is ARCHITECTURE.md §12 item 3's deliverable: labels **against existing 1h data**. The numbers are the acceptance criteria — a code-complete labeler that produces a degenerate answer key is a finding, not a pass.

**Files:**
- Modify: `labels/triple_barrier.py` (append `main`)
- Test: `tests/test_labels.py` (append a CLI smoke check)
- Modify: `tests/README.md`

**Interfaces:**
- Consumes: `label_frame`, `summarize`, `backtest.load_bars(symbol, tf)` → `(frame, source)`, `config.yf_symbol`.
- Produces: `python -m labels.triple_barrier --symbol GC=F --tf 1h [--k 1.0] [--horizon 24] [--json FILE]`, printing one summary block per side.

- [ ] **Step 1: Write the failing test**

The CLI is the one part that reads the live database, so the check degrades to a skip when the archive is empty instead of failing on a machine that has never seeded:

```python
def test_cli_reports_the_class_distribution():
    """Runs main() against whatever is in logs/forex.db and checks the shape
    of the report, not its numbers - the numbers belong in the commit
    message, where a human can read them."""
    frame, source = None, None
    try:
        import backtest
        frame, source = backtest.load_bars("GC=F", "1h")
    except Exception:  # noqa: BLE001 - no feed, no DB, no pandas: not this test's job
        print("  [skip] cli: no bars reachable")
        return
    if frame is None or len(frame) < tb.HORIZON_DEFAULT + ledger.ATR_PERIOD + 5:
        print("  [skip] cli: archive too short to label")
        return
    lab = tb.label_frame(frame, "LONG")
    s = tb.summarize(lab)
    assert s["n_usable"] > 0
    assert s["n_usable"] + s["n_unusable"] == s["n_bars"]
    assert sum(v["n"] for v in s["by_reason"].values()) == s["n_usable"]
    assert lab["meta"]["cost_version"] == ledger.cost_model_version()
    assert source in ("sqlite", "network")
```

- [ ] **Step 2: Run the test to verify it fails or passes for the wrong reason**

Run: `python tests/test_labels.py`
Expected: the new test fails with `AttributeError: ... 'label_frame'` only if Task 3 was skipped; otherwise it passes as soon as the archive is reachable, and prints `[skip]` on a machine without one. Either outcome is acceptable going into Step 3 — the *commit* is what depends on Step 4's real output.

- [ ] **Step 3: Write `main`**

Append to `labels/triple_barrier.py`:

```python
def _print_summary(symbol, tf, frame, source, k, horizon):
    print(f"{symbol} {tf}: {len(frame)} bars from {source}")
    print(f"  k={k}  horizon={horizon}  "
          f"cost={ledger.ROUND_TRIP_USD:.2f} USD "
          f"(cost_version {ledger.cost_model_version()})")
    for side in SIDES:
        lab = label_frame(frame, side, k=k, horizon=horizon, symbol=symbol)
        s = summarize(lab)
        print(f"\n  {side}: usable {s['n_usable']}/{s['n_bars']} "
              f"(unusable {s['n_unusable']}: "
              + ", ".join(f"{r} {n}" for r, n in s["unusable_by"].items())
              + f")  ambiguous {s['ambiguous']}")
        for name in REASONS_RESOLVED:
            cell = s["by_reason"][name]
            mean = ("  n/a" if cell["mean_net"] is None
                    else f"{cell['mean_net']:+.2f} USD")
            print(f"    {name:5s} n={cell['n']:6d}  "
                  f"+{cell['wins']} / -{cell['losses']} / 0 {cell['zeros']}"
                  f"   mean net {mean}")
        if s["n_usable"]:
            print(f"    hold: median {int(np.median(lab['bars_held'][lab['ok']]))}"
                  f"  p95 elapsed {s['p95_elapsed_h']:.1f} h"
                  f"  max elapsed {s['max_elapsed_h']:.1f} h")


def main(argv=None):
    """Summarise the label distribution over stored bars.

    Reads through backtest.load_bars, which prefers SQLite and only reaches
    the network when the archive is empty; the symbol is resolved through
    config.yf_symbol because rows are filed under the feed that served them
    (XAUUSD's history lives under GC=F).
    """
    import argparse
    import json

    import config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default=config.DEFAULT_INSTRUMENT)
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--k", type=float, default=K_DEFAULT)
    ap.add_argument("--horizon", type=int, default=HORIZON_DEFAULT)
    ap.add_argument("--json", dest="json_path")
    args = ap.parse_args(argv)

    import backtest

    key = config.yf_symbol(args.symbol)
    frame, source = backtest.load_bars(key, args.tf)
    if frame is None or not len(frame):
        print(f"no bars for {key} {args.tf}; seed the archive first "
              f"(python -m marketdata.archive --all)")
        return 1

    _print_summary(key, args.tf, frame, source, args.k, args.horizon)

    if args.json_path:
        payload = {}
        for side in SIDES:
            lab = label_frame(frame, side, k=args.k, horizon=args.horizon,
                              symbol=key)
            payload[side] = {"meta": lab["meta"], "summary": summarize(lab)}
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        print(f"\nwrote {args.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Note for the implementer: the `--json` path writes wherever the user points it; it is not wired into `store.py` on purpose (labels are derived data, and a stored copy needs a migration and a cost-version invalidation that Stage 4's harness is the right place to design).

- [ ] **Step 4: Run it against the archive and read the output**

Run from the repo root:

```
python -m labels.triple_barrier --symbol GC=F --tf 1h
python -m labels.triple_barrier --symbol GC=F --tf 1h --k 1.5 --horizon 12
```

Read, before believing anything:

- **Usable fraction** must be high (only the 14-bar warmup and the 24-bar tail are unusable out of ~13,700 bars). If most bars read `no_atr`, the ATR import is broken, not the market.
- **Reason mix** is the real result. If one reason dominates above ~95%, the barrier geometry does not discriminate on 1h gold at those parameters and that is a finding to record, not a bug to tune away. Do **not** pick k/h to make the distribution look interesting — Stage 6 sweeps them on held-out data.
- **Long vs short class balance** should differ (gold's drift over the window makes §3's 54.6%-up unconditional base rate relevant). If they are identical, suspect a mirroring bug.
- **p95/max elapsed hours**: expect a max well above the bar-count horizon (weekends). If max elapsed equals the horizon exactly, `elapsed_h` is falling back to bar counting and the weekend test is lying.
- **Mean net per reason**: `time` should sit near `-0.71` USD-plus-whatever-drift; `tp` positive; `sl` negative. A `tp` row with a negative mean net means the target is inside the costs.

- [ ] **Step 5: Update `tests/README.md`**

Add the new suite to the top description and correct the stale pointer. Replace the sentence fragment "That is stage-3 work (the harness needs pinned fixtures anyway)" with:

```
That is Stage 4 work — the same task as pinning fixtures for the scoring
harness — and Stage 5 is expected to retire this suite with the RAG path.
Until then, compare a red `test_rag` run against the pre-archive DB before
reading it as a regression.
```

Append a section:

```markdown
## `test_labels.py` — the Stage 3 answer key

    python tests/test_labels.py

Pure arithmetic on synthetic frames, except
`test_cli_reports_the_class_distribution`, which reads whatever `GC=F` 1h
history `logs/forex.db` holds and prints `[skip]` when the archive is too
short to label. It checks the *shape* of the summary (counts add up, every
bar is accounted for, `cost_version` is stamped), never the market's
numbers, so a fresh seed cannot turn it red.
```

- [ ] **Step 6: Run the full suite set**

```
python tests/test_labels.py
python tests/test_archive.py
python tests/test_config.py
python tests/test_units.py
python tests/test_schedule.py
python tests/test_bars_symbol.py
```

Expected: `test_labels` at 29/29 (or 28 passed + 1 printed skip), every other suite at its previous count and green. `test_rag.py` is not part of this stage's gate — read [tests/README.md](../../tests/README.md) before interpreting a red run there.

- [ ] **Step 7: Commit**

Put the Step 4 numbers in the commit body — that is this stage's deliverable, and the message is where a future reader looks to learn what the answer key actually says. Example shape (replace with the real output):

```bash
git add labels/triple_barrier.py tests/test_labels.py tests/README.md
git commit -m "feat(labels): triple-barrier label CLI over the 1h archive

Measured on GC=F 1h (N bars, k=1.0, h=24): usable X/Y, ambiguous Z,
LONG tp/sl/time = a/b/c with mean nets +p/-q/-r USD, SHORT tp/sl/time =
d/e/f. p95 hold P hours, max M hours (weekend crossings).
Distribution note: <one sentence on what dominates and whether the barrier
geometry discriminates>."
```

---

## Deliberately not in this plan

- **Persisting labels.** Derived data, recomputed in seconds; a stored copy needs its own migration plus cost-version invalidation. If Stage 4 finds label computation is the bottleneck (measure before assuming: 13.7k bars × 2 sides), the fix is a cache with `cost_version` in the key, not a table.
- **Sweeping `k` and `horizon`.** §8's defaults mirror the live engine on purpose; choosing them from the same data a model is later trained on is the selection bias §3 lists as trap #4. Stage 6 owns the sweep, on the OOS segment.
- **Feature generation and the walk-forward split.** Stage 4 (`features/`, `harness/`). Labels are useless without them, which is the right order: the answer key exists before anything is allowed to be scored.
- **Peer symbols and other timeframes.** The CLI takes `--symbol`/`--tf`, so `--tf 15m` works today against the archive; nothing in Stage 3 needs it, and §7's 4h resampling is a Stage 4 concern.
- **Making `test_rag.py` hermetic.** Moved from the earlier stage-3 outline into Stage 4, where the fixture harness for scoring is built anyway. `tests/README.md` is corrected in Task 5 so the pointer isn't stale.

## Verification Summary

| Check | Command | Expected |
| --- | --- | --- |
| Label arithmetic | `python tests/test_labels.py` | `29/29 passed` (or 28 + 1 `[skip]`) |
| Costs are inside the label | `test_flat_market_is_a_loss_because_costs_are_inside_the_label` | net = `-0.71` USD, label `-1` |
| No lookahead in ATR | `test_atr_reads_no_bar_after_i` | appending a violent bar leaves the earlier ATR unchanged |
| One fill model | `grep -rn "HALF_SPREAD\|SLIPPAGE\|0.71" labels/` | no matches outside `ledger.` prefixed names |
| One definition of "went up" | `test_forward_returns_reproduce_the_existing_base_rate` | identical `n` and `p_up` to `backtest.base_rates` |
| Regression on existing code | the five other suites in Task 5 Step 6 | unchanged counts, all green |
| Real-data sanity | `python -m labels.triple_barrier --symbol GC=F --tf 1h` | readable class distribution, recorded in the commit message |
