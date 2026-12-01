# ForexOrb Stages 1–2: Units, Registries, Archive Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every price unit and timeframe in the project resolve from one registry, then build the append-only bar archive and the staleness gate that starts growing tradeable history immediately.

**Architecture:** `config.py` becomes a declarative registry of instruments (each owning its price unit) and timeframes (one entry per timeframe, replacing three drifting tables). A new `marketdata/` package appends bars to the existing SQLite `bars` table under the frame contract `bars.py` already guarantees, and refuses to alert when the archive is older than two intervals. Nothing in these stages computes an edge; they make edge computation *possible and honest*.

**Tech Stack:** Python 3.11.9, pandas, sqlite3, yfinance, APScheduler (already installed). **No new dependencies.**

**Spec:** [ARCHITECTURE.md](../../ARCHITECTURE.md) — this plan implements §12 stages 1 and 2. Read §2 (the unit defect), §3 (measured baseline), §4 (data-source reality), §6 (`marketdata/`), §13 (testing) before starting.

---

## Global Constraints

- Python 3.11.9 via pyenv-win. `pytest` is **not installed** and must not be added — tests run standalone: `python tests/test_x.py`. Match the runner style in [tests/test_rag.py](../../tests/test_rag.py) exactly (plain `test_*` functions raising `AssertionError`, `main()` printing `N/M passed`, `os._exit(1 if failed else 0)`).
- **Sweep exit codes lie.** When running several test files in one `&&` chain, the shell reports only the last file's status. Judge a run by every `N/M passed` line, not by the exit code.
- Database is `logs/forex.db`. `logs/` and `*.csv` are gitignored — **never commit data**. Current contents to preserve: GC=F `1h` 13,721 rows, `15m` 4,508, `1D` 128, `4h` 137, all newest at 2026-10-08.
- Never read, print, or grep `.env` values. Key *names* only.
- Frame contract, verbatim from [bars.py:5-9](../../bars.py): tz-aware UTC `DatetimeIndex`; columns `Open/High/Low/Close`; NaN closes dropped; sorted ascending. Every stage-2 function that returns a frame must satisfy it.
- A stored bar series must never mix instruments. Spot XAUUSD and GC=F differ by a $5–15 basis and their bars do not align ([bars.py:244](../../bars.py)). Preserve this.
- Commit message style follows `git log`: `stage1: ...`, `stage2: ...`.
- **Six modules read a legacy config constant at import time**: `chart.py:22`, `chat_panel.py:46`,
  `monitor.py:54`, `ledger.py:54`, `backtest.py:35` and `:203` all evaluate `config.PAIRS` /
  `config.PIP_SIZE_BY_PAIR` at module level. Deleting those names in the same edit that adds the
  registry makes the GUI unlaunchable until Tasks 2–3 land. Task 1 therefore **adds the registry and
  keeps the old names as transitional aliases derived from it**, and Task 3 deletes the aliases as its
  final, tested step. Every task must leave the tree importable and every suite green.
- **Do not** implement stages 3–9. No labels, no harness, no features, no daemon.

### The tick-grid fact (verified 2026-12-01, do not re-derive)

`tick_usd = 0.10` for GC=F is proven from 54,884 stored OHLC values: rounding each price to
whole cents and taking the GCD yields **10 cents**, identically on `1h`, `15m`, `4h` and `1D`.

But yfinance returns GC=F as **float32**, so raw values carry representation error
(`4141.7998046875` instead of `4141.80`, noise ≈ 0.00024 at this magnitude). A grid test written
as `abs(v - round(v/tick)*tick) < 1e-6` matches only **12,155 of 54,884** values and appears to
*falsify* the correct constant. Any tick validation must round to cents (or use tolerance
`≥ 1e-3`) before comparing. Task 1 encodes this in a test.

---

## File Structure

| File | Responsibility | Action |
| --- | --- | --- |
| `config.py` | The only place that knows which instruments exist, what a price unit means for each, and what each timeframe is called by each provider. Ships with a transitional alias block, deleted in Task 3 | Rewrite |
| `bars.py` | Fetch + normalise frames; owns no registry of its own any more | Modify |
| `chart.py` | GUI candle fetch and dropdown ordering only | Modify |
| `backtest.py` | Consume `config.tick_usd`, no unit fallback | Modify |
| `forex_alert.py` | Consume registry; delegate market hours to `marketdata.schedule` | Modify |
| `ledger.py` | Cost constants stated explicitly in USD; expose tick conversion | Modify |
| `rag.py` | Consume `config.tick_usd` | Modify |
| `store.py` | Add `bar_span()` | Modify |
| `monitor.py`, `chat_panel.py` | `config.PAIRS[0]` fallbacks → `config.DEFAULT_INSTRUMENT` | Modify |
| `marketdata/__init__.py` | Package marker | Create |
| `marketdata/schedule.py` | Market hours: the single copy of "is the market open / when should the newest bar be" | Create |
| `marketdata/archive.py` | Append-only bar growth, gap accounting, staleness gate | Create |
| `tests/test_config.py` | Units, registries, timeframe merge | Create |
| `tests/test_archive.py` | Sync, gap accounting, staleness — no network, no shared DB | Create |

---

## Task 0: Baseline the uncommitted system

Seventeen source files plus `ARCHITECTURE.md` and `tests/` are untracked, and `HEAD` is still
`acbd054`. Editing on top of an unbaselined tree makes it impossible to attribute a later failure
to this plan rather than to work in progress. This task changes no code.

**Commits need the user's go-ahead.** Task 0 is the only task that commits work the user did not ask
me to commit; Steps 3 and 4 must not run until they have approved baselining. If they would rather
keep the tree untracked, do Tasks 1–8 without any commit step and say so in the final report.

**Files:**
- Modify: `.gitignore`, `chat_panel.py`, `gui.py` (already modified in the working tree — commit as-is, do not re-edit)
- Delete: `test_send.py` (already deleted in the working tree)
- Create: nothing (this plan's own `docs/` tree is committed in Step 4)

**Interfaces:**
- Produces: a clean `git status` that every later commit step can diff against.

- [ ] **Step 1: Confirm the working tree matches this inventory**

Run: `git status --short`
Expected, exactly: ` M .gitignore`, ` M chat_panel.py`, ` M gui.py`, ` D test_send.py`, and 20 untracked
paths — `ARCHITECTURE.md`, `autotrade.py`, `backtest.py`, `bars.py`, `broker.py`, `docs/`, `engine.py`,
`events.py`, `ledger.py`, `monitor.py`, `mt5_probe.py`, `patterns.py`, `rag.py`, `signal_parser.py`,
`store.py`, `telegram_executor.py`, `telegram_reader.py`, `test_trade.py`, `tests/`, `trade_panel.py`.
If anything else appears, **stop and report the difference** rather than staging it. (`git ls-files
--others --exclude-standard` expands `docs/` and `tests/` into their 5 files; 21 total.)

- [ ] **Step 2: Confirm no data or secrets are staged-able**

Run: `git ls-files --others --exclude-standard`
Expected: source files and markdown only. No `.env`, no `logs/`, no `*.db`, no `*.csv`. If any appear, stop and report; do not add them.

- [ ] **Step 3: Commit the existing system as the baseline**

```bash
git add -u .gitignore chat_panel.py gui.py test_send.py
git add ARCHITECTURE.md autotrade.py backtest.py bars.py broker.py engine.py \
        events.py ledger.py monitor.py mt5_probe.py patterns.py rag.py \
        signal_parser.py store.py telegram_executor.py telegram_reader.py \
        test_trade.py tests trade_panel.py
git commit -m "$(cat <<'EOF'
stage1 baseline: commit the post-1e system before the units/archive rebuild

This is existing work, not this plan's output. Committing it first so every
stage-1/2 change is attributable to a diff rather than to an untracked tree.
EOF
)"
```

`git add -u` on `test_send.py` records the deletion; do not use `git rm --cached`, which would leave
the file tracked.

- [ ] **Step 4: Commit this plan**

```bash
git add docs/
git commit -m "docs: stages 1-2 implementation plan for the units and archive rebuild

Nine tasks with the tests and code inline. Committed separately from the
baseline so the plan itself is not mixed into the pre-existing work."
```

- [ ] **Step 5: Verify**

Run: `git status --short && git log --oneline -3`
Expected: empty status output; two new commits on top of `acbd054`.

---

## Task 1: Instrument and timeframe registry in `config.py`

`config.py` is still literally Stage 0: one instrument, one timeframe, hardcoded session hours,
and a `PIP_SIZE_BY_PAIR` whose meaning contradicts [ledger.py:62](../../ledger.py). This task makes
it the single source of truth. It adds no behaviour yet — Tasks 2–4 move consumers onto it.

**Files:**
- Modify: `config.py` (full rewrite; keep every constant other modules still read, so the package imports cleanly before Tasks 2–4 land)
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `INSTRUMENTS: dict[str, dict]` — keys are registry symbols; each value has `label`, `yf_symbol`, `tick_usd`, `role`
  - `TIMEFRAMES: dict[str, dict]` — keys `"1m" "5m" "15m" "30m" "1h" "4h" "1D"`; each value has `minutes`, `yf_interval`, `yf_period`, `max_period`, `mt5_name`
  - `TARGETS: list[str]`, `PEERS: list[str]`, `DEFAULT_INSTRUMENT: str`, `DEFAULT_TIMEFRAME: str`
  - `class UnknownInstrument(KeyError)`, `class UnknownTimeframe(KeyError)`
  - `def instrument(symbol: str) -> dict`
  - `def yf_symbol(symbol: str) -> str`
  - `def tick_usd(symbol: str) -> float` — raises `UnknownInstrument` when the unit was never established
  - `def price_decimals(symbol: str) -> int` — derived from `tick_usd`, never stored
  - `def tf_minutes(tf: str) -> int`
  - `def yf_args(tf: str) -> tuple[str, str]` — `(interval, period)` for a normal chart pull
  - `def yf_max_period(tf: str) -> str` — deepest lookback the provider allows
  - `def mt5_const_name(tf: str) -> str`
  - Transitional aliases derived from the registries, **deleted in Task 3**: `PAIRS`, `PAIR_LABELS`,
    `PRICE_DECIMALS`, `PIP_SIZE_BY_PAIR`, `DEFAULT_PIP_SIZE`, `TIMEFRAME`, `INTERVAL_MINUTES`,
    `HISTORY_PERIOD`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_config.py`:

```python
"""Regression tests for the config registries (Stage 1).

Runs two ways, deliberately, because pytest is not installed in this
project's virtualenv:

    python tests/test_config.py       # standalone runner, no pytest
    python -m pytest tests/           # if pytest is ever installed

Each check is a plain `test_*` function that raises AssertionError on
failure, so both runners see the same thing.
"""

import math
import os
import sqlite3
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import config  # noqa: E402

DB = os.path.join(_ROOT, "logs", "forex.db")


def _grid_cents(values):
    """GCD of every value expressed in whole cents.

    yfinance returns GC=F as float32, so raw prices carry ~0.0002 of
    representation error at the 4000 level. Rounding to cents first is what
    makes the grid measurable at all: a direct float comparison against
    0.10 matches only ~22% of stored values and would wrongly disprove the
    correct tick size.
    """
    g = 0
    for v in values:
        g = math.gcd(g, int(round(v * 100)))
        if g == 1:
            return 1
    return g


# -- price units -----------------------------------------------------------

def test_tick_usd_gc_is_a tenth():
    assert config.tick_usd("GC=F") == 0.10


def test_price_decimals_is_derived_not_declared():
    """0.10 tick -> 2 decimals, matching the old PRICE_DECIMALS entry."""
    assert config.price_decimals("GC=F") == 2
    assert config.price_decimals("XAUUSD") == 2


def test_price_decimals_formula_matches_forex_conventions():
    """The derivation reproduces every convention the project used by hand.

    The epsilon is subtracted, not added: -log10(0.10) is exactly 1.0 and
    ceil() of an exact integer must stay on that integer. Rounding error in
    log10 goes the other way (-log10(0.0001) can come back as 3.9999999),
    which is what the epsilon is there to absorb. Found by running it: with
    +1e-9 every derived count came out one digit too high.
    """
    for tick, want in ((0.10, 2), (0.01, 3), (0.001, 4), (0.0001, 5)):
        got = max(0, int(math.ceil(-math.log10(tick) - 1e-9)) + 1)
        assert got == want, (tick, got, want)


def test_unknown_instrument_has_no_silent_unit():
    """The bug this closes: a missed lookup fell through to 0.0001, a forex
    pipette, inflating every gold figure by ~1000x (see backtest.py:199)."""
    try:
        config.tick_usd("BTCUSD")
    except config.UnknownInstrument:
        return
    raise AssertionError("tick_usd returned a unit for an unregistered symbol")


def test_peers_have_no_tick_unit():
    """Peers enter analysis as returns, not as ticks. Asserting a tick size
    for a symbol nobody has measured would repeat the original mistake."""
    for peer in config.PEERS:
        try:
            config.tick_usd(peer)
        except config.UnknownInstrument:
            continue
        raise AssertionError(f"{peer} should not claim a verified tick size")


# -- timeframes ------------------------------------------------------------

def test_timeframe_keys_are_one_set():
    """Exact, because sorted() over the keys is otherwise ambiguous between
    the '1D' and '1d' spellings that the old three tables disagreed on."""
    assert sorted(config.TIMEFRAMES) == ["15m", "1D", "1h", "1m", "30m", "4h", "5m"]


def test_every_timeframe_is_fully_specified():
    for tf, spec in config.TIMEFRAMES.items():
        for field in ("minutes", "yf_interval", "yf_period", "max_period",
                      "mt5_name"):
            assert field in spec, (tf, field)
        assert spec["minutes"] > 0
        assert spec["mt5_name"].startswith("TIMEFRAME_")


def test_minutes_agree_with_yfinance_interval():
    """A 4h bar is fetched as 1h and resampled, so this is deliberately an
    exception rather than a general rule. If a future timeframe breaks it,
    the resampling must be declared, not discovered."""
    for tf, spec in config.TIMEFRAMES.items():
        if tf == "4h":
            continue
        want = {"m": 1, "h": 60, "d": 1440}[spec["yf_interval"][-1]]
        n = int(spec["yf_interval"][:-1])
        assert spec["minutes"] == n * want, tf


def test_unknown_timeframe_raises():
    try:
        config.tf_minutes("7m")
    except config.UnknownTimeframe:
        return
    raise AssertionError("tf_minutes accepted an unregistered timeframe")


def test_default_timeframe_is_registered():
    assert config.DEFAULT_TIMEFRAME in config.TIMEFRAMES
    assert config.DEFAULT_INSTRUMENT in config.INSTRUMENTS


def test_yfinance_history_caps_are_recorded():
    """ARCHITECTURE.md section 4: intraday depth is finite, which is the whole
    reason the archive exists."""
    assert config.yf_max_period("15m") == "60d"
    assert config.yf_max_period("1h") == "730d"
    assert config.yf_max_period("1D") == "max"


# -- the unit claim, proven from stored data --------------------------------

def test_tick_size_is_true_of_stored_bars():
    """The constant must describe the data, not the comment that drifted."""
    if not os.path.exists(DB):
        return  # no archive on this machine yet; nothing to prove against
    conn = sqlite3.connect(DB)
    try:
        rows = conn.execute(
            "SELECT o, h, l, c FROM bars WHERE symbol = 'GC=F'").fetchall()
    finally:
        conn.close()
    flat = [v for r in rows for v in r if v is not None]
    if len(flat) < 1000:
        return
    cents = _grid_cents(flat)
    assert cents == 10, (
        f"GC=F prices sit on a {cents / 100.0:.2f} USD grid, not 0.10 "
        f"(n={len(flat)}); config.tick_usd is wrong or the feed changed")


# -- transitional aliases ---------------------------------------------------

def test_transitional_aliases_agree_with_the_registry():
    """Old names must not become a second source of truth while they exist.
    This check is deleted together with the aliases in Task 3."""
    assert config.PAIRS == config.TARGETS
    assert config.PIP_SIZE_BY_PAIR["GC=F"] == config.tick_usd("GC=F")
    assert config.PRICE_DECIMALS["GC=F"] == config.price_decimals("GC=F")
    assert config.PAIR_LABELS["GC=F"] == config.label("GC=F")
    # The alerter is still hardcoded to 1h, so the aliases must reproduce that
    # behaviour verbatim: this task cannot change a live alert window.
    assert config.TIMEFRAME == "1h"
    assert config.INTERVAL_MINUTES == config.tf_minutes("1h") == 60
    assert config.HISTORY_PERIOD == "5d"


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report, keep going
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

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_config.py`
Expected: every check fails with `AttributeError: module 'config' has no attribute 'INSTRUMENTS'` (or `tick_usd`), and the summary line reads `0/13 passed`.

- [ ] **Step 3: Rewrite `config.py`**

```python
"""Configuration registries for ForexOrb.

One place that knows three things which used to be duplicated and disagreed:

  * which instruments this project recognises, and what a price unit means
    for each - the old PIP_SIZE_BY_PAIR said 1 point = 0.10 USD while
    ledger.py commented "1 pt = 0.01 USD", making range_pips and pnl
    incomparable by 10x
  * what each timeframe is, and what yfinance and MT5 each call it - this
    table used to exist three times (config, bars.py, chart.py) with two
    different defaults
  * where logs, state and the database go

Units are deliberately called `tick_usd`, not `pip` or `point`: both words
are provider slang. A tick is the smallest increment the feed prints, which
is an observable property of the stored data and is verified against it in
tests/test_config.py rather than asserted here.

Nothing in this module does I/O or imports a third-party package, so it is
safe to import from anywhere, including the GUI thread.
"""

import math

# -- instruments -----------------------------------------------------------

# label:       name shown in alerts, CSV rows and console output.
# yf_symbol:   the ticker actually fetched. Rows are stored under the
#              instrument that supplied them, so spot XAUUSD and GC=F futures
#              - which differ by a $5-15 basis and whose bars do not align -
#              can never be merged into one series.
# tick_usd:    price value in USD of one tick. None means "never measured";
#              tick_usd() raises rather than guessing, because a silent
#              fallback to a forex pipette inflated gold figures ~1000x.
# role:        "target" is analysed and alerted on; "peer" is context, used
#              only through returns, which need no tick unit.
INSTRUMENTS = {
    "GC=F": {
        "label": "GC=F",
        "yf_symbol": "GC=F",
        "tick_usd": 0.10,       # verified 2026-12-01 on 54,884 stored values
        "role": "target",
    },
    # yfinance has no reliable spot gold (XAUUSD=X returns stale data), so
    # spot requests are served by the futures feed and filed under GC=F.
    "XAUUSD": {
        "label": "XAUUSD",
        "yf_symbol": "GC=F",
        "tick_usd": 0.10,
        "role": "target",
    },
    # Peer basket: context for cross-asset features, never alerted on.
    "DX-Y.NYB": {"label": "DXY", "yf_symbol": "DX-Y.NYB",
                 "tick_usd": None, "role": "peer"},
    "^TNX": {"label": "US10Y", "yf_symbol": "^TNX",
             "tick_usd": None, "role": "peer"},
    "SI=F": {"label": "Silver", "yf_symbol": "SI=F",
             "tick_usd": None, "role": "peer"},
    "CL=F": {"label": "Crude", "yf_symbol": "CL=F",
             "tick_usd": None, "role": "peer"},
    "^GSPC": {"label": "SPX", "yf_symbol": "^GSPC",
              "tick_usd": None, "role": "peer"},
    "^VIX": {"label": "VIX", "yf_symbol": "^VIX",
             "tick_usd": None, "role": "peer"},
}

TARGETS = [s for s, v in INSTRUMENTS.items() if v["role"] == "target"]
PEERS = [s for s, v in INSTRUMENTS.items() if v["role"] == "peer"]

DEFAULT_INSTRUMENT = "GC=F"

# The archive default, not the chart default: 15m is the deepest timeframe
# whose history is time-gated (60 days from yfinance), so it is the one that
# has to start collecting now. The GUI passes its own selection explicitly.
DEFAULT_TIMEFRAME = "15m"


class UnknownInstrument(KeyError):
    """No unit was ever established for this instrument."""


class UnknownTimeframe(KeyError):
    """Not a timeframe this project fetches."""


def instrument(symbol):
    """The registry record for `symbol`. Raises UnknownInstrument."""
    try:
        return INSTRUMENTS[symbol]
    except KeyError:
        raise UnknownInstrument(
            f"{symbol!r} is not registered. Add it to INSTRUMENTS with a "
            f"measured tick_usd, or resolve it as a peer (returns only).") \
            from None


def label(symbol):
    return instrument(symbol)["label"]


def yf_symbol(symbol):
    """The ticker to fetch `symbol` with."""
    return instrument(symbol)["yf_symbol"]


def tick_usd(symbol):
    """USD price value of one tick. Never guesses.

    Raising here is the point: a dict lookup that missed and defaulted to
    0.0001 silently multiplied every gold range by ~1000.
    """
    rec = instrument(symbol)
    tick = rec["tick_usd"]
    if tick is None:
        raise UnknownInstrument(
            f"{symbol!r} has no measured tick size. Peers are used through "
            f"returns; convert nothing for them.")
    return float(tick)


def price_decimals(symbol):
    """Display precision implied by the tick, not a separate constant.

    One extra digit below the tick, so 0.10 -> 2 and 0.0001 -> 5, which
    reproduces the values config.py and the alerter declared by hand.
    """
    tick = tick_usd(symbol)
    return max(0, int(math.ceil(-math.log10(tick) - 1e-9)) + 1)


# -- timeframes ------------------------------------------------------------

# yf_period is the window a normal chart pull asks for; max_period is the
# deepest the provider allows, used by the backtester and the archive's cold
# start. Intraday lookback is capped (60 days of 15m, 730 of 1h) and that
# cap is why the archive is a correctness requirement, not a convenience.
TIMEFRAMES = {
    "1m": {"minutes": 1, "yf_interval": "1m", "yf_period": "5d",
           "max_period": "7d", "mt5_name": "TIMEFRAME_M1"},
    "5m": {"minutes": 5, "yf_interval": "5m", "yf_period": "5d",
           "max_period": "60d", "mt5_name": "TIMEFRAME_M5"},
    "15m": {"minutes": 15, "yf_interval": "15m", "yf_period": "5d",
            "max_period": "60d", "mt5_name": "TIMEFRAME_M15"},
    "30m": {"minutes": 30, "yf_interval": "30m", "yf_period": "1mo",
            "max_period": "60d", "mt5_name": "TIMEFRAME_M30"},
    "1h": {"minutes": 60, "yf_interval": "1h", "yf_period": "1mo",
           "max_period": "730d", "mt5_name": "TIMEFRAME_H1"},
    # No native 4h on yfinance: fetched as 1h and resampled by bars._resample_4h.
    "4h": {"minutes": 240, "yf_interval": "1h", "yf_period": "1mo",
           "max_period": "730d", "mt5_name": "TIMEFRAME_H4"},
    "1D": {"minutes": 1440, "yf_interval": "1d", "yf_period": "6mo",
           "max_period": "max", "mt5_name": "TIMEFRAME_D1"},
}


def timeframe(tf):
    try:
        return TIMEFRAMES[tf]
    except KeyError:
        raise UnknownTimeframe(
            f"{tf!r} is not a registered timeframe "
            f"({', '.join(sorted(TIMEFRAMES))}).") from None


def tf_minutes(tf):
    """Bar length in minutes."""
    return timeframe(tf)["minutes"]


def tf_seconds(tf):
    return tf_minutes(tf) * 60


def yf_args(tf):
    """(interval, period) for an ordinary chart-sized pull."""
    spec = timeframe(tf)
    return spec["yf_interval"], spec["yf_period"]


def yf_max_period(tf):
    """Deepest lookback the provider allows for `tf`."""
    return timeframe(tf)["max_period"]


def mt5_const_name(tf):
    """Attribute name on the MetaTrader5 module for `tf`."""
    return timeframe(tf)["mt5_name"]


# -- sessions --------------------------------------------------------------

# Asian range window in UTC: [ASIAN_START_HOUR, ASIAN_END_HOUR), i.e. bars
# opening 00:00 through 04:00 inclusive. 05:00 is where breakout checks start
# and belongs to the pre-London session.
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 5

# Breakout window [LONDON_OPEN_HOUR, SESSION_END_HOUR): bars at or after
# 21:00 belong to the next day's Asian range.
LONDON_OPEN_HOUR = 5
SESSION_END_HOUR = 21

# -- runtime ---------------------------------------------------------------

LOOP_MINUTES = 15

LOG_DIR = "logs"
ALERT_CSV = "logs/alerts.csv"
LOG_FILE = "logs/forex_alert.log"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3
STATE_FILE = "logs/alert_state.json"

# Legacy column header kept so an existing alerts.csv still reads. The value
# under range_pips is ticks: (high - low) / tick_usd.
ALERT_HEADER = [
    "timestamp_utc",
    "pair",
    "direction",
    "asian_high",
    "asian_low",
    "range_pips",
    "close_price",
]


# -- transitional aliases (DELETED IN TASK 3) --------------------------------

# chart.py:22, chat_panel.py:46, monitor.py:54, ledger.py:54 and backtest.py:35
# all read config.PAIRS at module import time, so removing these names in the
# same edit that adds the registry would leave the GUI unlaunchable until three
# later tasks land. Each alias is derived from the registry rather than
# restated, so there is still exactly one number behind each value. Task 3
# migrates the last consumer and deletes this block, with a test asserting the
# names are gone.
PAIRS = TARGETS
PAIR_LABELS = {s: v["label"] for s, v in INSTRUMENTS.items()}
PIP_SIZE_BY_PAIR = {s: v["tick_usd"] for s, v in INSTRUMENTS.items()
                    if v["tick_usd"] is not None}
PRICE_DECIMALS = {s: price_decimals(s) for s in PIP_SIZE_BY_PAIR}
DEFAULT_PIP_SIZE = 0.0001          # the value that made gold look 1000x wider

# The alerter predates the registry and is 1h-only end to end; it moves to an
# explicit timeframe in Task 3. HISTORY_PERIOD stays a literal, NOT
# yf_args("1h")[1]: that returns "1mo" (a chart-sized window), while the
# alerter deliberately asks for 5d because that is all the Asian range needs.
# Deriving it here would sextuple a live fetch window in a units refactor.
TIMEFRAME = "1h"
INTERVAL_MINUTES = tf_minutes(TIMEFRAME)
HISTORY_PERIOD = "5d"
```

- [ ] **Step 4: Run the tests**

Run: `python tests/test_config.py`
Expected: `test_tick_size_is_true_of_stored_bars` passes against the real DB (GCD is 10), and the summary reads `13/13 passed`. If the grid test fails, stop: it means either `logs/forex.db` was rewritten or the feed changed, and Task 3's whole premise is wrong.

- [ ] **Step 5: Verify nothing import-broke**

Run: `QT_QPA_PLATFORM=offscreen python -c "import config, bars, store, ledger, engine, patterns, events, chart, monitor, backtest, forex_alert, rag, chat_panel; print('imports ok')"`
Expected: `imports ok`. This is the reason the transitional aliases exist — without them `chart.py:22` and the four other module-level `config.PAIRS` readers raise at import, and the GUI will not start until Task 2 lands.

- [ ] **Step 6: Commit**

```bash
git add config.py tests/test_config.py
git commit -m "stage1: one instrument and timeframe registry, tick units proven from stored bars

PIP_SIZE_BY_PAIR and ledger's point comment disagreed by 10x, so no measured
edge was comparable across modules. tick_usd is now the only unit, it is
verified against 54,884 stored OHLC values instead of asserted in a comment,
and an unregistered symbol raises rather than falling through to 0.0001.

The old constant names stay as aliases derived from the registry, because five
modules read them at import time; Task 3 deletes them once the consumers move."
```

---

## Task 2: Merge the three timeframe tables into one

`config.TIMEFRAME`/`INTERVAL_MINUTES`, `bars.TIMEFRAMES`/`MAX_PERIOD`, and `chart.TIMEFRAMES` were
three tables describing one thing. They disagreed on the default: `chart.DEFAULT_TIMEFRAME` is
`"1h"` while `bars.DEFAULT_TIMEFRAME` is `"15m"`, and the GUI dropdown was driven from `chart` while
the auto-scan labelled rows with `bars`' default. One timeframe registry, with the GUI keeping only
its display order.

**Files:**
- Modify: `bars.py:29-56` (delete both dicts), `bars.py:150`, `bars.py:181`, `bars.py:234`, `bars.py:184`
- Modify: `chart.py:24-33`, `chart.py:76-79`
- Modify: `gui.py:250`, `gui.py:336`
- Modify: `ledger.py:54`, `ledger.py:857`
- Modify: `backtest.py:35`, `backtest.py:388`, `backtest.py:402`
- Modify: `chat_panel.py:46`, `chat_panel.py:515`, `chat_panel.py:517`
- Modify: `monitor.py:54`, `monitor.py:291` (`monitor.py:42` `MODEL` is unrelated — **leave it**)
- Modify: `tests/test_config.py` (add merge assertions)

**Interfaces:**
- Consumes: `config.TIMEFRAMES`, `config.tf_minutes`, `config.yf_args`, `config.yf_max_period`, `config.mt5_const_name`, `config.DEFAULT_TIMEFRAME`
- Produces: `chart.TIMEFRAME_ORDER: list[str]` (dropdown order, GUI concern)

- [ ] **Step 1: Add the failing merge tests to `tests/test_config.py`**

Insert above `def main():`

```python
def test_no_module_keeps_its_own_timeframe_table():
    """Three tables described one thing and disagreed on the default."""
    import bars
    import chart
    assert not hasattr(bars, "MAX_PERIOD"), "bars.py still owns a period table"
    assert not hasattr(bars, "TIMEFRAMES"), "bars.py still owns a timeframe table"
    assert not hasattr(chart, "TIMEFRAMES"), "chart.py still owns a timeframe table"
    assert not hasattr(bars, "DEFAULT_TIMEFRAME")
    assert not hasattr(chart, "DEFAULT_TIMEFRAME")


def test_gui_dropdown_is_a_subset_of_the_registry():
    import chart
    for tf in chart.TIMEFRAME_ORDER:
        assert tf in config.TIMEFRAMES, tf
```

(The test asserting the legacy config names are *gone* belongs to Task 3, which is
where they are deleted. Adding it here would fail against code Task 2 does not write.)

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_config.py`
Expected: the two new checks FAIL (`bars.py still owns a period table`, etc.); summary reads `13/15 passed`.

- [ ] **Step 3: Delete the tables from `bars.py` and read the registry**

Replace [bars.py:29-56](../../bars.py) — the `TIMEFRAMES` dict, `DEFAULT_TIMEFRAME`, and `MAX_PERIOD` — with:

```python
# Timeframe definitions live in config.TIMEFRAMES. This module used to keep
# its own copy (TIMEFRAMES, MAX_PERIOD, DEFAULT_TIMEFRAME) and chart.py kept
# a third, with two different defaults; the registry removed the disagreement.
```

In `_fetch_mt5`, replace `spec = TIMEFRAMES.get(tf)` / `tf_const = getattr(mt5, spec[0])` with:

```python
    try:
        tf_const = getattr(mt5, config.mt5_const_name(tf))
    except AttributeError:
        return None
```

In `_fetch_yfinance`, replace the `spec = TIMEFRAMES.get(tf)` guard and both `spec[...]` reads with:

```python
    interval, default_period = config.yf_args(tf)

    df = yf.Ticker(yf_symbol).history(period=period or default_period,
                                      interval=interval, auto_adjust=False)
```

Do **not** change the `yf_symbol` line in this task — that is Task 4, and mixing the two makes a
peer-fetch failure impossible to attribute.

Update `fetch()`'s signature default from `tf=DEFAULT_TIMEFRAME` to `tf=None`, resolving inside:

```python
def fetch(symbol="XAUUSD", tf=None, n=500, prefer="mt5", persist=True,
          period=None):
    tf = tf or config.DEFAULT_TIMEFRAME
```

Also update the docstring's `MAX_PERIOD` reference to `config.yf_max_period`.

- [ ] **Step 4: Reduce `chart.py` to display order**

Replace [chart.py:24-33](../../chart.py) with:

```python
# Dropdown order is a GUI decision; every fact about a timeframe lives in
# config.TIMEFRAMES. The default is 1h because that is the sample the
# measured baseline in ARCHITECTURE.md section 3 was taken on, so the chart
# opens on the window the numbers describe.
TIMEFRAME_ORDER = ["5m", "15m", "30m", "1h", "4h", "1D"]
TIMEFRAME_DEFAULT = "1h"
```

In `fetch_candles`, replace the signature default and the two table reads:

```python
def fetch_candles(timeframe=TIMEFRAME_DEFAULT):
    ...
    if timeframe not in config.TIMEFRAMES:
        raise ValueError(f"unknown timeframe {timeframe!r}")
    interval, period = config.yf_args(timeframe)
    PAIR = config.DEFAULT_INSTRUMENT
    df = yf.Ticker(PAIR).history(period=period, interval=interval,
                                 auto_adjust=False)
```

Delete the module-level `PAIR = config.PAIRS[0] if config.PAIRS else "GC=F"` at
[chart.py:22](../../chart.py) and replace every other `PAIR` reference in the file with
`config.DEFAULT_INSTRUMENT`. Replace `config.PAIR_LABELS.get(PAIR, PAIR)` at
[chart.py:181](../../chart.py) with `config.label(config.DEFAULT_INSTRUMENT)`.

- [ ] **Step 5: Point the remaining consumers at the registry**

| Location | Before | After |
| --- | --- | --- |
| `gui.py:250` | `chart.DEFAULT_TIMEFRAME` | `chart.TIMEFRAME_DEFAULT` |
| `gui.py:336` | `list(chart.TIMEFRAMES.keys())` | `list(chart.TIMEFRAME_ORDER)` |
| `bars.py:42` | `DEFAULT_TIMEFRAME = "15m"` | deleted with the table |
| `ledger.py:54` | `config.PAIRS[0] if config.PAIRS else "GC=F"` | `config.DEFAULT_INSTRUMENT` |
| `backtest.py:35` | `config.PAIRS[0] if config.PAIRS else "GC=F"` | `config.DEFAULT_INSTRUMENT` |
| `chat_panel.py:46` | `config.PAIRS[0] if config.PAIRS else "GC=F"` | `config.DEFAULT_INSTRUMENT` |
| `monitor.py:54` | `config.PAIRS[0] if config.PAIRS else "GC=F"` | `config.DEFAULT_INSTRUMENT` |
| `monitor.py:291` | `bars.DEFAULT_TIMEFRAME` | `config.DEFAULT_TIMEFRAME` |
| `chat_panel.py:515,517` | `bars.DEFAULT_TIMEFRAME` | `config.DEFAULT_TIMEFRAME` |
| `backtest.py:388` | `sorted(bars_mod.TIMEFRAMES)` | `sorted(config.TIMEFRAMES)` |
| `backtest.py:402` | `bars_mod.MAX_PERIOD.get(args.tf)` | `config.yf_max_period(args.tf)` |
| `ledger.py:857` | `sorted(bars_mod.TIMEFRAMES)` | `sorted(config.TIMEFRAMES)` |

The four `config.PAIRS[0]` module-level lines are the ones Task 1's aliases exist for; they must all
be gone before Task 3 can delete the aliases. `bars.py:184` also reads `config.PAIRS` but inside a
function — that one becomes `config.yf_symbol(symbol)` in Task 4.

Update the two comments that name the old tables as the source of truth:
[backtest.py:32](../../backtest.py) and [ledger.py:50](../../ledger.py) reference `config.PAIRS`;
point them at `config.TARGETS`.

Fix the stale comment at `backtest.py:41` that points at `bars.MAX_PERIOD`.

- [ ] **Step 6: Run the tests, then every entry point's help**

Run: `python tests/test_config.py`
Expected: `15/15 passed`.

Run: `grep -rn "config\.PAIRS" --include=*.py . | grep -v "^./config.py\|^./tests/"`
Expected: only `bars.py:184`. Any other hit is a consumer Task 3 would break when it deletes the alias.

Run: `python backtest.py --help >/dev/null && python ledger.py --help >/dev/null && python forex_alert.py --help >/dev/null && echo "entry points ok"`
Expected: `entry points ok`. A `NameError`/`AttributeError` here means a table was deleted while a
consumer still read it — fix the consumer, do not restore the table.

- [ ] **Step 7: Prove the chart path still produces a contract-valid frame**

Run:

```bash
python -c "import os; os.environ['QT_QPA_PLATFORM']='offscreen'; import chart; df=chart.fetch_candles('1h'); print(len(df), str(df.index[-1]), list(df.columns[:4]), df.index.tz)"
```

Expected: a row count above 300, a UTC-aware last timestamp close to now,
`['Open', 'High', 'Low', 'Close']`, and `UTC`. This is the only network call in Tasks 1–2 that
proves the merge preserved behaviour.

- [ ] **Step 8: Commit**

```bash
git add bars.py chart.py gui.py backtest.py ledger.py chat_panel.py monitor.py tests/test_config.py
git commit -m "stage1: one timeframe registry replaces three disagreeing tables

config, bars.py and chart.py each kept a table, and the defaults differed
(1h vs 15m), so the chart, the auto-scan rows and the alerter could describe
different windows while looking identical. The GUI now owns only dropdown
order."
```

---

## Task 3: Route every unit consumer through the registry

Four places converted price to "pips"/"points", each with its own fallback. `backtest.py` needed a
name-sniffing workaround (`GOLD_PIP`, plus `"XAU" in name`) precisely because a broker symbol missed
the config dict and fell through to `0.0001` — a ~1000× error that nobody would have seen in a
report line. After this task there is one conversion and no fallback to get wrong.

**Files:**
- Modify: `forex_alert.py:95-96`, `:129`, `:151-158`, `:222`, `:244-245`, `:282`, `:310-311`, `:361`
- Modify: `backtest.py:199-203`, `backtest.py:302-310`, `backtest.py:316`, `backtest.py:322`, `backtest.py:433`
- Modify: `rag.py:76-78`, `rag.py:244`
- Modify: `ledger.py:56-66`, `ledger.py:69-77`
- Modify: `config.py` (delete the transitional alias block)
- Create: `tests/test_units.py`

**Interfaces:**
- Consumes: `config.tick_usd`, `config.price_decimals`, `config.label`
- Produces: `ledger.ROUND_TRIP_USD: float`, `def ledger.round_trip_ticks(symbol) -> float`,
  `forex_alert.ALERT_TIMEFRAME: str`, `def forex_alert.tick_usd(symbol) -> float`,
  `def forex_alert.range_in_ticks(symbol, high, low) -> float`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_units.py`:

```python
"""Unit-agreement tests: the alerter, the backtester and the ledger must all
convert price through the same constant (ARCHITECTURE.md section 2).

Standalone runner; see tests/test_config.py for why pytest is not assumed.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import config  # noqa: E402


def test_alerter_and_backtester_agree():
    """Before the fix, forex_alert.pip_size and backtest.pip_size were
    separate functions with separate fallbacks."""
    import forex_alert
    assert forex_alert.tick_usd("GC=F") == config.tick_usd("GC=F")


def test_backtester_no_longer_sniffs_gold_by_name():
    """The GOLD_PIP workaround existed only because a broker name missed the
    dict and got 0.0001. The registry made the miss loud, so the sniff is gone."""
    import backtest
    assert not hasattr(backtest, "GOLD_PIP")
    assert not hasattr(backtest, "pip_size")


def test_broker_gold_symbol_resolves_instead_of_guessing():
    """XAUUSD is registered, so it resolves to the feed that actually serves
    it. An unregistered name must raise, never return a forex pipette."""
    assert config.tick_usd("XAUUSD") == 0.10
    try:
        config.tick_usd("XAUUSD.m")
    except config.UnknownInstrument:
        return
    raise AssertionError("unregistered broker symbol was given a unit")


def test_round_trip_cost_is_expressible_in_ticks():
    """The ledger's cost model is in USD; the alerter quotes ticks. One
    conversion function, so a report cannot compare 0.71 USD against a
    range in ticks without stating which is which."""
    import ledger
    assert abs(ledger.ROUND_TRIP_USD - 0.71) < 1e-9
    ticks = ledger.round_trip_ticks("GC=F")
    assert abs(ticks - 7.1) < 1e-6, ticks


def test_ledger_comment_no_longer_claims_a_second_unit():
    """The original contradiction: ledger.py:62 said "1 pt = 0.01 USD" while
    config said 0.10. The file must no longer assert a point size at all."""
    path = os.path.join(_ROOT, "ledger.py")
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    assert "1 pt = 0.01" not in src
    assert "1 point = 0.10" not in src or "config" in src


def test_alert_range_is_in_ticks_not_pips():
    """A 4150.00-4141.80 Asian range is 8.20 USD = 82 ticks at 0.10."""
    import forex_alert
    got = forex_alert.range_in_ticks("GC=F", 4150.00, 4141.80)
    assert abs(got - 82.0) < 0.05, got


def test_legacy_config_aliases_are_gone():
    """The aliases in Task 1 existed only so the tree kept importing while
    consumers moved. Leaving them behind re-creates the second source of truth
    this whole task exists to remove."""
    for name in ("PAIRS", "PAIR_LABELS", "PRICE_DECIMALS", "PIP_SIZE_BY_PAIR",
                 "DEFAULT_PIP_SIZE", "TIMEFRAME", "INTERVAL_MINUTES",
                 "HISTORY_PERIOD"):
        assert not hasattr(config, name), f"config.{name} is still a live alias"


def test_alerter_states_its_timeframe_instead_of_inheriting_it():
    """fetch_h1() and closed_candles() were pinned to one 1h window by three
    config constants. The registry has to be named explicitly now."""
    import inspect
    import forex_alert
    src = inspect.getsource(forex_alert)
    assert "config.tf_minutes" in src or "config.yf_args" in src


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

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_units.py`
Expected: all 8 FAIL (`tick_usd`, `range_in_ticks`, `ROUND_TRIP_USD`, `round_trip_ticks` do not exist; `GOLD_PIP`/`pip_size` and the legacy aliases still do). Summary `0/8 passed`.

- [ ] **Step 3: Rename and re-point the alerter**

In `forex_alert.py`, replace [forex_alert.py:151-158](../../forex_alert.py) with:

```python
def tick_usd(pair: str) -> float:
    """USD price value of one tick. Raises config.UnknownInstrument rather
    than guessing, because a silent 0.0001 fallback inflated gold ranges."""
    return config.tick_usd(pair)


def range_in_ticks(pair: str, high: float, low: float) -> float:
    """Asian range in ticks: 0.10 USD each for GC=F."""
    return round((high - low) / tick_usd(pair), 1)
```

Update the three call sites:
- `forex_alert.py:310` → `ticks = range_in_ticks(pair, high, low)`
- `forex_alert.py:222`, `:245`, `:311` → `px = config.price_decimals(pair)`
- `forex_alert.py:250` → `f"({ticks:.1f} ticks)"`; `:319` and `:333` likewise. Keep the alert's
  wording so historical messages still read the same shape, and keep `ALERT_HEADER`'s `range_pips`
  name for CSV compatibility — note the rename in the commit message, not in the data.
- Rename the local `pips` variable everywhere in the file to `ticks`, and update
  `append_csv`'s parameter name from `pips` to `ticks` (positional call at `:330` still works).

- [ ] **Step 4: Delete the backtester's fallback**

Remove [backtest.py:199-203](../../backtest.py) (`GOLD_PIP` and its comment) and
[backtest.py:302-310](../../backtest.py) (`pip_size`). At `backtest.py:316` use:

```python
    try:
        ps = config.tick_usd(symbol)
    except config.UnknownInstrument:
        ps = None
```

and at `backtest.py:322` print conditionally:

```python
    print(f"  tick     : {ps if ps is not None else 'unregistered - ticks suppressed'}")
```

Every downstream division by `ps` must be guarded by the same `ps is not None` check so an
unregistered symbol prints prices without a tick column instead of 1000×-inflated ticks.
Replace `backtest.py:433`'s `"pip_size": pip_size(args.symbol)` with
`"tick_usd": config.tick_usd(args.symbol)` — that key is in the `--json` output, so note the rename
in the commit message.

- [ ] **Step 5: Fix `rag.py`**

Replace [rag.py:76-78](../../rag.py) with a call to `config.tick_usd(symbol)`, wrapped where it is
used at `rag.py:244` in the same `try/except config.UnknownInstrument` → `""` pattern already used
for RAG failures, so a missing unit degrades the prompt rather than failing a scan.

- [ ] **Step 6: State the ledger's cost model in its real unit**

At [ledger.py:56-66](../../ledger.py), replace the comment block. `HALF_SPREAD` and `SLIPPAGE` were
**already USD** — the constants are correct, the comment was wrong, which is what made the two files
look irreconcilable:

```python
# -- fill model, in USD price units for the instrument being simulated -----
#
# Measured 2026-10-09 on MetaQuotes-Demo XAUUSD. Samples: Asian (04:12 UTC)
# 39-52 broker points; earlier spot checks 41-55. Worst observed 55, so
# HALF_SPREAD is half of that. These constants are USD, not broker points:
# the broker's "point" is 0.01 on a 2-digit spot quote while GC=F ticks at
# 0.10, and quoting a round-trip cost in points is how the two files ended up
# 10x apart. Convert with ledger.round_trip_ticks(symbol).
# Re-measure across sessions (esp. 22:00-01:00 UTC) in a future pass.
HALF_SPREAD = 0.28
SLIPPAGE = 0.15
ROUND_TRIP_USD = 2 * HALF_SPREAD + SLIPPAGE   # 0.71 USD


def round_trip_ticks(symbol):
    """Round-trip cost expressed in the instrument's own ticks."""
    return ROUND_TRIP_USD / config.tick_usd(symbol)
```

Do **not** add `tick_usd` to `cost_model_version()`'s hash input. It would flip every existing
`trades` row to "stale cost model" and make Guard #3 refuse for a bookkeeping reason again — the
exact false signal already recorded in ARCHITECTURE.md §2. The cost constants themselves are
unchanged, so their version must stay unchanged.

- [ ] **Step 7: Unpin the alerter from the three implicit 1h constants**

`fetch_h1` asks yfinance for `config.HISTORY_PERIOD`/`config.TIMEFRAME`
([forex_alert.py:95-96](../../forex_alert.py)) and `closed_candles` adds
`config.INTERVAL_MINUTES` to bar-open times
([forex_alert.py:129](../../forex_alert.py)) — one timeframe encoded three ways. Name it once:

```python
ALERT_TIMEFRAME = "1h"                                  # breakout is measured on H1 bars
ALERT_INTERVAL = config.yf_args(ALERT_TIMEFRAME)[0]     # "1h"
# Extra history so a full Asian session is always covered even with weekend
# gaps or a short previous trading day. Deliberately NOT the registry's chart
# period for 1h ("1mo"): 5d is what the alerter has always asked for, and
# silently widening a live fetch window during a units refactor is not a refactor.
ALERT_HISTORY_PERIOD = "5d"
```

at module level, then use `interval=ALERT_INTERVAL, period=ALERT_HISTORY_PERIOD` in `fetch_h1` and
`pd.Timedelta(minutes=config.tf_minutes(ALERT_TIMEFRAME))` in `closed_candles`. Replace the two
`config.PAIR_LABELS.get(pair, pair)` reads ([forex_alert.py:244](../../forex_alert.py),
[forex_alert.py:282](../../forex_alert.py)) with `config.label(pair)`, and the loop at
[forex_alert.py:361](../../forex_alert.py) with `for pair in config.TARGETS:`.

Keeping this behaviour identical is the point: the alert window must not silently shift while the
units are being fixed, which is why Step 9's expected value is 1h and 60 minutes.

- [ ] **Step 8: Delete the transitional aliases**

Remove the `# -- transitional aliases (DELETED IN TASK 3)` block from `config.py` and delete
`test_transitional_aliases_agree_with_the_registry` from `tests/test_config.py` — it is superseded by
`test_legacy_config_aliases_are_gone` in `tests/test_units.py`. The config suite then holds 14 checks.

Run: `grep -rn "config\.PAIRS\|config\.PIP_SIZE_BY_PAIR\|config\.DEFAULT_PIP_SIZE\|config\.PAIR_LABELS\|config\.PRICE_DECIMALS\|config\.TIMEFRAME\b\|config\.INTERVAL_MINUTES\|config\.HISTORY_PERIOD" --include=*.py .`
Expected: no hits outside `config.py`'s own docstring. A hit here is an unmigrated consumer; migrate it
rather than restoring the alias.

- [ ] **Step 10: Run everything**

Run: `python tests/test_units.py && python tests/test_config.py && python tests/test_rag.py`
Expected: `8/8 passed`, `14/14 passed`, `N/N passed` with **no** `[FAIL]` line. Read all three
summary lines; the chain's exit code only reflects the last file.

- [ ] **Step 11: Verify the live check still reports a sane number**

Run: `python forex_alert.py --once 2>&1 | tail -20`
Expected: a log line naming GC=F. Either a break/`no break` decision in USD prices that look like
gold (~4000) or an explicit `UnknownInstrument` error naming the symbol. What must **not** happen is
a range figure in the tens of thousands (the old 1000× signature).

- [ ] **Step 12: Commit**

```bash
git add config.py forex_alert.py backtest.py rag.py ledger.py tests/test_units.py
git commit -m "stage1: one price unit for the alerter, backtester and ledger

All three converted through their own fallbacks; a missed dict lookup gave a
broker gold name a forex pipette and inflated every figure ~1000x, which
backtest.py worked around by sniffing the symbol. tick_usd() raises instead.
The ledger's cost constants were already USD - the comment claiming a 0.01
point was the whole contradiction, and is gone.

Renames the JSON key pip_size to tick_usd and the alert wording from pts to
ticks; alerts.csv keeps the legacy range_pips header, which now reads as
ticks, so no schema migration. Also deletes the transitional config aliases and
names the alerter's 1h window explicitly instead of inheriting three constants."
```

---

## Task 4: Make `bars.py` honour the symbol it was given

`bars._fetch_yfinance` ignores its `symbol` argument entirely and always fetches
`config.PAIRS[0]` ([bars.py:184](../../bars.py)). So the peer basket in ARCHITECTURE.md §6
(`DX-Y.NYB`, `^TNX`, `SI=F`, `CL=F`, `^GSPC`, `^VIX`) **cannot be archived today** — asking for
`^VIX` silently returns GC=F rows. This task fixes the fetch so stage 2 can grow peer history while
the clock is still on our side.

**Files:**
- Modify: `bars.py:179-204`
- Modify: `bars.py:13-17` (module docstring: the "GC=F is the only symbol yfinance serves well" claim)
- Create: `tests/test_bars_symbol.py`

**Interfaces:**
- Consumes: `config.yf_symbol`, `config.PEERS`, `config.instrument`
- Produces: `_fetch_yfinance(symbol, tf, n, period=None) -> (df, resolved_symbol)` where `resolved_symbol` is the registry's `yf_symbol` — equal to the request for GC=F and every peer, and `GC=F` for spot `XAUUSD`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_bars_symbol.py`:

```python
"""bars.py must fetch what it is asked for (Stage 1 prerequisite for peers).

No network: _fetch_yfinance is exercised through an injected yf.Ticker so the
resolution logic is testable on a machine with no connection.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import bars  # noqa: E402
import config  # noqa: E402

_ASKED = []


class _FakeTicker:
    """Records which ticker was constructed and returns one valid bar."""

    def __init__(self, ticker):
        _ASKED.append(ticker)

    def history(self, period=None, interval=None, auto_adjust=False):
        idx = pd.date_range("2026-01-01", periods=3, freq="15min",
                            tz="UTC")
        return pd.DataFrame(
            {"Open": [1.0, 2.0, 3.0], "High": [1.5, 2.5, 3.5],
             "Low": [0.5, 1.5, 2.5], "Close": [1.2, 2.2, 3.2],
             "Volume": [10.0, 20.0, 30.0]}, index=idx)


def _fetch(monkeypatch_symbol):
    global _ASKED
    _ASKED = []
    import yfinance
    real = yfinance.Ticker
    yfinance.Ticker = _FakeTicker
    bars.yf = _FakeTicker
    try:
        out = bars._fetch_yfinance(monkeypatch_symbol, "15m", 3, period="5d")
    finally:
        yfinance.Ticker = real
        bars.yf = yfinance.Ticker
        _ASKED = _ASKED or [None]
    return out, _ASKED[-1]


def test_peer_symbol_is_not_replaced_by_the_target():
    """Before the fix this fetched GC=F for ^VIX and filed the rows as GC=F."""
    out, asked = _fetch("^VIX")
    assert asked == "^VIX", f"fetched {asked!r} when asked for ^VIX"
    df, resolved = out
    assert resolved == "^VIX", resolved
    assert len(df) == 3


def test_every_registered_peer_fetches_itself():
    for peer in config.PEERS:
        out, asked = _fetch(peer)
        assert asked == peer, (peer, asked)


def test_spot_gold_maps_to_the_futures_feed_and_says_so():
    """XAUUSD=X is unreliable on yfinance, so spot resolves to GC=F. The
    returned instrument is what gets stored, which is what keeps the two
    series from merging."""
    out, asked = _fetch("XAUUSD")
    _df, resolved = out
    assert asked == "GC=F", asked
    assert resolved == "GC=F", resolved


def test_unregistered_symbol_raises():
    try:
        _fetch("NOT_A_TICKER")
    except config.UnknownInstrument:
        return
    raise AssertionError("an unregistered symbol was fetched without a record")


def test_frame_contract_survives():
    import pandas as pd
    out, _asked = _fetch("GC=F")
    df, _resolved = out
    assert df.index.tz is not None
    assert str(df.index.tz).upper() in ("UTC", "UTC+00:00")
    for col in ("Open", "High", "Low", "Close"):
        assert col in df.columns
    assert df["Close"].notna().all()
    assert df.index.is_monotonic_increasing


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

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_bars_symbol.py`
Expected: `test_peer_symbol_is_not_replaced_by_the_target` fails with `fetched 'GC=F' when asked for ^VIX` — proving the bug is live, not theoretical. Summary `1/6 passed` (only the contract test passes, since GC=F happens to work).

- [ ] **Step 3: Resolve through the registry**

In `bars.py`, replace [bars.py:184](../../bars.py):

```python
    yf_symbol = config.PAIRS[0] if config.PAIRS else "GC=F"
```

with:

```python
    # Resolve through the registry rather than hardcoding one ticker. Asking
    # for a peer used to silently fetch the target instrument and file the
    # rows under the peer's name, which is worse than failing: the archive
    # looked healthy and every cross-asset feature would have been garbage.
    # A spot XAUUSD request resolves to GC=F and is stored under GC=F.
    yf_symbol = config.yf_symbol(symbol)
```

The existing `return _normalise(df[keep]), yf_symbol` at [bars.py:204](../../bars.py) already files
rows under the supplying instrument, so the spot/futures separation is preserved with no further
change.

- [ ] **Step 4: Correct the module docstring**

[bars.py:12-16](../../bars.py) states MT5 is preferred and yfinance GC=F is a fallback for one
instrument. Add, below it:

```
Peers are fetched from yfinance directly under their own tickers; only spot
gold is remapped, because yfinance has no reliable XAUUSD=X series. The
registry in config.py owns that mapping, so this module no longer hardcodes
GC=F.
```

- [ ] **Step 5: Run all four suites**

Run: `python tests/test_bars_symbol.py && python tests/test_units.py && python tests/test_config.py && python tests/test_rag.py`
Expected: `6/6 passed`, `8/8 passed`, `14/14 passed`, and the RAG summary with no `[FAIL]`.

- [ ] **Step 6: Verify against the real feed**

Run: `python -c "import bars; df=bars.fetch('^VIX','1h',5,prefer='yfinance',persist=False); print(len(df), float(df['Close'].iloc[-1]))"`
Expected: 5 rows and a close in the **teens or twenties** (a VIX level). A value above ~3000 would
mean it returned gold again — stop and re-read Step 3.

- [ ] **Step 7: Commit**

```bash
git add bars.py tests/test_bars_symbol.py
git commit -m "stage1: bars.fetch honours the requested symbol instead of GC=F

_fetch_yfinance ignored its argument and always fetched the first configured
pair, so peer symbols returned gold rows filed under the peer's name. This
blocked the peer basket in ARCHITECTURE.md section 6 outright and would have
silently poisoned every cross-asset feature."
```

---

## Task 5: `marketdata/schedule.py` — market hours, one copy

The staleness gate cannot be "age > 2 × interval" measured against the wall clock: gold closes from
Friday ~21:00 UTC to Sunday 21:00 UTC and rolls over daily at 21:00–22:00, so a healthy archive would
read `DEGRADED` every weekend and the gate would be noise. That schedule already exists in one
private function in [forex_alert.py:257-272](../../forex_alert.py), inside the module it does not
belong to. Move it, add the anchor the gate needs, keep one copy.

**Files:**
- Create: `marketdata/__init__.py`
- Create: `marketdata/schedule.py`
- Modify: `forex_alert.py:253-272` (delete `all_markets_closed`), `forex_alert.py:345`
- Modify: `tests/test_config.py` → add a package test, or create `tests/test_schedule.py`

**Interfaces:**
- Consumes: `config.tf_minutes`
- Produces:
  - `def is_market_open(dt: datetime) -> bool` — tz-aware UTC in, True when the market is trading
  - `def last_open_minute(now: datetime) -> datetime` — most recent UTC minute at or before `now` when the market was open
  - `def expected_anchor(tf: str, now: datetime) -> datetime` — `last_open_minute` snapped down to a `tf` boundary
  - `ROLLOVER_START_HOUR = 21`, `ROLLOVER_END_HOUR = 22`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_schedule.py`:

```python
"""Market-hours tests for the staleness anchor (Stage 2).

The weekend case is the reason this module exists: a gate that measures age
against the wall clock reports DEGRADED every Saturday and gets switched off.
"""

import os
import sys
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from marketdata import schedule  # noqa: E402


def _dt(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_weekday_session_is_open():
    assert schedule.is_market_open(_dt(2026, 12, 1, 8, 30))


def test_daily_rollover_is_closed():
    """21:00-22:00 UTC: bars at or past 21:00 belong to the next day's range."""
    assert not schedule.is_market_open(_dt(2026, 12, 1, 21, 0))
    assert not schedule.is_market_open(_dt(2026, 12, 1, 21, 45))
    assert schedule.is_market_open(_dt(2026, 12, 1, 22, 0))


def test_weekend_is_closed():
    assert not schedule.is_market_open(_dt(2026, 12, 5, 12, 0))   # Sat
    assert not schedule.is_market_open(_dt(2026, 12, 6, 12, 0))   # Sun midday


def test_sunday_evening_reopens():
    assert schedule.is_market_open(_dt(2026, 12, 6, 21, 30))


def test_friday_evening_closes():
    assert not schedule.is_market_open(_dt(2026, 12, 4, 21, 30))


def test_anchor_over_a_weekend_stays_on_friday():
    """Saturday 03:00: the newest bar anyone could expect closed Friday 21:00.
    Anchor must not be 'Saturday 03:00', or a healthy archive looks stale."""
    sat = _dt(2026, 12, 5, 3, 0)
    got = schedule.last_open_minute(sat)
    assert got == _dt(2026, 12, 4, 20, 59), got


def test_anchor_is_the_same_minute_when_already_open():
    now = _dt(2026, 12, 1, 8, 30)
    assert schedule.last_open_minute(now) == now


def test_expected_anchor_snaps_to_the_timeframe_boundary():
    """A 15m bar opening 08:45 is not knowable until 09:00, so mid-bar the
    anchor is the last boundary that has closed."""
    mid = _dt(2026, 12, 1, 8, 52)
    assert schedule.expected_anchor("15m", mid) == _dt(2026, 12, 1, 8, 45)
    assert schedule.expected_anchor("1h", mid) == _dt(2026, 12, 1, 8, 0)


def test_forex_alert_no_longer_owns_the_schedule():
    """Two copies of the session model is the bug pattern this whole plan is
    removing; the alerter must import, not reimplement."""
    import forex_alert
    assert not hasattr(forex_alert, "all_markets_closed")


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

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_schedule.py`
Expected: `ModuleNotFoundError: No module named 'marketdata'` on every check. Summary `0/9 passed`.

- [ ] **Step 3: Create the package**

Create `marketdata/__init__.py`:

```python
"""Market data layer: append-only bars, macro context, event calendar.

ARCHITECTURE.md section 6. This package owns getting data into the bars table
and knowing whether what is in there is fresh enough to act on. It computes no
signal and places no order.
"""
```

- [ ] **Step 4: Write `marketdata/schedule.py`**

```python
"""When the gold market is trading, and what bar we should have by now.

Moved out of forex_alert.py, which was the only holder of this knowledge
despite the whole project needing it: the daemon must fire on bar close, the
staleness gate must not cry weekend, and the timing features in stage 5 are
built on exactly this structure.

The schedule is the one the alerter already used (Sunday 21:00 UTC open,
Friday 21:00 close, daily 21:00-22:00 rollover closed). It is a model of the
feed's behaviour, not a broker spec: CME has its own holidays and maintenance
pauses, and a bar missing because of one is legitimate. That is why the gate
below tolerates two intervals rather than one.
"""

from datetime import datetime, timedelta, timezone

# Bars opening at or after 21:00 UTC belong to the next trading day's Asian
# range, so the hour before the day boundary is dead time.
ROLLOVER_START_HOUR = 21
ROLLOVER_END_HOUR = 22

# Longest stretch we will walk back looking for an open minute: enough to
# cross a long weekend with room to spare.
_MAX_BACKFILL = timedelta(days=5)


def is_market_open(dt):
    """True when a bar could be printing at `dt` (tz-aware, UTC).

    Naive input is rejected rather than assumed UTC: every caller in this
    project passes aware datetimes and a silent local-time read would shift
    the whole weekend boundary.
    """
    if dt.tzinfo is None:
        raise ValueError("is_market_open needs a tz-aware UTC datetime")
    if dt.tzinfo != timezone.utc:
        dt = dt.astimezone(timezone.utc)

    weekday = dt.weekday()          # Mon=0 .. Sun=6
    if weekday == 5:                # Saturday, all day
        return False
    if weekday == 6 and dt.hour < 21:   # Sunday until the reopen
        return False
    if weekday == 4 and dt.hour >= 21:  # Friday close
        return False
    if ROLLOVER_START_HOUR <= dt.hour < ROLLOVER_END_HOUR:
        return False
    return True


def last_open_minute(now):
    """Most recent UTC minute at or before `now` when the market was open.

    The staleness anchor. Without it a weekend always reads stale, and a gate
    that is wrong every Saturday is a gate that gets disabled.

    Walks back a minute at a time, which is exact and cheap: worst case a
    weekend is ~2,880 iterations of pure arithmetic.
    """
    if now.tzinfo is None:
        raise ValueError("last_open_minute needs a tz-aware UTC datetime")
    if now.tzinfo != timezone.utc:
        now = now.astimezone(timezone.utc)

    t = now.replace(second=0, microsecond=0)
    limit = t - _MAX_BACKFILL
    while t >= limit:
        if is_market_open(t):
            return t
        t -= timedelta(minutes=1)
    # A closure longer than _MAX_BACKFILL (exchange halt, extended holiday).
    # Returning `now` makes the archive look as old as it really is, which is
    # the honest answer: we cannot say what the market owed us.
    return now.replace(second=0, microsecond=0)


def expected_anchor(tf, now):
    """The newest bar-open time that should already have closed.

    Snapping the anchor down to a timeframe boundary stops a mid-bar read
    from counting the bar still forming as a missing one.
    """
    import config

    anchor = last_open_minute(now)
    step = timedelta(minutes=config.tf_minutes(tf))
    midnight = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = anchor - midnight
    buckets = int(elapsed.total_seconds() // step.total_seconds())
    return midnight + step * buckets
```

- [ ] **Step 5: Make `forex_alert.py` a consumer**

Delete `all_markets_closed` ([forex_alert.py:253-272](../../forex_alert.py)) and its section header.
Add to the imports:

```python
from marketdata import schedule
```

Replace [forex_alert.py:345](../../forex_alert.py):

```python
    if not schedule.is_market_open(now):
        log.info("market closed at %s UTC - nothing to check",
                 now.strftime("%Y-%m-%d %H:%M:%S"))
        return
```

- [ ] **Step 6: Run**

Run: `python tests/test_schedule.py`
Expected: `9/9 passed`.

Run: `python forex_alert.py --once 2>&1 | tail -5`
Expected: either `market closed at ... - nothing to check` or the normal check log — and no `NameError` for `all_markets_closed`.

- [ ] **Step 7: Commit**

```bash
git add marketdata/__init__.py marketdata/schedule.py forex_alert.py tests/test_schedule.py
git commit -m "stage2: market-hours model moves into marketdata.schedule

The weekend and 21:00 rollover closure lived inside the alerter. The
staleness gate needs the same knowledge and must anchor on it, or a healthy
archive reads DEGRADED every Saturday and the gate gets ignored."
```

---

## Task 6: `marketdata/archive.py` — append-only growth

This is the stage-2 deliverable and the long pole: yfinance caps 15m history at 60 days, so
history only exists if something wrote it down as it happened. The `bars` table stopped growing on
2026-10-08, which is the single fact that made the whole project look dead while its feed was fine.

**Files:**
- Create: `marketdata/archive.py`
- Modify: `store.py` (add `bar_span`)
- Create: `tests/test_archive.py`

**Interfaces:**
- Consumes: `store.connect`, `store.upsert_bars`, `store.bar_span`, `bars.fetch`, `config.*`, `marketdata.schedule.expected_anchor`
- Produces:
  - `def store.bar_span(conn, symbol, tf) -> dict` → `{"n": int, "first_ts": int | None, "last_ts": int | None}`
  - `def request_period(tf, last_ts, now) -> str` — smallest yfinance window covering the gap, capped at `config.yf_max_period`
  - `def gap_days(last_ts, now) -> float`
  - `def sync(symbol=None, tf=None, conn=None, now=None, fetch=None, persist=True) -> dict` → `{"symbol", "tf", "n_before", "n_after", "added", "last_ts", "gap_days", "lost_days", "skipped", "error"}`
  - `def sync_all(tfs=None, symbols=None, conn=None, now=None, fetch=None) -> list[dict]`

- [ ] **Step 1: Add the store helper**

Append to `store.py`:

```python
def bar_span(conn, symbol, tf):
    """Row count and time extent of one (symbol, timeframe) series.

    Returns ints as epoch seconds, UTC, or None when the series is empty. The
    archive reads last_ts to decide what is missing, so an empty series and a
    failed query must not look alike: this raises rather than returning
    None-for-both.
    """
    row = conn.execute(
        "SELECT COUNT(*) AS n, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
        "FROM bars WHERE symbol = ? AND tf = ?",
        (symbol, tf),
    ).fetchone()
    return {"n": int(row["n"]), "first_ts": row["first_ts"],
            "last_ts": row["last_ts"]}
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_archive.py`. Everything here runs against a temporary DB with an injected
fetcher — no network, and never the real `logs/forex.db`:

```python
"""Archive growth and gap accounting (Stage 2).

No network and no shared database: sync() takes an injected fetcher and an
injected connection, so a run on a machine with a live feed and a run in CI
exercise the same code.
"""

import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import config  # noqa: E402
import store  # noqa: E402
from marketdata import archive  # noqa: E402


def _frame(start, n, minutes=60, base=4000.0):
    """A contract-valid frame: UTC index, OHLC, no NaN closes."""
    idx = pd.date_range(start, periods=n, freq=f"{minutes}min", tz="UTC")
    px = [base + i for i in range(n)]
    return pd.DataFrame(
        {"Open": px, "High": [p + 0.5 for p in px],
         "Low": [p - 0.5 for p in px], "Close": px,
         "Volume": [1.0] * n}, index=idx)


def _db():
    """A throwaway DB with the real schema applied."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return store.connect(path), path


def _cleanup(path):
    try:
        os.remove(path)
    except OSError:
        pass


NOW = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


# -- period planning -------------------------------------------------------

def test_cold_start_asks_for_the_deepest_window():
    """The first run must take everything the provider allows, because that
    history is unreachable later: a 60-day cap does not grow backwards."""
    assert archive.request_period("15m", None, NOW) == "60d"
    assert archive.request_period("1h", None, NOW) == "730d"


def test_warm_start_asks_only_for_the_gap():
    last = int((NOW - timedelta(days=3)).timestamp())
    got = archive.request_period("1h", last, NOW)
    assert got.endswith("d")
    assert int(got[:-1]) <= 10, got       # gap + buffer, not 730


def test_period_never_exceeds_the_provider_cap():
    last = int((NOW - timedelta(days=900)).timestamp())
    assert archive.request_period("15m", last, NOW) == "60d"


def test_daily_uses_max():
    assert archive.request_period("1D", None, NOW) == "max"


# -- sync ------------------------------------------------------------------

def test_sync_writes_rows_under_the_requested_key():
    conn, path = _db()
    try:
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        assert got["error"] is None, got
        assert got["added"] == 24, got
        assert got["n_after"] == 24
        assert got["last_ts"] is not None
        span = store.bar_span(conn, "GC=F", "1h")
        assert span["n"] == 24
    finally:
        conn.close()
        _cleanup(path)


def test_sync_is_idempotent():
    """Re-running over an overlapping window must not duplicate or grow."""
    conn, path = _db()
    try:
        first = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                             fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        second = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                              fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        assert first["added"] == 24
        assert second["added"] == 0, second
        assert second["n_after"] == 24
    finally:
        conn.close()
        _cleanup(path)


def test_sync_appends_only_new_bars():
    conn, path = _db()
    try:
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame("2026-11-30 00:00", 24))
        # Same tail plus 6 new bars.
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 30))
        assert got["added"] == 6, got
        assert got["n_after"] == 30
    finally:
        conn.close()
        _cleanup(path)


def test_sync_reports_unrecoverable_loss():
    """A gap wider than the provider's cap is permanently gone. Saying so is
    the difference between a hole and a mystery."""
    conn, path = _db()
    try:
        old = NOW - timedelta(days=400)
        archive.sync("GC=F", "15m", conn=conn, now=old,
                     fetch=lambda **kw: _frame(str(old.date()) + " 00:00", 4,
                                               minutes=15))
        # Rows exist, but the newest one is 400 days behind the cap's reach.
        got = archive.sync("GC=F", "15m", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30 00:00", 4,
                                                     minutes=15))
        assert got["gap_days"] > 380, got
        assert got["lost_days"] > 300, got
    finally:
        conn.close()
        _cleanup(path)


def test_sync_swallows_fetch_failure():
    """The archive runs unattended. A provider outage is a reported skip, not
    a traceback in a scheduled task."""
    conn, path = _db()

    def _boom(**kw):
        raise RuntimeError("yfinance is down")

    try:
        got = archive.sync("GC=F", "1h", conn=conn, now=NOW, fetch=_boom)
        assert got["added"] == 0
        assert "yfinance is down" in got["error"], got
    finally:
        conn.close()
        _cleanup(path)


def test_sync_rejects_an_unregistered_instrument():
    conn, path = _db()
    try:
        got = archive.sync("BTCUSD", "1h", conn=conn, now=NOW,
                           fetch=lambda **kw: _frame("2026-11-30", 3))
        assert got["skipped"] == "unregistered instrument", got
        assert got["added"] == 0
    finally:
        conn.close()
        _cleanup(path)


# -- peers ---------------------------------------------------------------

def test_sync_all_covers_targets_and_peers():
    """Peer history is as time-gated as the target's and costs nothing to
    start now, so the archive walks the whole registry."""
    conn, path = _db()
    seen = []

    def _spy(**kw):
        seen.append((kw["symbol"], kw["tf"]))
        return _frame("2026-11-30 00:00", 3)

    try:
        rows = archive.sync_all(tfs=["1h"], conn=conn, now=NOW, fetch=_spy)
        want = {(s, "1h") for s in config.TARGETS + config.PEERS}
        assert want <= set(seen), want - set(seen)
        assert len(rows) == len(seen)
    finally:
        conn.close()
        _cleanup(path)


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

- [ ] **Step 3: Write `marketdata/archive.py`**

```python
"""Append-only bar archive (ARCHITECTURE.md section 6).

Why this exists: yfinance's intraday lookback is capped (60 days of 15m, 730
of 1h), so history cannot be recovered later by asking harder. The bars table
stopped growing on 2026-10-08 while the feed was live the whole time - the
loop was absent, not the data. Stage 2 starts collecting immediately because
every day not collected is a day no future stage can buy back.

Reads last_ts per (symbol, tf), asks for no more than the gap, and upserts.
The frame contract from bars.py is preserved untouched, and rows are filed
under the instrument that supplied them so spot gold and GC=F futures can
never merge into one series across their $5-15 basis.
"""

import math
from datetime import datetime, timezone

import bars
import config
import store
from marketdata import schedule

# Extra days requested beyond the measured gap, so a bar that closed seconds
# ago and any provider-side rounding cannot leave a one-bar hole.
_BUFFER_DAYS = 2


def gap_days(last_ts, now):
    """Whole days between the newest stored bar and `now`."""
    if last_ts is None:
        return None
    newest = datetime.fromtimestamp(int(last_ts), timezone.utc)
    return max(0.0, (now - newest).total_seconds() / 86400.0)


def request_period(tf, last_ts, now):
    """Smallest yfinance period that reaches the gap, never past the cap.

    Daily bars take "max": history is cheap and the cap is not a concern.
    """
    if tf == "1D":
        return "max"

    cap = config.yf_max_period(tf)
    if last_ts is None:
        return cap

    needed = int(math.ceil(gap_days(last_ts, now) + _BUFFER_DAYS))
    if cap.endswith("d"):
        return f"{min(max(needed, 2), int(cap[:-1]))}d"
    if cap.endswith("mo"):
        return f"{min(max(int(needed / 30), 1), int(cap[:-2]))}mo"
    return cap          # "max"


def sync(symbol=None, tf=None, conn=None, now=None, fetch=None,
         persist=True):
    """Bring (symbol, tf) up to date. Never raises.

    `fetch` defaults to bars.fetch and takes the same kwargs, which is what
    lets the tests exercise the whole path without a network. A failure is
    reported in the returned dict because this runs unattended, and a
    traceback in a scheduled task is indistinguishable from no task at all.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or config.DEFAULT_TIMEFRAME
    now = now or datetime.now(timezone.utc)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()

    out = {"symbol": symbol, "tf": tf, "n_before": 0, "n_after": 0,
           "added": 0, "last_ts": None, "gap_days": None,
           "lost_days": 0.0, "skipped": None, "error": None}
    try:
        try:
            config.instrument(symbol)
        except config.UnknownInstrument as exc:
            out["skipped"] = "unregistered instrument"
            out["error"] = str(exc)
            return out

        span = store.bar_span(conn, symbol, tf)
        out["n_before"] = span["n"]
        out["last_ts"] = span["last_ts"]
        out["gap_days"] = gap_days(span["last_ts"], now)

        period = request_period(tf, span["last_ts"], now)
        cap = config.yf_max_period(tf)
        cap_days = int(cap[:-1]) if cap.endswith("d") else None
        if cap_days is not None and out["gap_days"] is not None:
            # Everything older than the cap is unreachable now. Report the
            # size of the hole rather than letting it look like a full series.
            out["lost_days"] = round(max(0.0, out["gap_days"] - cap_days), 1)

        fetcher = fetch or bars.fetch
        try:
            df = fetcher(symbol=symbol, tf=tf, n=_count(tf, period),
                         prefer="yfinance", period=period,
                         persist=False)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            out["error"] = f"{type(exc).__name__}: {exc}"
            return out

        if df is None or not len(df):
            out["skipped"] = "no rows returned"
            return out

        rows = [
            (int(ts.timestamp()), r.Open, r.High, r.Low, r.Close,
             getattr(r, "Volume", 0.0))
            for ts, r in df.iterrows()
        ]
        store.upsert_bars(conn, symbol, tf, rows)
        after = store.bar_span(conn, symbol, tf)
        # Counted from the row span, not from upsert_bars' return value: that
        # returns how many rows were submitted (store.py:234), so an
        # overlapping re-run would report a full "added" every time and the
        # archive would look like it was growing when it was rewriting.
        out["added"] = after["n"] - span["n"]
        out["n_after"] = after["n"]
        out["last_ts"] = after["last_ts"]
        return out
    finally:
        if own_conn:
            conn.close()


def _count(tf, period):
    """Bar count to request from MT5 for the same window.

    Kept as a helper rather than a constant: archive runs are yfinance-only
    today (MT5's initialize() fails auth), but the n argument must stay
    coherent with `period` for when MT5 works, or the first MT5-backed run
    silently pulls a chart-sized window and reports a gap as filled.
    """
    minutes = config.tf_minutes(tf)
    if period == "max":
        return 5000
    if period.endswith("mo"):
        days = int(period[:-2]) * 30
    elif period.endswith("d"):
        days = int(period[:-1])
    else:                                   # "5d" style or weekly forms
        days = 5
    # Trading hours are ~23 of 24; the extra bar of slack costs nothing.
    return int(days * 23 * 60 / minutes) + 1


def sync_all(tfs=None, symbols=None, conn=None, now=None, fetch=None):
    """Sync every (instrument, tf) pair. Returns one dict per pair.

    Peers are included on purpose: their history is just as time-gated as the
    target's and archiving them now costs nothing, while a cross-asset feature
    built in stage 5 cannot be backfilled later.
    """
    now = now or datetime.now(timezone.utc)
    tfs = tfs or [config.DEFAULT_TIMEFRAME]
    symbols = symbols or (config.TARGETS + config.PEERS)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()
    try:
        return [sync(symbol=s, tf=tf, conn=conn, now=now, fetch=fetch)
                for tf in tfs for s in symbols]
    finally:
        if own_conn:
            conn.close()
```

- [ ] **Step 4: Run**

Run: `python tests/test_archive.py`
Expected: `11/11 passed`. If `test_sync_reports_unrecoverable_loss` fails on `lost_days`, re-read the cap arithmetic in `sync` — that test is the one that matters most, because it is the difference between a known hole and a silently short history.

- [ ] **Step 5: Commit**

```bash
git add store.py marketdata/archive.py tests/test_archive.py
git commit -m "stage2: append-only bar archive with gap accounting

Asks for the gap rather than the whole cap, upserts idempotently, and reports
days already unreachable past the provider's cap. Fetch failures come back in
the result dict instead of raising, since this runs unattended and a
traceback in a scheduled task is indistinguishable from no task."
```

---

## Task 7: Staleness gate

ARCHITECTURE.md §6: "If the newest bar is older than 2× the expected interval, the run is marked
`DEGRADED`: it emits **no alerts** and says why." Alerting on 54-day-old data is worse than alerting
on nothing, and that is exactly what this project did for 54 days.

**Files:**
- Create: `marketdata/archive.py` (add `staleness`, `can_alert`)
- Modify: `forex_alert.py:343-364` (`run_check` consults the gate)
- Modify: `tests/test_archive.py` (add gate tests)

**Interfaces:**
- Consumes: `store.bar_span`, `config.tf_seconds`, `marketdata.schedule.expected_anchor`
- Produces:
  - `def staleness(symbol=None, tf=None, conn=None, now=None) -> dict` → `{"state": "FRESH"|"DEGRADED"|"EMPTY", "age_seconds": int, "threshold": int, "last_ts": int|None, "anchor": str, "why": str}`
  - `def can_alert(symbol=None, tf=None, conn=None, now=None) -> tuple[bool, str]`

- [ ] **Step 1: Add the failing tests**

Append to `tests/test_archive.py`, above `def main():`

```python
# -- staleness gate --------------------------------------------------------

def test_fresh_archive_allows_alerts():
    """Bars at 06:00/07:00/08:00 against a 09:00 anchor: one bar late, inside
    the two-interval tolerance."""
    conn, path = _db()
    try:
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame("2026-12-01 06:00", 3))
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert ok, why
    finally:
        conn.close()
        _cleanup(path)


def test_two_intervals_old_degrades():
    """The threshold is deliberately 2x, not 1x: one late bar is feed latency,
    two is the loop being dead."""
    conn, path = _db()
    try:
        old = NOW - timedelta(hours=5)
        archive.sync("GC=F", "1h", conn=conn, now=NOW,
                     fetch=lambda **kw: _frame(old.strftime("%Y-%m-%d %H:%M"), 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "DEGRADED", info
        assert info["threshold"] == 7200, info
    finally:
        conn.close()
        _cleanup(path)


def test_empty_database_degrades():
    conn, path = _db()
    try:
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "EMPTY", info
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert not ok
        assert why, "a refusal must always explain itself"
    finally:
        conn.close()
        _cleanup(path)


def test_weekend_does_not_read_as_stale():
    """The bug the anchor exists to prevent: over a Sunday, age must be
    measured from Friday's close, not from the wall clock. Without this the
    gate fires every weekend and gets switched off, which is how the original
    failure stayed invisible."""
    conn, path = _db()
    friday = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
    sunday = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    try:
        archive.sync("GC=F", "1h", conn=conn, now=friday,
                     fetch=lambda **kw: _frame("2026-12-04 17:00", 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=sunday)
        assert info["state"] == "FRESH", (
            f"weekend read as {info['state']} at age "
            f"{info['age_seconds']}s against threshold {info['threshold']}s")
    finally:
        conn.close()
        _cleanup(path)


def test_the_real_outage_shape_is_caught():
    """The recorded failure: 54 days old. The gate must name the age in the
    units a human acts on, not just say DEGRADED."""
    conn, path = _db()
    try:
        old = NOW - timedelta(days=54)
        archive.sync("GC=F", "1h", conn=conn, now=old,
                     fetch=lambda **kw: _frame((old - timedelta(hours=2))
                                               .strftime("%Y-%m-%d %H:%M"), 3))
        info = archive.staleness("GC=F", "1h", conn=conn, now=NOW)
        assert info["state"] == "DEGRADED", info
        assert info["age_seconds"] > 53 * 86400, info
        ok, why = archive.can_alert("GC=F", "1h", conn=conn, now=NOW)
        assert not ok
        # The refusal quotes the same number the dict reports, in hours.
        assert f"{info['age_seconds'] / 3600:.1f}" in why, why
    finally:
        conn.close()
        _cleanup(path)
```

- [ ] **Step 2: Run to verify they fail**

Run: `python tests/test_archive.py`
Expected: the 5 new checks fail with `AttributeError: module 'marketdata.archive' has no attribute 'staleness'`. Summary `11/16 passed`.

- [ ] **Step 3: Implement the gate**

Append to `marketdata/archive.py`:

```python
# Bars we tolerate missing before calling the archive dead. One late bar is
# provider latency; two means nothing is driving the fetch, which is exactly
# how the project sat on 54-day-old data with a healthy feed.
_STALENESS_MULTIPLIER = 2


def staleness(symbol=None, tf=None, conn=None, now=None):
    """How far behind the newest bar is, measured from when the market last owed us one.

    The anchor is what makes this usable rather than decorative. Against the
    wall clock, every weekend and every 21:00 rollover reads DEGRADED, and a
    gate that cries on Saturday is a gate that gets switched off.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or config.DEFAULT_TIMEFRAME
    now = now or datetime.now(timezone.utc)
    own_conn = conn is None
    if own_conn:
        conn = store.connect()
    try:
        span = store.bar_span(conn, symbol, tf)
    finally:
        if own_conn:
            conn.close()

    threshold = config.tf_seconds(tf) * _STALENESS_MULTIPLIER
    anchor = schedule.expected_anchor(tf, now)
    out = {"state": "EMPTY", "age_seconds": None, "threshold": threshold,
           "last_ts": span["last_ts"],
           "anchor": anchor.strftime("%Y-%m-%d %H:%M UTC"),
           "why": "no bars stored"}

    if span["last_ts"] is None:
        return out

    last_dt = datetime.fromtimestamp(int(span["last_ts"]), timezone.utc)
    age = int((anchor - last_dt).total_seconds())
    out["age_seconds"] = max(0, age)
    if age > threshold:
        out["state"] = "DEGRADED"
        out["why"] = (f"newest bar is {age / 3600:.1f} h behind the anchor; "
                      f"limit is {threshold / 3600:.1f} h")
    else:
        out["state"] = "FRESH"
        out["why"] = f"newest bar within {threshold / 3600:.1f} h"
    return out


def can_alert(symbol=None, tf=None, conn=None, now=None):
    """(ok, why). Every refusal names the age, so the log says what is wrong.

    Silence is what let 54 days of stale data look like a working system.
    """
    info = staleness(symbol=symbol, tf=tf, conn=conn, now=now)
    ok = info["state"] == "FRESH"
    return ok, f"{info['state']}: {info['why']}"
```

- [ ] **Step 4: Wire it into the live loop**

In `forex_alert.py`, inside `run_check()` after the market-closed check
([forex_alert.py:343-356](../../forex_alert.py)):

```python
    ok, why = archive.can_alert(tf="1h")
    if not ok:
        log.error("archive %s - suppressing alerts: %s",
                  "empty" if "EMPTY" in why else "stale", why)
        return
```

Add to imports: `from marketdata import archive`.

Note the gate is checked **once, before the pair loop**: it is a property of the data feed, not of
each pair, and checking it per pair would let a stale 1h series alert on one pair and refuse on
another.

- [ ] **Step 5: Run**

Run: `python tests/test_archive.py && python tests/test_schedule.py`
Expected: `16/16 passed`, then `9/9 passed`.

- [ ] **Step 6: Verify the gate actually fires on today's real data**

The current `logs/forex.db` is 54 days stale, so this is a live test of the failure mode:

Run: `python -c "import os; os.environ['QT_QPA_PLATFORM']='offscreen'; from marketdata import archive; print(archive.can_alert('GC=F','1h'))"`
Expected: `(False, 'DEGRADED: newest bar is 12xx.0 h behind the anchor; limit is 2.0 h')` — a refusal, with a number.
If it returns `True`, the anchor is wrong; stop and re-read Task 5.

- [ ] **Step 7: Commit**

```bash
git add marketdata/archive.py forex_alert.py tests/test_archive.py
git commit -m "stage2: staleness gate suppresses alerts on a dead archive

Age is measured from the last moment the market owed a bar, not the wall
clock, so weekends and the 21:00 rollover do not trip it. The alerter now
refuses to publish on stale data and states the age in the log: 54 days of
alerts on 54-day-old bars was the original silent failure."
```

---

## Task 8: Seed the archive for real

Tests pass on synthetic frames. The archive's actual purpose is growing history that does not
exist yet, and every day deferred is 1/60th of the eventual 15m dataset. This task performs the real
cold-start backfill and records what the archive can and cannot recover.

**Files:**
- Modify: `marketdata/archive.py` (add a `__main__` CLI)
- No test file; this task's verification is measured output.

**Interfaces:**
- Consumes: `sync_all`, `can_alert`
- Produces: `python -m marketdata.archive` / `python marketdata/archive.py` CLI with `--tf`, `--symbol`, `--all`, `--check`

- [ ] **Step 1: Add the CLI**

Append to `marketdata/archive.py`:

```python
def _cli(argv=None):
    """One entry point for 'bring the archive up to date'.

    Stage 8's daemon calls the same sync_all; this exists so collection can
    start now, before the daemon is built, because history cannot be
    recovered retroactively.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Append-only bar archive for ForexOrb.")
    parser.add_argument("--tf", action="append",
                        choices=sorted(config.TIMEFRAMES),
                        help="timeframe(s) to sync; repeatable")
    parser.add_argument("--symbol", action="append",
                        choices=sorted(config.INSTRUMENTS),
                        help="instrument(s) to sync; repeatable")
    parser.add_argument("--all", action="store_true",
                        help="every registered instrument on the default tf")
    parser.add_argument("--check", action="store_true",
                        help="report staleness without fetching")
    args = parser.parse_args(argv)

    if args.check:
        tfs = args.tf or [config.DEFAULT_TIMEFRAME]
        rc = 0
        for tf in tfs:
            ok, why = can_alert(tf=tf)
            print(f"{tf:>4}  {'OK  ' if ok else 'BLOCKED'}  {why}")
            rc = 0 if ok else 1
        return rc

    tfs = args.tf or ([config.DEFAULT_TIMEFRAME] if not args.all
                      else ["15m", "1h", "4h", "1D"])
    symbols = args.symbol or (config.TARGETS + config.PEERS if args.all
                              else config.TARGETS)
    rows = sync_all(tfs=tfs, symbols=symbols)
    total = 0
    for r in rows:
        total += r["added"]
        flag = ""
        if r["error"]:
            flag = f"  ERROR {r['error']}"
        elif r["skipped"]:
            flag = f"  skipped: {r['skipped']}"
        elif r["lost_days"]:
            flag = f"  unreachable history: {r['lost_days']} days"
        print(f"{r['symbol']:<10} {r['tf']:>4}  +{r['added']:>5}  "
              f"total={r['n_after']:>6}{flag}")
    print(f"\nwrote {total} bars across {len(rows)} series")
    for tf in tfs:
        _ok, why = can_alert(tf=tf)
        print(f"staleness {tf}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
```

Add `import sys` to the module's imports.

- [ ] **Step 2: Record the before-state**

Run: `python -c "import store; c=store.connect(); print(c.execute('select symbol,tf,count(*),datetime(max(ts),\"unixepoch\") from bars group by 1,2 order by 1,2').fetchall())"`
Expected: the four GC=F series, all ending 2026-10-08. Write this down — Step 4 is judged against it.

- [ ] **Step 3: Cold-start the target on every timeframe**

Run: `python marketdata/archive.py --symbol GC=F --tf 15m --tf 1h --tf 4h --tf 1D`
Expected: four lines with non-zero `+N` on 15m and 1h. `unreachable history` may appear on 15m —
that is the correct honest output for a 54-day gap against a 60-day cap.
Then: `wrote N bars across 4 series` and `staleness 15m: FRESH: ...`.

If yfinance rate-limits (`429`), wait and re-run; the operation is idempotent by construction and
`test_sync_is_idempotent` proves re-running costs nothing.

- [ ] **Step 4: Verify growth is real and the contract holds**

Run: `python marketdata/archive.py --check --tf 15m --tf 1h`
Expected: `OK  FRESH: newest bar within 0.5 h` and `OK  FRESH: newest bar within 2.0 h`.

Then confirm the frame contract survived the append — the newest row must be a closed bar near now,
not a partial one:

```bash
python - <<'PY'
import store
from datetime import datetime, timezone
c = store.connect()
for tf in ("15m", "1h"):
    r = c.execute("SELECT ts,o,h,l,c FROM bars WHERE tf=? "
                  "ORDER BY ts DESC LIMIT 1", (tf,)).fetchone()
    age = (datetime.now(timezone.utc) -
           datetime.fromtimestamp(r[0], timezone.utc)).total_seconds() / 60
    print(f"{tf}: {datetime.fromtimestamp(r[0], timezone.utc):%Y-%m-%d %H:%M} "
          f"UTC  age={age:.0f} min  o/h/l/c={r[1]}/{r[2]}/{r[3]}/{r[4]}")
PY
```

Expected: 15m age well under 15 minutes, 1h under 60, and gold prices around 4000. A negative age
means a forming bar got stored — check `bars._normalise` / the partial-candle drop before
continuing.

- [ ] **Step 5: Add the peers**

Run: `python marketdata/archive.py --all --tf 1h`
Expected: one line per target and peer, all with `+N > 0` on the first run and no `ERROR`. Peer rows
are the point of Task 4 — if a peer reports `+0`, the symbol fix did not land and cross-asset
features would have been built on nothing.

- [ ] **Step 6: Confirm the whole suite still passes**

Run:
```bash
python tests/test_config.py
python tests/test_units.py
python tests/test_schedule.py
python tests/test_bars_symbol.py
python tests/test_archive.py
python tests/test_rag.py
```
Expected: one line per file, all of the form `N/N passed`, with **no** `0 passed`-with-failures and
no `[FAIL]` anywhere. Run them as separate commands or read every summary line — a chained `&&`
reports only the last file's exit code.

- [ ] **Step 7: Commit**

```bash
git add marketdata/archive.py
git commit -m "stage2: archive CLI, and the bar series start growing again

Cold-started GC=F on 15m/1h/4h/1D plus the peer basket. The archive had been
frozen at 2026-10-08 while yfinance was serving current data all along.
15m history older than the 60d cap is reported as unreachable rather than
quietly treated as a short series."
```

- [ ] **Step 8 (optional, user's call — not this plan's action): keep it growing**

Nothing schedules the archive until stage 8's daemon exists. To collect in the meantime, on Windows:

```
schtasks /Create /TN ForexOrbArchive /SC DAILY /ST 22:15 ^
  /TR "cmd /c cd /d C:\Users\USER\Forex-orb && python marketdata\archive.py --all --tf 15m --tf 1h --tf 4h --tf 1D"
```

Presented for the user to run. Do not register a scheduled task without being asked.

---

## Spec Coverage Check

| ARCHITECTURE.md requirement | Where |
| --- | --- |
| §2 unit contradiction, "one canonical price-unit constant, derived per instrument, referenced by both" | Tasks 1, 3 |
| §6 keep `bars.py` frame contract verbatim | Tasks 4, 6 (`test_frame_contract_survives`) |
| §6 archive the peer basket | Task 4 unblocks it (`bars.py:184` discarded the requested symbol), Tasks 6 and 8 collect it |
| §6 `archive.py`: reads `MAX(ts)`, requests only what is missing, upserts | Task 6 |
| §6 never let two instruments share a series | Task 4 (`test_spot_gold_maps_to_the_futures_feed_and_says_so`) |
| §6 retain `probe_broker_offset` | Untouched — `bars.py:113` is not modified by any task |
| §6 gaps are legitimate but must not be interpolated silently | Task 6 `lost_days` / `gap_days` reporting |
| §6 market-hours model in one place | Task 5 |
| §6 staleness gate | Task 7 |
| §12 stage 1 (units + `config.py` registries) | Tasks 1–4 |
| §12 stage 2 (`archive.py` + staleness gate) | Tasks 5–8 |
| §13 Staleness test: frozen archive yields DEGRADED, zero alerts | Task 7 Steps 1 and 6 |
| §13 Lookahead / point-in-time / purge / placebo / reproduction / calibration / golden-report tests | **Stage 3+** — they need features, labels and the harness |

Two requirements were **not** in stages 1–2 per §12 and are deliberately out: `marketdata/context.py`
(peers land in `bars` via the registry and the CLI here, which is the part that is time-gated; the
macro join is stage 5) and §9's baseline ladder.

---

## Self-Review Notes

- **Placeholders:** none. Every code step carries the code.
- **Sequencing:** Task 1 cannot delete the legacy config names outright because `chart.py:22`,
  `chat_panel.py:46`, `monitor.py:54`, `ledger.py:54`, `backtest.py:35` and `:203` read them at module
  import time. The registry therefore ships with a transitional alias block, and Task 3 Step 8 deletes
  it behind a test asserting the names are gone. Verified with a `grep` for
  `config\.[A-Z_]+` across the repo, which is also how `forex_alert.py:95-96` and `:129`
  (`HISTORY_PERIOD` / `TIMEFRAME` / `INTERVAL_MINUTES`) were found — three constants encoding one 1h
  window inside the live alert path, migrated in Task 3 Step 7.
- **Type consistency:** `tick_usd` returns a float everywhere; `sync()` and `staleness()` return the
  dict keys listed in their Interfaces blocks; `can_alert` returns a 2-tuple in the alerter, the gate
  and the CLI; `expected_anchor` returns a tz-aware `datetime`; `gap_days` returns a float or `None`;
  `store.bar_span` returns `{"n", "first_ts", "last_ts"}`. `first_ts` is unused in stage 2 and kept
  because the stage-3 label builder needs the sample's start.
- **Measured, not assumed:** `store.upsert_bars` returns `len(payload)` (store.py:234), i.e. rows
  *submitted*, not rows newly inserted — which is why Task 6 derives `added` from the row span. Taking
  its return value would report a full append on every idempotent re-run, and
  `test_sync_is_idempotent` is the check that catches it.
- **Deliberate non-change:** `ledger.cost_model_version()`'s hash input stays
  `f"{HALF_SPREAD}:{SLIPPAGE}"`. Adding the tick unit would mark every existing `trades` row stale and
  reproduce the bookkeeping false-refusal recorded in §2; the cost constants themselves do not change,
  so their version must not either.
- **Not verified by running:** every command in this plan is a proposal against code read on
  2026-12-01. Expected outputs are derived from that reading, not from executed runs — the first
  executor to run a step treats a mismatch as a finding, not as noise.
