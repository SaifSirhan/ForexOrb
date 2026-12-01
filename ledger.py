"""Paper-trading ledger for ForexOrb (Phase 5).

Turns the engine's LONG/SHORT signals into simulated trades and reports
whether the result is distinguishable from luck. Paper only: no order is
ever sent, no broker is contacted. Phase 6 is the only place that touches
a real (demo) account, and it watches this ledger's verdict first.

Fill model, deliberately pessimistic:
  - signals are read from engine.evaluate_series() over stored bars, the
    same evaluator the backtester uses, so the ledger cannot describe a
    system that does not exist
  - entry is at the NEXT bar's open, not the signal bar's close; you cannot
    trade a bar that has already printed
  - entry price is worsened by half the spread plus a slippage allowance
    (both configurable, in price units), on the correct side of the trade
  - only LONG and SHORT fill; LEAN LONG / LEAN SHORT / NEUTRAL are ignored
  - size is the confidence tier's multiplier times BASE_UNIT

Exit, first of these to trigger:
  - the signal's invalidation level is touched by a later bar (resting order,
    fills at the level on the touching bar)
  - an opposing LONG/SHORT signal closes the bar (fills at the NEXT bar's
    open, since a bar's signal is only known once it has closed)
  - MAX_HOLD_BARS have elapsed since entry (a decision, so it also fills at
    the next bar's open; the filled hold is therefore MAX_HOLD_BARS + 1)

Report (--report): win rate with a Wilson 95% CI, profit factor, average
P&L, max drawdown, and an explicit edge verdict. Below MIN_TRADES the
verdict is INSUFFICIENT SAMPLE and says so rather than pretending.

  python ledger.py --tf 15m --report
  python ledger.py --tf 1h --symbol GC=F --report --json logs/ledger.json
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys

import bars as bars_mod
import config
import engine
import patterns
import store

# Instrument the ledger simulates when the caller does not name one. Must
# match the bars that are actually stored (config.TARGETS, i.e. the yfinance
# futures feed) - not spot XAUUSD. The two differ by a $5-15 basis and their
# bars do not align, so defaulting to XAUUSD would file rows under a symbol
# no GC=F report ever reads. Same source of truth as chart.PAIR.
DEFAULT_SYMBOL = config.DEFAULT_INSTRUMENT

# -- fill model, in USD price units for the instrument being simulated -----
#
# Measured 2026-10-09 on MetaQuotes-Demo XAUUSD. Samples: Asian (04:12 UTC)
# 39-52 broker points; earlier spot checks 41-55. Worst observed 55, so
# HALF_SPREAD is half of that. These constants are USD, not broker points:
# the broker's "point" is 0.01 on a 2-digit spot quote while GC=F ticks at
# 0.10, and quoting a round-trip cost in points is how this file and config.py
# ended up 10x apart. Convert with ledger.round_trip_ticks(symbol).
# Re-measure across sessions (esp. 22:00-01:00 UTC) in a future pass.
HALF_SPREAD = 0.28
# Extra adverse allowance on entry, covering latency and imperfect fills.
SLIPPAGE = 0.15
ROUND_TRIP_USD = 2 * HALF_SPREAD + SLIPPAGE   # 0.71 USD


def round_trip_ticks(symbol):
    """Round-trip cost expressed in the instrument's own ticks."""
    return ROUND_TRIP_USD / config.tick_usd(symbol)


def cost_model_version() -> str:
    """Stable hash of the current cost-model constants.

    Changes when HALF_SPREAD or SLIPPAGE changes. Guard #3 refuses to read
    rows whose version differs, so a verdict computed under an old cost model
    cannot underwrite a live trade.
    """
    raw = f"{HALF_SPREAD}:{SLIPPAGE}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]

# Reference price for expressing the round-trip cost as a percentage. Only
# used in the report header for eyeballing against a broker statement; it
# does not enter any P&L calculation.
TYPICAL_GOLD_PRICE = 4180.0

# Confidence -> size multiplier. A 1 or 2 conviction signal is a probe; a 5
# is the strongest tier the engine emits.
SIZE_BY_CONFIDENCE = {1: 0.5, 2: 0.75, 3: 1.0, 4: 1.5, 5: 2.0}
BASE_UNIT = 1.0

MAX_HOLD_BARS = 12
MIN_TRADES = 30        # below this the report refuses to judge an edge
# Per-half minimum for the expectancy verdict. A bootstrap CI on ~15 trades
# is noise, so the half-sample requirement cannot be met by a sample whose
# halves are too thin to support a verdict. This raises the effective
# full-sample minimum to 2 * MIN_TRADES_PER_HALF = 60. Refusing on a small
# sample is the honest answer: a real edge shows up at larger n anyway.
MIN_TRADES_PER_HALF = 30
Z_95 = 1.959964

# Horizon the pre-filter measures a pattern's prior over. Matches the RAG
# layer's annotated horizon so the bubble and the ledger quote one number.
PRIOR_HORIZON = 4
# Below this many prior occurrences the pattern has no measurable prior at
# that bar; the trade is observation-only.
PRIOR_MIN_SAMPLE = 30

# prior_status values on a trade row.
PRIOR_OK = None            # clear prior: counts toward Guard #3
PRIOR_NO_SAMPLE = "no_prior"      # < PRIOR_MIN_SAMPLE prior occurrences
PRIOR_CI_STRADDLES = "ci_straddles"  # CI straddles 50%: not informative

# Signals that are allowed to fill. LEAN/NEUTRAL are context, not trades.
FILLABLE = ("LONG", "SHORT")


def wilson_interval(successes, n, z=Z_95):
    """Wilson score interval for a binomial proportion (see backtest.py)."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def expectancy_interval(pnls, n_boot=10_000, seed=0):
    """Bootstrap 95% CI on the MEAN net P&L per trade, in USD.

    Wilson is for proportions; per-trade P&L is a continuous, fat-tailed
    variable, so a percentile bootstrap is used instead. A t-interval would
    also work but assumes near-normality, which trade P&L violates (a few
    large winners dominate). Fixed `seed` makes the interval reproducible:
    the same trades give the same numbers on every run.

    Returns (lo, hi). Empty input returns (0.0, 0.0).
    """
    vals = [float(p) for p in pnls if p is not None]
    n = len(vals)
    if n == 0:
        return 0.0, 0.0

    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        means.append(total / n)

    means.sort()
    lo_i = int(0.025 * n_boot)
    hi_i = int(0.975 * n_boot)
    # Guard the index so a tiny n_boot cannot run off the end.
    lo_i = max(0, min(lo_i, n_boot - 1))
    hi_i = max(0, min(hi_i, n_boot - 1))
    return means[lo_i], means[hi_i]


def expectancy_verdict(pnls, min_trades=MIN_TRADES,
                       min_per_half=MIN_TRADES_PER_HALF):
    """YES / NO / INSUFFICIENT SAMPLE on per-trade expectancy.

    `pnls` MUST already be ordered by exit time, ascending. The half-sample
    requirement splits this sequence positionally (first half / second half
    by time); if the input is not time-ordered the split is meaningless.

    Rule:
      - n < min_trades                      -> INSUFFICIENT SAMPLE
      - either half < min_per_half          -> INSUFFICIENT SAMPLE (halves)
      - full CI low > 0 AND both half CIs low > 0 -> YES
      - otherwise                           -> NO

    The half-sample requirement is what stops a single outlier winner from
    carrying the verdict: if the positive expectancy is real it shows in
    both halves; if one trade caused it, the other half will not have it.
    Returns (label, detail) so callers can print the reason.
    """
    vals = [float(p) for p in pnls if p is not None]
    n = len(vals)
    if n < min_trades:
        return "INSUFFICIENT SAMPLE", f"n={n} < {min_trades}"

    mid = n // 2
    first, second = vals[:mid], vals[mid:]
    if len(first) < min_per_half or len(second) < min_per_half:
        return ("INSUFFICIENT SAMPLE",
                f"halves too small: n={n} (first={len(first)}, "
                f"second={len(second)}, min {min_per_half} each)")

    full_lo, full_hi = expectancy_interval(vals)
    h1_lo, h1_hi = expectancy_interval(first)
    h2_lo, h2_hi = expectancy_interval(second)

    detail = (f"mean {sum(vals) / n:+.2f}/trade, "
              f"full CI [{full_lo:+.2f}, {full_hi:+.2f}] "
              f"(n={n}), "
              f"half1 CI [{h1_lo:+.2f}, {h1_hi:+.2f}] (n={len(first)}), "
              f"half2 CI [{h2_lo:+.2f}, {h2_hi:+.2f}] (n={len(second)})")

    if full_lo > 0 and h1_lo > 0 and h2_lo > 0:
        return "YES", detail
    return "NO", detail


def _signal_invalidation(signal):
    """Invalidation price from an engine Signal, or None.

    The engine now computes this from the pattern's own structure (engulfing
    low, pin wick, inside-bar mother range). Patterns with no natural level
    return None, and the ledger then exits only on an opposite signal or the
    max-hold limit - it does not invent a stop.
    """
    level = getattr(signal, "invalidation", None)
    if level is None:
        return None
    try:
        return float(level)
    except (TypeError, ValueError):
        return None


class Trade:
    """One simulated round trip."""

    __slots__ = ("signal_id", "direction", "confidence", "entry_i", "entry_ts",
                 "entry_px", "exit_i", "exit_ts", "exit_px", "size", "pnl",
                 "spread", "slippage", "exit_reason", "invalidation",
                 "symbol", "tf", "prior_status", "cost_version")

    def __init__(self, signal_id, direction, confidence, entry_i, entry_ts,
                 entry_px, size, invalidation, symbol, tf, prior_status=None):
        self.signal_id = signal_id
        self.direction = direction
        self.confidence = confidence
        self.entry_i = entry_i
        self.entry_ts = entry_ts
        self.entry_px = entry_px
        self.size = size
        self.invalidation = invalidation
        self.symbol = symbol
        self.tf = tf
        # None = clear prior; 'no_prior' / 'ci_straddles' = not informative.
        self.prior_status = prior_status
        self.exit_i = None
        self.exit_ts = None
        self.exit_px = None
        self.pnl = None
        self.spread = HALF_SPREAD
        self.slippage = SLIPPAGE
        self.exit_reason = None
        # Stamped at build time from the current constants; Guard #3 refuses
        # any row whose version does not match the cost model in force.
        self.cost_version = cost_model_version()

    def to_row(self):
        return (self.signal_id, _epoch(self.entry_ts), self.entry_px,
                _epoch(self.exit_ts), self.exit_px, self.size, self.pnl,
                self.spread, self.slippage, self.exit_reason, self.symbol,
                self.tf, self.prior_status, self.cost_version)


def entry_price(open_px, direction):
    """Next-bar open worsened by half-spread + slippage, on the entry side."""
    cost = HALF_SPREAD + SLIPPAGE
    return open_px + cost if direction == "LONG" else open_px - cost


def exit_price(raw_px, direction):
    """Exit level worsened by half a spread on the way out."""
    return raw_px - HALF_SPREAD if direction == "LONG" else raw_px + HALF_SPREAD


# Stop-placement modes for the controlled experiment. Structural is the
# default (the pattern's own level); atr places a volatility-scaled stop
# instead; none disables stop exits entirely so the opposite-signal and
# max-hold rules do all the work. Same bars, same signals, only the stop
# differs - that is what makes the three runs comparable.
STOP_STRUCTURAL = "structural"
STOP_ATR = "atr"
STOP_NONE = "none"
STOP_MODES = (STOP_STRUCTURAL, STOP_ATR, STOP_NONE)

ATR_PERIOD = 14
ATR_MULT = 1.5


def atr(h, l, c, i, period=ATR_PERIOD):
    """Average true range over `period` bars ending at i, or None.

    True range is max(high-low, |high-prev close|, |low-prev close|). Reads
    only bars <= i. Returns None until enough bars exist, so early signals
    simply get no ATR stop rather than a bogus one.
    """
    if i < period:
        return None
    total = 0.0
    for j in range(i - period + 1, i + 1):
        tr = h[j] - l[j]
        tr = max(tr, abs(h[j] - c[j - 1]))
        tr = max(tr, abs(l[j] - c[j - 1]))
        total += float(tr)
    return total / period


def _stop_level(mode, signal_struct_level, direction, entry_px, o, h, l, c, i):
    """Resolve the invalidation level for one entry under `mode`, or None.

    `i` is the signal bar (entry fills on i+1); the ATR is measured up to and
    including the signal bar so nothing forward-looking leaks in.
    """
    if mode == STOP_NONE:
        return None
    if mode == STOP_ATR:
        atr_val = atr(h, l, c, i)
        if atr_val is None:
            return None
        offset = ATR_MULT * atr_val
        return entry_px - offset if direction == "LONG" else entry_px + offset
    return signal_struct_level


# -- prior table (the pre-filter's evidence base) --------------------------

def build_prior_table(bars, horizon=PRIOR_HORIZON):
    """Cumulative per-pattern prior counts, in one causal pass.

    Walks the bars in order. At each bar j it records which pattern names
    fired, and when j + horizon is also in range it accrues that occurrence's
    forward outcome into a running (n_up, n_total) counter kept per pattern
    name. The returned table is a list indexed by bar, each entry a dict
    name -> (n_up, n_total) as of the last bar whose outcome was observable.

    This is what makes the pre-filter causal: a signal at bar i reads the
    snapshot at i - horizon - 1, which counts only occurrences whose forward
    outcome had already printed by the time the signal fired. Reading the
    full-history rate instead would score a historical signal with
    information from its own future.

    One O(bars) detection pass; lookups are then O(1). Returns (table,
    occurrences) where occurrences maps name -> sorted list of fire indices,
    kept for callers that need the raw hits.
    """
    o, h, l, c = patterns.as_arrays(bars)
    n = len(bars)
    fires = {}          # name -> list of indices where it fired
    per_bar = [()] * n  # names detected at each bar

    for j in range(patterns.WARMUP, n):
        names = tuple(name for name, _f in patterns.detect_all(o, h, l, c, j))
        per_bar[j] = names
        for name in names:
            fires.setdefault(name, []).append(j)

    # Accrue outcomes: an occurrence at j contributes at bar j + horizon.
    table = [None] * n
    running = {}        # name -> [n_up, n_total]
    pending = {}        # name -> list of occurrence indices awaiting outcome
    for j in range(n):
        for name in per_bar[j]:
            pending.setdefault(name, []).append(j)

        k = j - horizon
        if k >= 0:
            for name in per_bar[k]:
                cell = running.setdefault(name, [0, 0])
                cell[1] += 1
                if c[j] > c[k]:
                    cell[0] += 1

        table[j] = {name: (cell[0], cell[1])
                    for name, cell in running.items()}

    return table, fires


def prior_at(table, i, name, horizon=PRIOR_HORIZON):
    """(n_up, n_total) for `name` using only bars before signal bar `i`.

    Reads the snapshot at i - 1. That snapshot counts every occurrence whose
    +horizon outcome had printed by the close of bar i-1 - i.e. occurrences
    j with j + horizon <= i - 1, all strictly before the signal bar. Reading
    the snapshot at i itself would include an outcome at bar i, which is the
    signal bar: that is the lookahead this function exists to avoid.
    """
    idx = i - 1
    if idx < 0 or idx >= len(table):
        return 0, 0
    snapshot = table[idx]
    if not snapshot:
        return 0, 0
    return snapshot.get(name, (0, 0))


def classify_prior(table, i, name, direction,
                   horizon=PRIOR_HORIZON, min_sample=PRIOR_MIN_SAMPLE):
    """prior_status for a signal on `name` at bar `i`, given its direction.

    NULL (counts toward Guard #3) only when the pattern has enough prior
    occurrences AND the Wilson interval for its UP rate sits entirely on one
    side of 50% - and, for a directional signal, on the side that agrees
    with the signal. A pattern whose prior is indistinguishable from a coin
    flip carries no information, so its signals are observation-only.

    Returns one of PRIOR_OK, PRIOR_NO_SAMPLE, PRIOR_CI_STRADDLES.
    """
    n_up, n_total = prior_at(table, i, name, horizon)
    if n_total < min_sample:
        return PRIOR_NO_SAMPLE
    lo, hi = wilson_interval(n_up, n_total)
    if lo <= 0.5 <= hi:
        return PRIOR_CI_STRADDLES
    # CI excludes 50%: the prior is directional. A LONG needs an up-bias, a
    # SHORT a down-bias; a clear prior pointing the other way is still not a
    # reason to count the trade as informed, so it is not "OK".
    up_biased = lo > 0.5
    if direction == "LONG" and not up_biased:
        return PRIOR_CI_STRADDLES
    if direction == "SHORT" and up_biased:
        return PRIOR_CI_STRADDLES
    return PRIOR_OK


def _signal_prior_status(table, i, signal):
    """Worst-case prior_status across a signal's contributing patterns.

    A signal can rest on more than one pattern. It counts as informed only
    if EVERY contributor had a clear prior; one uninformative contributor is
    enough to make the signal unfit for the guard's sample. Returns
    PRIOR_OK when the signal carries no directional pattern at all.
    """
    names = [nm for nm in signal.pattern_names
             if patterns.bias_of(nm) != 0]
    if not names:
        return PRIOR_OK
    statuses = [classify_prior(table, i, nm, signal.direction)
                for nm in names]
    for bad in (PRIOR_NO_SAMPLE, PRIOR_CI_STRADDLES):
        if bad in statuses:
            return bad
    return PRIOR_OK


def simulate(bars, symbol=DEFAULT_SYMBOL, tf="15m", max_hold=MAX_HOLD_BARS,
             persist=True, stop_mode=STOP_STRUCTURAL):
    """Replay signals over `bars` and return the list of completed Trades.

    Reads bars 0..i only (via engine.evaluate on each bar). Entry is the
    next bar's open; a signal on the final bar is skipped because there is
    no next bar to fill against.

    `stop_mode` picks how the invalidation exit level is set, for the
    structural-vs-ATR-vs-none comparison: STOP_STRUCTURAL uses the pattern's
    own level, STOP_ATR a 1.5x ATR(14) bracket off the entry, STOP_NONE no
    level at all. The signals and bars are identical across all three.

    Each trade is stamped with a `prior_status` from the cumulative prior
    table, measured causally at its signal bar. Trades whose pattern had no
    measurable prior are kept (for observation) but excluded from Guard #3's
    sample.
    """
    if stop_mode not in STOP_MODES:
        raise ValueError(f"stop_mode must be one of {STOP_MODES}")
    o, h, l, c = patterns.as_arrays(bars)
    n = len(bars)
    index = bars.index

    prior_table, _fires = build_prior_table(bars)

    trades = []
    open_trade = None

    for i in range(patterns.WARMUP, n):
        signal = engine.evaluate(bars, i)

        # Manage an open position against THIS bar before considering a new
        # one, so a bar can both close the old trade and signal a new one.
        #
        # Timing discipline (no lookahead):
        #  - a bar's signal is only known once that bar has CLOSED, so an
        #    opposite-signal exit cannot fill at this bar's open; it fills at
        #    the NEXT bar's open, exactly like an entry.
        #  - a max-hold exit is a decision, not a resting order, so it also
        #    fills at the next bar's open.
        #  - an invalidation level IS a resting order: it is touched intrabar,
        #    so it fills at the level (worsened by half-spread) on this bar.
        if open_trade is not None and i > open_trade.entry_i:
            held = i - open_trade.entry_i
            d = open_trade.direction
            level = open_trade.invalidation

            hit_invalidation = (
                level is not None and (
                    (d == "LONG" and l[i] <= level) or
                    (d == "SHORT" and h[i] >= level)))
            opposite = (signal is not None and signal.direction != d
                        and signal.direction in FILLABLE)
            timed_out = held >= max_hold

            if hit_invalidation:
                _close(open_trade, i, index[i], exit_price(level, d),
                       "invalidation")
                trades.append(open_trade)
                open_trade = None
            elif (opposite or timed_out) and i + 1 < n:
                # Fill at the next bar's open: the decision bar has closed.
                k = i + 1
                reason = "opposite signal" if opposite else "max hold"
                _close(open_trade, k, index[k], exit_price(float(o[k]), d),
                       reason)
                trades.append(open_trade)
                open_trade = None

        # Open only when the fill bar (i+1) and at least one bar after it
        # exist: a position needs a bar to be managed against, otherwise it
        # would open and force-close on the same bar at an instant loss.
        if open_trade is None and signal is not None \
                and signal.direction in FILLABLE and i + 1 < n - 1:
            j = i + 1
            size = SIZE_BY_CONFIDENCE.get(signal.confidence, BASE_UNIT)
            size *= BASE_UNIT
            entry_px = entry_price(float(o[j]), signal.direction)
            stop = _stop_level(stop_mode, _signal_invalidation(signal),
                               signal.direction, entry_px, o, h, l, c, i)
            open_trade = Trade(
                signal_id=None,
                direction=signal.direction,
                confidence=signal.confidence,
                entry_i=j,
                entry_ts=index[j],
                entry_px=entry_px,
                size=size,
                invalidation=stop,
                symbol=symbol,
                tf=tf,
                prior_status=_signal_prior_status(prior_table, i, signal),
            )

    # A position still open at the end is closed at the final close so the
    # ledger never carries a dangling trade into the report.
    if open_trade is not None:
        i = n - 1
        d = open_trade.direction
        _close(open_trade, i, index[i], exit_price(float(c[i]), d),
               "end of data")
        trades.append(open_trade)

    if persist:
        _persist(symbol, tf, trades)
    return trades


def _close(trade, exit_i, exit_ts, exit_px, reason):
    trade.exit_i = exit_i
    trade.exit_ts = exit_ts
    trade.exit_px = exit_px
    trade.exit_reason = reason
    direction = 1.0 if trade.direction == "LONG" else -1.0
    trade.pnl = (trade.exit_px - trade.entry_px) * direction * trade.size


def _persist(symbol, tf, trades):
    """Replace this pairing's rows, then write the fresh set.

    A simulation is a full replay of one (symbol, tf) over the stored bars,
    so its rows are a replacement, not an increment. Without clearing first,
    every run appends a duplicate batch and any reader (guard #3, the report
    from the table) double-counts. Scoped to this pairing so other
    instruments/timeframes are untouched.

    `trades` has a FK to `signals`, so child rows are cleared first. Failures
    are non-fatal.
    """
    try:
        with store.connect() as conn:
            conn.execute(
                "DELETE FROM trades WHERE symbol = ? AND tf = ?", (symbol, tf))
            conn.execute(
                "DELETE FROM signals WHERE symbol = ? AND tf = ? "
                "AND source = 'ledger'", (symbol, tf))
            for trade in trades:
                cur = conn.execute(
                    "INSERT INTO signals (ts, symbol, tf, direction, reason, "
                    "features_json, confidence, source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (int(_epoch(trade.entry_ts)), symbol, tf, trade.direction,
                     f"ledger entry ({trade.exit_reason})", None,
                     trade.confidence, "ledger"),
                )
                signal_id = cur.lastrowid
                trade.signal_id = signal_id
                conn.execute(
                    "INSERT INTO trades (signal_id, entry_ts, entry_px, "
                    "exit_ts, exit_px, size, pnl, spread, slippage, "
                    "exit_reason, symbol, tf, prior_status, cost_version) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    trade.to_row(),
                )
            conn.commit()
    except Exception:  # noqa: BLE001 - the DB must never break a simulation
        pass


def _epoch(ts):
    """Index entry -> epoch seconds (ints acceptable as-is)."""
    try:
        return int(ts.timestamp())
    except AttributeError:
        return int(ts)


# -- reporting -------------------------------------------------------------

def stats(trades, only_counted=False):
    """Aggregate stats for a list of completed trades.

    `only_counted=True` drops trades whose pattern prior was not
    informative (prior_status not NULL), so every figure describes the
    sample Guard #3 is allowed to judge rather than one polluted by
    signals that never had measurable evidence behind them.
    """
    if only_counted:
        trades = [t for t in trades if getattr(t, "prior_status", None) is None]
    n = len(trades)
    wins = [t.pnl for t in trades if t.pnl is not None and t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl is not None and t.pnl <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    net = sum(t.pnl for t in trades if t.pnl is not None)

    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    else:
        profit_factor = float("inf") if gross_win > 0 else 0.0

    # Max drawdown over the equity curve, in P&L units.
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        if t.pnl is None:
            continue
        equity += t.pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    lo, hi = wilson_interval(len(wins), n) if n else (0.0, 1.0)
    return {
        "n": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / n) if n else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "profit_factor": profit_factor,
        "avg_pnl": (net / n) if n else 0.0,
        "net_pnl": net,
        "max_drawdown": max_dd,
    }


def _ordered_pnls(trades, counted_only=True):
    """P&L list ordered by exit time then id/signal_id (see counted_pnls).

    Ordering is load-bearing for the expectancy verdict's positional half
    split; see counted_pnls. Ties on exit_ts are broken deterministically.
    """
    if counted_only:
        picks = [t for t in trades if getattr(t, "prior_status", None) is None]
    else:
        picks = list(trades)

    def _key(t):
        return (t.exit_ts or 0,
                getattr(t, "id", None) or getattr(t, "signal_id", 0) or 0)

    picks.sort(key=_key)
    return [t.pnl for t in picks if t.pnl is not None]


def counted_pnls(trades):
    """P&L of the counted trades, ordered by exit time then id.

    Counted = prior_status is None (the sample Guard #3 may judge). Ordering
    by (exit_ts, id) is load-bearing: the expectancy verdict splits this
    sequence positionally into halves, and "first half by time" is only
    meaningful if the sequence is time-ordered. Ties on exit_ts are broken
    by id so the split - and therefore the verdict - is deterministic across
    runs. Do not reorder this without re-checking the half-sample logic.
    """
    return _ordered_pnls(trades, counted_only=True)


def edge_verdict(st, pnls=None, min_trades=MIN_TRADES):
    """YES / NO / INSUFFICIENT SAMPLE for whether the edge is real.

    The gating criterion is per-trade expectancy (see expectancy_verdict):
    the mean net P&L per trade must have a bootstrap 95% CI clear of zero
    on the full sample AND on each time-ordered half. Win rate is reported
    as a secondary readout only - it does not drive the verdict, because a
    low-win-rate/high-payoff system can be net profitable and a win-rate
    gate would wrongly reject it.

    `pnls` is the time-ordered (by exit) list of counted trade P&Ls. When it
    is None the trade-level detail is unavailable and the verdict degrades
    to INSUFFICIENT SAMPLE rather than guessing from aggregates.
    """
    if pnls is None:
        return "INSUFFICIENT SAMPLE", "no trade-level P&L supplied"
    return expectancy_verdict(pnls, min_trades=min_trades)


def print_report(symbol, tf, trades, source, stop_mode=STOP_STRUCTURAL):
    counted = [t for t in trades
               if getattr(t, "prior_status", None) is None]
    n_no_prior = sum(1 for t in trades
                     if getattr(t, "prior_status", None) == PRIOR_NO_SAMPLE)
    n_straddles = sum(1 for t in trades
                      if getattr(t, "prior_status", None) == PRIOR_CI_STRADDLES)

    st = stats(trades, only_counted=True)
    pnls = counted_pnls(trades)
    label, detail = edge_verdict(st, pnls)

    print(f"\nForexOrb paper ledger - {symbol} {tf}")
    print(f"  source        : {source}")
    print(f"  pairing       : {symbol} {tf} (guard #3 measures this pair alone)")
    print(f"  fill model    : next-bar open, half-spread {HALF_SPREAD}, "
          f"slippage {SLIPPAGE}")
    round_trip = 2 * HALF_SPREAD + SLIPPAGE
    print(f"  cost / trade  : {round_trip:.2f} USD round trip "
          f"({(round_trip / TYPICAL_GOLD_PRICE) * 100:.3f}% of a "
          f"~${TYPICAL_GOLD_PRICE:,.0f} gold price)")
    print(f"  stop mode     : {stop_mode}")
    print(f"  max hold      : {MAX_HOLD_BARS} bars")
    print(f"  prior horizon : +{PRIOR_HORIZON} bars, min sample "
          f"{PRIOR_MIN_SAMPLE} (causal, measured at each signal bar)")
    print(f"  trades        : {len(trades)} total  "
          f"({len(counted)} counted, {n_no_prior} no_prior, "
          f"{n_straddles} ci_straddles)")
    print(f"  counted       : {st['n']}  "
          f"({st['wins']} win / {st['losses']} loss)")

    if st["n"] == 0:
        print("\n  No trades counted. Nothing to report.\n")
        return

    pf = st["profit_factor"]
    pf_text = "n/a (no losses)" if pf == float("inf") else f"{pf:.2f}"
    print(f"  win rate      : {st['win_rate']:.1%}  "
          f"95% CI [{st['ci_low']:.1%}, {st['ci_high']:.1%}]  "
          f"-- informational, not gating")
    print(f"  profit factor : {pf_text}")
    print(f"  avg P&L       : {st['avg_pnl']:+.2f}")
    print(f"  net P&L       : {st['net_pnl']:+.2f}")
    print(f"  max drawdown  : {st['max_drawdown']:.2f}")

    by_reason = {}
    for t in trades:
        if not t.exit_reason:
            continue
        cell = by_reason.setdefault(t.exit_reason,
                                    {"n": 0, "wins": 0, "net": 0.0})
        cell["n"] += 1
        if t.pnl is not None:
            cell["net"] += t.pnl
            if t.pnl > 0:
                cell["wins"] += 1
    if by_reason:
        print("  exits by reason:")
        for reason in sorted(by_reason):
            cell = by_reason[reason]
            rate = cell["wins"] / cell["n"] if cell["n"] else 0.0
            print(f"    {reason:<16} n={cell['n']:<5} "
                  f"win={rate:.1%}  net={cell['net']:+.2f}")

    print(f"\n  Edge distinguishable from zero: {label}")
    print(f"    ({detail})")
    if label == "INSUFFICIENT SAMPLE":
        print("    Do not trade this. Collect more signals first.")
    _print_guard3_view(st, trades)
    print("  Paper only. Fills are simulated; no order was sent.\n")


def _print_guard3_view(st_filtered, trades):
    """Show the filtered and unfiltered Guard #3 views side by side.

    The filter is meant to refine the sample, not to flip a verdict. Seeing
    the unfiltered columns next to it is what makes that checkable: if the
    two disagree on YES/NO, the filter logic is suspect, not the edge real.
    """
    st_all = stats(trades)
    pnls_all = _ordered_pnls(trades, counted_only=False)
    label_all, _detail = edge_verdict(st_all, pnls_all)
    pnls_filt = counted_pnls(trades)
    label_filt, _detail = edge_verdict(st_filtered, pnls_filt)

    # The verdict is expectancy-based, so show the expectancy statistic it
    # was computed from (mean per trade + bootstrap CI), not the win-rate
    # Wilson interval - otherwise the printed CI would not match the test.
    def _fmt(pnls):
        if not pnls:
            return "mean n/a"
        lo, hi = expectancy_interval(pnls)
        return (f"mean {sum(pnls) / len(pnls):+.2f}  "
                f"CI=[{lo:+.2f}, {hi:+.2f}]")

    print("\n  Guard #3 (filtered):")
    print(f"    n_counted={st_filtered['n']}  "
          f"net={st_filtered['net_pnl']:+.2f}  "
          f"{_fmt(pnls_filt)}  "
          f"verdict={label_filt}")
    print("  Guard #3 (unfiltered):")
    print(f"    n={st_all['n']}  net={st_all['net_pnl']:+.2f}  "
          f"{_fmt(pnls_all)}  "
          f"verdict={label_all}")
    if label_all != label_filt:
        print("    NOTE: filtered and unfiltered verdicts differ. The filter "
              "is meant to refine the sample, not change the verdict - "
              "investigate the filter logic before trusting either.")
    excluded = st_all["n"] - st_filtered["n"]
    share = (excluded / st_all["n"] * 100.0) if st_all["n"] else 0.0
    print(f"    filter dropped {excluded} of {st_all['n']} trades "
          f"({share:.0f}%) as not informed by a measurable prior")


def load_bars(symbol, tf, prefer="mt5"):
    """Load bars from SQLite first, network only if empty (as backtest.py)."""
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT ts, o, h, l, c FROM bars WHERE symbol = ? AND tf = ? "
            "ORDER BY ts ASC",
            (symbol, tf),
        ).fetchall()

    if rows:
        import pandas as pd
        index = pd.to_datetime([r["ts"] for r in rows], unit="s", utc=True)
        frame = pd.DataFrame(
            {"Open": [r["o"] for r in rows],
             "High": [r["h"] for r in rows],
             "Low": [r["l"] for r in rows],
             "Close": [r["c"] for r in rows]},
            index=index,
        )
        frame.index.name = "time"
        return frame, "sqlite"

    frame = bars_mod.fetch(symbol, tf, n=5000, prefer=prefer)
    return frame, "network"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Paper-trading ledger for ForexOrb pattern signals.")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--tf", default="15m",
                        choices=sorted(config.TIMEFRAMES))
    parser.add_argument("--prefer", default="mt5",
                        choices=("mt5", "yfinance"))
    parser.add_argument("--max-hold", type=int, default=MAX_HOLD_BARS)
    parser.add_argument("--report", action="store_true",
                        help="print the aggregate report")
    parser.add_argument("--json", metavar="PATH",
                        help="write the trade list and stats as JSON")
    parser.add_argument("--no-persist", action="store_true",
                        help="simulate without writing to the database")
    parser.add_argument("--stop-mode", default=STOP_STRUCTURAL,
                        choices=STOP_MODES,
                        help="stop placement: structural (pattern level), "
                             "atr (1.5x ATR14), or none")
    args = parser.parse_args(argv)

    frame, source = load_bars(args.symbol, args.tf, prefer=args.prefer)
    if frame is None or len(frame) <= patterns.WARMUP + 1:
        stored = 0 if frame is None else len(frame)
        print(f"not enough bars for {args.symbol} {args.tf}: {stored}",
              file=sys.stderr)
        return 2

    trades = simulate(frame, symbol=args.symbol, tf=args.tf,
                      max_hold=args.max_hold, persist=not args.no_persist,
                      stop_mode=args.stop_mode)

    if args.report or not args.json:
        print_report(args.symbol, args.tf, trades, source,
                     stop_mode=args.stop_mode)

    if args.json:
        st = stats(trades)
        label, detail = edge_verdict(st, counted_pnls(trades))
        payload = {
            "symbol": args.symbol,
            "tf": args.tf,
            "source": source,
            "max_hold": args.max_hold,
            "stop_mode": args.stop_mode,
            "half_spread": HALF_SPREAD,
            "slippage": SLIPPAGE,
            "stats": st,
            "verdict": label,
            "verdict_detail": detail,
            "trades": [
                {"direction": t.direction, "confidence": t.confidence,
                 "symbol": t.symbol, "tf": t.tf,
                 "entry_ts": _epoch(t.entry_ts), "entry_px": t.entry_px,
                 "exit_ts": _epoch(t.exit_ts), "exit_px": t.exit_px,
                 "size": t.size, "pnl": t.pnl, "exit_reason": t.exit_reason,
                 "invalidation": t.invalidation}
                for t in trades
            ],
        }
        d = os.path.dirname(args.json)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        print(f"  wrote {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
