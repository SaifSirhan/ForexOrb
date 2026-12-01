"""Retrieval over the stored bar history for ForexOrb.

Grounds the model in this project's own base rates instead of letting it
guess from chart pixels. For the pattern(s) that fired on the most recent
closed bar of a symbol+timeframe, it measures how that same pattern name
resolved historically and returns a short system message citing the hit
rate with a Wilson 95% confidence interval.

This is not prediction. The model cites the data; it does not extrapolate
from it. Nothing here looks at bars after the occurrence it is scoring, and
occurrences too close to the end of the series are dropped rather than
scored with an outcome that has not happened yet.

  block = rag.retrieve("GC=F", "1h")
  if block:
      messages.insert(1, {"role": "system", "content": block})

Design rules, deliberate:
  - patterns are matched by NAME, never by feature-vector similarity;
    that would be overfitting dressed as retrieval
  - the Wilson interval is ledger.wilson_interval(), imported, not
    reimplemented, so a base rate here and a CI there cannot drift
  - results are cached in memory only, keyed on the newest bar's timestamp
    and the set of pattern names; the bars table stays the source of truth
  - retrieve() never raises; every failure returns "" so the send path and
    the scanner behave exactly as they did before this module existed
"""

import numpy as np

import config
import ledger
import patterns
import store

# Forward horizons, in bars, from the occurrence bar. All are <= the
# ledger's MAX_HOLD_BARS, so a horizon can never outrun the strategy's own
# holding limit. A separate number here would let RAG describe an outcome
# the ledger is not allowed to hold for.
HORIZONS = (1, 4, 12)

# The longest horizon, used to exclude the tail of the series whose forward
# outcomes are not yet observable. Occurrences within this many bars of the
# end are dropped: scoring them would be lookahead.
MAX_FORWARD_HORIZON = max(HORIZONS)

# Below this many historical occurrences a rate is not reported. Saying
# "insufficient sample" is honest; quoting a percentage off 6 observations
# is not.
MIN_SAMPLE = 30

# Bars below which the module refuses to speak at all. A 200-bar history
# cannot contain 30 occurrences of anything worth measuring.
MIN_BARS = 200

# In-memory only. Key: (symbol, tf, latest_bar_ts, tuple(sorted(names))).
# Value: the formatted block. A new bar or a changed pattern set misses the
# key and forces a recompute; the bars table is never duplicated here.
_CACHE = {}
# Companion tier keyed (symbol, tf, latest_bar_ts) -> names, so a repeat
# call for an unchanged bar can rebuild the full key without re-detecting
# patterns over the whole window. See _build.
_NAME_CACHE = {}
_CACHE_MAX = 32
_logged_error = False


def _log_once(msg):
    """Log a single retrieval failure per process, then stay quiet."""
    global _logged_error
    if not _logged_error:
        _logged_error = True
        print(f"[rag] {msg}", flush=True)


def _load_bars(symbol, tf, lookback_bars):
    """Newest `lookback_bars` rows for symbol+tf as ascending float arrays.

    Queries DESC then reverses so the window is the most recent bars, which
    is what "the current setup" means. Returns None when the table has
    nothing for this pairing.
    """
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT ts, o, h, l, c FROM bars WHERE symbol = ? AND tf = ? "
            "ORDER BY ts DESC LIMIT ?",
            (symbol, tf, int(lookback_bars)),
        ).fetchall()
    if not rows:
        return None

    rows = list(reversed(rows))
    ts = np.array([r["ts"] for r in rows], dtype="int64")
    o = np.array([r["o"] for r in rows], dtype=float)
    h = np.array([r["h"] for r in rows], dtype=float)
    l = np.array([r["l"] for r in rows], dtype=float)
    c = np.array([r["c"] for r in rows], dtype=float)
    return ts, o, h, l, c


def _latest_ts(symbol, tf):
    """Newest stored bar timestamp for symbol+tf, or None.

    A one-row aggregate, used to validate the cache before paying for the
    full bar window. The cache key is built on this value, so if it has not
    moved then the current bar has not closed and nothing can have changed.
    """
    with store.connect() as conn:
        row = conn.execute(
            "SELECT MAX(ts) AS ts FROM bars WHERE symbol = ? AND tf = ?",
            (symbol, tf),
        ).fetchone()
    if row is None or row["ts"] is None:
        return None
    return int(row["ts"])


def _occurrences(o, h, l, c, name, last_observable):
    """Indices where pattern `name` fired, up to and including last_observable.

    `last_observable` is the last bar whose forward outcomes all exist.
    Scanning stops there so no occurrence is scored past the data. Matched
    by name only - see the module docstring.
    """
    hits = []
    start = patterns.WARMUP
    for j in range(start, last_observable + 1):
        for found_name, _features in patterns.detect_all(o, h, l, c, j):
            if found_name == name:
                hits.append(j)
                break
    return hits


def _outcome_stats(c, hits):
    """Per-horizon up counts, totals and average absolute move for `hits`.

    An outcome is "up" when the close h bars later is above the close at the
    occurrence bar. Distances stay in USD price units here: the tick
    conversion belongs to the reader, because an unregistered symbol has no
    tick and dividing by a guessed one is how gold ended up 1000x wider.
    """
    stats = {}
    for hz in HORIZONS:
        n_up = 0
        n_total = 0
        moves = []
        for j in hits:
            k = j + hz
            if k >= len(c):
                continue
            delta = float(c[k]) - float(c[j])
            n_total += 1
            if delta > 0:
                n_up += 1
            moves.append(abs(delta))
        avg_move = (sum(moves) / len(moves)) if moves else 0.0
        stats[hz] = {"n_up": n_up, "n_total": n_total,
                     "avg_move_usd": avg_move}
    return stats


def _format_pattern(symbol, tf, name, stats, tick=None):
    """One bullet line for `name`, e.g. the shape in the handoff spec."""
    total = stats[HORIZONS[0]]["n_total"] if HORIZONS else 0
    parts = []
    for hz in HORIZONS:
        cell = stats[hz]
        n = cell["n_total"]
        if n < MIN_SAMPLE:
            parts.append(f"+{hz} bars insufficient sample (<{MIN_SAMPLE})")
            continue
        lo, hi = ledger.wilson_interval(cell["n_up"], n)
        p = cell["n_up"] / n
        parts.append(f"+{hz} bars up {p:.0%} [{lo * 100:.0f}-{hi * 100:.0f}]")
    # The average move is only meaningful from the shortest horizon's
    # window, which is the one with the most observations; state which.
    avg_hz = HORIZONS[0]
    avg = stats[avg_hz]["avg_move_usd"]
    sign = "+" if avg >= 0 else "-"
    if tick:
        avg_text = f"Avg +{avg_hz} move: {sign}{abs(avg / tick):.1f} ticks."
    else:
        avg_text = f"Avg +{avg_hz} move: {sign}{abs(avg):.2f} USD."
    return f"- {name} (n={total}): " + ", ".join(parts) + f". {avg_text}"


def _build(symbol, tf, lookback_bars):
    """Compute the RAG block for symbol+tf, or "" when it has nothing to say.

    Raises only on unexpected programming errors; retrieve() wraps this and
    turns any failure into "".

    Caching works in two tiers so an unchanged bar costs one tiny aggregate
    query instead of re-detecting every pattern over the whole window:

      - `_CACHE` is keyed (symbol, tf, latest_bar_ts, pattern_names), the
        spec'd key, and holds the formatted block
      - `_NAME_CACHE` is keyed (symbol, tf, latest_bar_ts) and holds the
        pattern names that key produced

    On a hit in `_NAME_CACHE` with the same bar, the full key is rebuilt
    from the remembered names and served from `_CACHE` without touching the
    bar window. If the bar has advanced the entry is stale and dropped.
    """
    latest_ts = _latest_ts(symbol, tf)
    if latest_ts is None:
        return ""

    name_cache_key = (symbol, tf, latest_ts)
    remembered = _NAME_CACHE.get(name_cache_key)
    if remembered is not None:
        full_key = (symbol, tf, latest_ts, remembered)
        cached = _CACHE.get(full_key)
        if cached is not None:
            return cached

    loaded = _load_bars(symbol, tf, lookback_bars)
    if loaded is None:
        return ""
    ts, o, h, l, c = loaded

    n_bars = len(c)
    if n_bars < MIN_BARS:
        return ""

    # Patterns on the most recent closed bar - the current setup only.
    detected = patterns.detect_all(o, h, l, c, n_bars - 1)
    if not detected:
        return ""
    names = sorted({name for name, _f in detected})

    cache_key = (symbol, tf, latest_ts, tuple(names))
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    # Lookahead guard: the last bar whose outcomes at EVERY horizon exist.
    last_observable = n_bars - 1 - MAX_FORWARD_HORIZON
    if last_observable < patterns.WARMUP:
        return ""

    try:
        tick = config.tick_usd(symbol)
    except config.UnknownInstrument:
        tick = None
    lines = []
    for name in names:
        hits = _occurrences(o, h, l, c, name, last_observable)
        # Some occurrences may still sit within the last few bars of the
        # observable window for the LONGER horizons; _outcome_stats skips a
        # row when j + hz is out of range, so per-horizon totals can differ.
        stats = _outcome_stats(c, hits)
        lines.append(_format_pattern(symbol, tf, name, stats, tick))

    if not lines:
        return ""

    header = (f"Historical base rates (your own data, {symbol} {tf}, "
              f"n={n_bars}):")
    block = "\n".join([header] + lines)

    _store(cache_key, name_cache_key, tuple(names), block)
    return block


def _store(cache_key, name_cache_key, names, block):
    """Write both cache tiers, evicting wholesale when either grows too big."""
    if len(_CACHE) >= _CACHE_MAX or len(_NAME_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
        _NAME_CACHE.clear()
    _CACHE[cache_key] = block
    _NAME_CACHE[name_cache_key] = names


def retrieve(symbol, tf, lookback_bars=500):
    """Base-rate system message for the current setup, or "".

    Detects patterns on the most recent closed bar of `symbol`+`tf`, finds
    every earlier occurrence of the same pattern name over the retrieved
    history, and reports the forward outcome base rate per horizon with a
    Wilson 95% CI.

    Returns "" when there are no patterns on the current bar, too few bars,
    no historical occurrences, or on ANY error. Never raises: RAG must not
    be able to break a chat send or a scan.
    """
    try:
        return _build(symbol, tf, lookback_bars)
    except Exception as exc:  # noqa: BLE001 - retrieval must never break a send
        _log_once(f"retrieve failed: {type(exc).__name__}: {exc}")
        return ""


def clear_cache():
    """Drop the in-memory caches. For tests and for forcing a recompute."""
    _CACHE.clear()
    _NAME_CACHE.clear()
