"""Shared signal evaluation for ForexOrb.

THE invariant of this project: `evaluate()` is the only place that decides
what a signal is. The live loop calls it, the backtester replays it, and the
auto-scanner annotates its output. If a second copy of this logic ever
appears, the backtest stops describing the live system and starts describing
a system that does not exist.

Lookahead discipline: `evaluate(bars, i)` reads bars 0..i and nothing else.
Forward returns are the caller's business (backtest.py, ledger.py).

  signal = engine.evaluate(bars, i)
  if signal: ...
"""

from collections import OrderedDict
from dataclasses import dataclass, field

import patterns


@dataclass(frozen=True)
class Signal:
    """One evaluated bar. `confidence` is a 1-5 conviction score."""

    bar_index: int
    direction: str            # "LONG" or "SHORT"
    reason: str
    pattern_names: tuple
    confidence: int
    features: dict = field(default_factory=dict)
    # Every pattern seen at this bar, including shape-only ones the signal
    # ignored. Consumers that measure rather than trade (backtest, RAG)
    # want the full picture, not just the traded subset.
    detected: tuple = ()
    # Price that would prove this read wrong, from the strongest contributing
    # pattern's own structure. None when no contributing pattern has a
    # natural level - never an invented number. The ledger exits on it.
    invalidation: float | None = None

    @property
    def is_long(self):
        return self.direction == "LONG"


def _weight(features):
    """Conviction contributed by a single pattern's geometry, 0.0-1.0.

    Deliberately simple and inspectable: a pattern with a fatter body
    relative to its range is a less ambiguous shape, so it counts for more.
    This is a tie-breaker, not a model.
    """
    body = features.get("body_ratio")
    if body is None:
        return 0.5
    return max(0.0, min(1.0, float(body)))


def signal_from_patterns(detected, i, min_patterns=1, require_agreement=True):
    """Turn an already-detected pattern list into a Signal, or None.

    This is the decision point: everything upstream only reports shapes,
    and everything downstream only consumes Signals. The backtester calls
    this with the list it already computed for its own attribution, so a
    bar is never detected twice and the two consumers cannot disagree.

    A bar signals when its patterns are directionally consistent. With
    `require_agreement` (the default), opposing bullish and bearish
    patterns at the same bar cancel: a bar that is simultaneously a hammer
    and a shooting star is noise, not a setup.
    """
    if len(detected) < min_patterns:
        return None

    bull = [f for f in detected if patterns.bias_of(f[0]) > 0]
    bear = [f for f in detected if patterns.bias_of(f[0]) < 0]

    if require_agreement and bull and bear:
        return None

    if bull and not bear:
        direction, side = "LONG", bull
    elif bear and not bull:
        direction, side = "SHORT", bear
    else:
        return None

    names = tuple(name for name, _ in side)
    weight = sum(_weight(features) for _, features in side) / len(side)

    # Conviction: agreement across patterns plus shape quality. Capped at 5
    # so the ledger's sizing table stays bounded.
    confidence = 1 + min(3, len(side) - 1) + (1 if weight >= 0.6 else 0)
    confidence = max(1, min(5, confidence))

    features = OrderedDict()
    for name, payload in side:
        features[name] = payload

    reason = (f"{len(side)} {direction.lower()} pattern(s): "
              f"{', '.join(names)}")

    return Signal(
        bar_index=i,
        direction=direction,
        reason=reason,
        pattern_names=names,
        confidence=confidence,
        features=dict(features),
        detected=tuple(detected),
        invalidation=_invalidation_for(side, direction),
    )


def _invalidation_for(side, direction):
    """Combine the contributing patterns' levels into one, or None.

    A LONG is invalidated by a break below a level, so the TIGHTEST (highest)
    level among the contributors is the one that would be hit first and is
    therefore the honest choice; a SHORT takes the lowest. Patterns with no
    level contribute nothing. All-None returns None.
    """
    levels = [payload.get("invalidation") for _name, payload in side
              if payload.get("invalidation") is not None]
    if not levels:
        return None
    return max(levels) if direction == "LONG" else min(levels)


def evaluate(bars, i, min_patterns=1, require_agreement=True):
    """Detect patterns on bar `i` and return a Signal, or None.

    The live loop's entry point. Reads only bars 0..i. Safe to call on
    every bar of a history; callers that already have the arrays and the
    detected list should call signal_from_patterns() instead.
    """
    if i < patterns.WARMUP or i >= len(bars):
        return None

    o, h, l, c = patterns.as_arrays(bars)
    found = patterns.detect_all(o, h, l, c, i)
    return signal_from_patterns(found, i, min_patterns=min_patterns,
                                require_agreement=require_agreement)


def evaluate_series(bars, start=None, end=None, **kwargs):
    """Yield (timestamp, Signal) for every signal bar in the range.

    The backtester's entry point and the live loop's per-bar call share this
    implementation, so a historical replay and a live run cannot drift.
    """
    first = patterns.WARMUP if start is None else max(start, patterns.WARMUP)
    last = len(bars) if end is None else min(end, len(bars))

    for i in range(first, last):
        signal = evaluate(bars, i, **kwargs)
        if signal is not None:
            yield bars.index[i], signal
