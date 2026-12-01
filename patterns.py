"""Deterministic candlestick pattern detectors for ForexOrb.

Pure geometry over OHLC arrays: no indicators, no ML, no lookahead. A
detector at index i reads only bars up to and including i, which is what
makes the same code safe to run live and to replay over history. If a
detector ever peeks forward, every backtest number downstream is fiction.

Each detector takes (o, h, l, c, i) as numpy float arrays and returns a dict
of measured geometry, or None when the shape does not match. detect_all()
wraps them into (name, features) pairs.

  names = patterns.detect_all(o, h, l, c, i)

Trend context: hammer and hanging_man are the *same shape*, distinguished
only by the market that precedes them; inverted_hammer and shooting_star
likewise. So a close-to-close comparison over TREND_LOOKBACK bars is a
prerequisite, not a decoration. It is a plain lookback comparison, not a
named indicator.
"""

import numpy as np

TOL_BPS = 5.0          # "nearly equal" price tolerance, basis points
TREND_LOOKBACK = 10    # bars compared to classify up/down context

DOJI_BODY = 0.10       # body <= 10% of range
SMALL_BODY = 0.30      # upper bound for a small body (spinning top, stars)
MARUBOZU_BODY = 0.90   # body >= 90% of range
LONG_WICK = 2.0        # wick >= 2x body
TINY_WICK = 0.20       # opposite wick <= 20% of range
HALF_BODY = 0.50       # midpoint-of-body threshold for star/piercing patterns

# A detector reading the last few bars needs that many bars to exist.
WARMUP = TREND_LOOKBACK + 2


BULLISH = frozenset({
    "bullish_engulfing", "hammer", "inverted_hammer", "dragonfly_doji",
    "marubozu_bull", "bullish_harami", "tweezer_bottom", "morning_star",
    "three_white_soldiers", "piercing_line",
})

BEARISH = frozenset({
    "bearish_engulfing", "hanging_man", "shooting_star", "gravestone_doji",
    "marubozu_bear", "bearish_harami", "tweezer_top", "evening_star",
    "three_black_crows", "dark_cloud_cover",
})

# Shape-only patterns: no directional bias, so the backtester measures them
# as context rather than scoring them.
NEUTRAL = frozenset({"doji", "spinning_top", "inside_bar", "outside_bar"})

DIRECTIONAL = tuple(sorted(BULLISH | BEARISH))


def _p(o, h, l, c, i):
    """Body, range, upper wick, lower wick at bar i, as plain floats.

    Floats matter: these values end up in features_json and in the backtest
    report, and numpy scalars are not JSON-serialisable.
    """
    body = float(abs(c[i] - o[i]))
    rng = float(h[i] - l[i])
    upper = float(h[i] - max(o[i], c[i]))
    lower = float(min(o[i], c[i]) - l[i])
    return body, rng, upper, lower


def _trend(c, i, lookback=TREND_LOOKBACK):
    """-1 / 0 / +1 for the direction of the last `lookback` closes."""
    j = i - lookback
    if j < 0:
        return 0
    if c[i] > c[j]:
        return 1
    if c[i] < c[j]:
        return -1
    return 0


def _ratio(part, whole):
    return float(part / whole) if whole > 0 else 0.0


# -- two-bar patterns ------------------------------------------------------

def _bullish_engulfing(o, h, l, c, i):
    if i < 1 or not (c[i - 1] < o[i - 1] and c[i] > o[i]):
        return None
    if not (c[i] > o[i - 1] and o[i] < c[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    prev_body = float(abs(c[i - 1] - o[i - 1]))
    return {"body_ratio": _ratio(body, rng),
            "engulf_ratio": _ratio(body, prev_body),
            "trend": _trend(c, i)}


def _bearish_engulfing(o, h, l, c, i):
    if i < 1 or not (c[i - 1] > o[i - 1] and c[i] < o[i]):
        return None
    if not (c[i] < o[i - 1] and o[i] > c[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    prev_body = float(abs(c[i - 1] - o[i - 1]))
    return {"body_ratio": _ratio(body, rng),
            "engulf_ratio": _ratio(body, prev_body),
            "trend": _trend(c, i)}


def _piercing_line(o, h, l, c, i):
    if i < 1 or not (c[i - 1] < o[i - 1] and c[i] > o[i]):
        return None
    if not (o[i] < c[i - 1]):
        return None
    mid = (o[i - 1] + c[i - 1]) / 2.0
    if not (c[i] > mid and c[i] < o[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng), "trend": _trend(c, i)}


def _dark_cloud_cover(o, h, l, c, i):
    if i < 1 or not (c[i - 1] > o[i - 1] and c[i] < o[i]):
        return None
    if not (o[i] > c[i - 1]):
        return None
    mid = (o[i - 1] + c[i - 1]) / 2.0
    if not (c[i] < mid and c[i] > o[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng), "trend": _trend(c, i)}


def _bullish_harami(o, h, l, c, i):
    if i < 1:
        return None
    prev_body, prev_rng, _, _ = _p(o, h, l, c, i - 1)
    if prev_rng <= 0 or prev_body < SMALL_BODY * prev_rng:
        return None
    if not (c[i - 1] < o[i - 1] and c[i] > o[i]):
        return None
    if not (o[i] > c[i - 1] and c[i] < o[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng),
            "prev_body_ratio": _ratio(prev_body, prev_rng),
            "trend": _trend(c, i)}


def _bearish_harami(o, h, l, c, i):
    if i < 1:
        return None
    prev_body, prev_rng, _, _ = _p(o, h, l, c, i - 1)
    if prev_rng <= 0 or prev_body < SMALL_BODY * prev_rng:
        return None
    if not (c[i - 1] > o[i - 1] and c[i] < o[i]):
        return None
    if not (o[i] < c[i - 1] and c[i] > o[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng),
            "prev_body_ratio": _ratio(prev_body, prev_rng),
            "trend": _trend(c, i)}


def _tweezer_bottom(o, h, l, c, i):
    if i < 1 or not (c[i] > o[i]):
        return None
    tol = TOL_BPS / 10000.0 * float(c[i])
    if abs(l[i] - l[i - 1]) > tol:
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng),
            "match_tol": tol if tol > 0 else 0.0,
            "trend": _trend(c, i)}


def _tweezer_top(o, h, l, c, i):
    if i < 1 or not (c[i] < o[i]):
        return None
    tol = TOL_BPS / 10000.0 * float(c[i])
    if abs(h[i] - h[i - 1]) > tol:
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    return {"body_ratio": _ratio(body, rng),
            "match_tol": tol if tol > 0 else 0.0,
            "trend": _trend(c, i)}


# -- single-bar patterns ---------------------------------------------------

def _hammer(o, h, l, c, i):
    return _pin(o, h, l, c, i, lower=True, direction=-1)


def _hanging_man(o, h, l, c, i):
    return _pin(o, h, l, c, i, lower=True, direction=1)


def _inverted_hammer(o, h, l, c, i):
    return _pin(o, h, l, c, i, lower=False, direction=-1)


def _shooting_star(o, h, l, c, i):
    return _pin(o, h, l, c, i, lower=False, direction=1)


def _pin(o, h, l, c, i, lower, direction):
    """Shared shape test for the four pin-bar variants.

    `lower` picks which wick must be long; `direction` is the trend context
    the shape must appear in (-1 falling, +1 rising).
    """
    if i < 1:
        return None
    body, rng, upper, low = _p(o, h, l, c, i)
    if body <= 0 or rng <= 0:
        return None
    wick, opposite = (low, upper) if lower else (upper, low)
    if wick < LONG_WICK * body or opposite > TINY_WICK * rng:
        return None
    if _trend(c, i) != direction:
        return None
    return {"body_ratio": _ratio(body, rng),
            "wick_ratio": _ratio(wick, rng),
            "trend": direction}


def _doji(o, h, l, c, i):
    body, rng, _, _ = _p(o, h, l, c, i)
    if rng <= 0 or body > DOJI_BODY * rng:
        return None
    return {"body_ratio": _ratio(body, rng)}


def _dragonfly_doji(o, h, l, c, i):
    body, rng, upper, low = _p(o, h, l, c, i)
    if rng <= 0 or body > DOJI_BODY * rng:
        return None
    if upper > TINY_WICK * rng or low < HALF_BODY * rng:
        return None
    return {"body_ratio": _ratio(body, rng), "wick_ratio": _ratio(low, rng)}


def _gravestone_doji(o, h, l, c, i):
    body, rng, upper, low = _p(o, h, l, c, i)
    if rng <= 0 or body > DOJI_BODY * rng:
        return None
    if low > TINY_WICK * rng or upper < HALF_BODY * rng:
        return None
    return {"body_ratio": _ratio(body, rng), "wick_ratio": _ratio(upper, rng)}


def _spinning_top(o, h, l, c, i):
    body, rng, upper, low = _p(o, h, l, c, i)
    if rng <= 0 or not (DOJI_BODY * rng < body <= SMALL_BODY * rng):
        return None
    if upper < TINY_WICK * rng or low < TINY_WICK * rng:
        return None
    return {"body_ratio": _ratio(body, rng)}


def _marubozu_bull(o, h, l, c, i):
    body, rng, _, _ = _p(o, h, l, c, i)
    if rng <= 0 or c[i] <= o[i] or body < MARUBOZU_BODY * rng:
        return None
    return {"body_ratio": _ratio(body, rng), "trend": _trend(c, i)}


def _marubozu_bear(o, h, l, c, i):
    body, rng, _, _ = _p(o, h, l, c, i)
    if rng <= 0 or c[i] >= o[i] or body < MARUBOZU_BODY * rng:
        return None
    return {"body_ratio": _ratio(body, rng), "trend": _trend(c, i)}


def _inside_bar(o, h, l, c, i):
    if i < 1 or not (h[i] <= h[i - 1] and l[i] >= l[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    prev_rng = float(h[i - 1] - l[i - 1])
    return {"body_ratio": _ratio(body, rng),
            "containment": _ratio(rng, prev_rng),
            "trend": _trend(c, i)}


def _outside_bar(o, h, l, c, i):
    if i < 1 or not (h[i] > h[i - 1] and l[i] < l[i - 1]):
        return None
    body, rng, _, _ = _p(o, h, l, c, i)
    prev_rng = float(h[i - 1] - l[i - 1])
    return {"body_ratio": _ratio(body, rng),
            "expansion": _ratio(rng, prev_rng),
            "trend": _trend(c, i)}


# -- three-bar patterns ----------------------------------------------------

def _morning_star(o, h, l, c, i):
    return _star(o, h, l, c, i, first_bearish=True)


def _evening_star(o, h, l, c, i):
    return _star(o, h, l, c, i, first_bearish=False)


def _star(o, h, l, c, i, first_bearish):
    """Three-bar reversal: long body, small body, long body closing past the
    midpoint of the first."""
    if i < 2:
        return None
    b0, r0, _, _ = _p(o, h, l, c, i - 2)
    b1, r1, _, _ = _p(o, h, l, c, i - 1)
    b2, r2, _, _ = _p(o, h, l, c, i)
    if r0 <= 0 or r1 <= 0 or r2 <= 0:
        return None
    if b0 < SMALL_BODY * r0 or b1 > SMALL_BODY * r1 or b2 < SMALL_BODY * r2:
        return None
    mid = (o[i - 2] + c[i - 2]) / 2.0
    if first_bearish:
        if not (c[i - 2] < o[i - 2] and c[i] > o[i]):
            return None
        if not c[i] > mid:
            return None
    else:
        if not (c[i - 2] > o[i - 2] and c[i] < o[i]):
            return None
        if not c[i] < mid:
            return None
    return {"body_ratio": _ratio(b2, r2),
            "middle_body_ratio": _ratio(b1, r1),
            "trend": _trend(c, i)}


def _three_white_soldiers(o, h, l, c, i):
    return _three_soldiers(o, h, l, c, i, bullish=True)


def _three_black_crows(o, h, l, c, i):
    return _three_soldiers(o, h, l, c, i, bullish=False)


def _three_soldiers(o, h, l, c, i, bullish):
    """Three consecutive same-direction bars, each closing beyond the last.

    Also requires each bar to open inside the previous bar's body, which is
    what separates a genuine run from three unrelated bars in a row.
    """
    if i < 2:
        return None
    bodies = []
    for j in range(i - 2, i + 1):
        b, r, _, _ = _p(o, h, l, c, j)
        if r <= 0 or b < HALF_BODY * r:
            return None
        bodies.append(_ratio(b, r))

    if bullish:
        if not all(c[j] > o[j] for j in range(i - 2, i + 1)):
            return None
        if not (c[i] > c[i - 1] > c[i - 2]):
            return None
        opens_inside = all(o[j] > o[j - 1] and o[j] < c[j - 1]
                           for j in range(i - 1, i + 1))
    else:
        if not all(c[j] < o[j] for j in range(i - 2, i + 1)):
            return None
        if not (c[i] < c[i - 1] < c[i - 2]):
            return None
        opens_inside = all(o[j] < o[j - 1] and o[j] > c[j - 1]
                           for j in range(i - 1, i + 1))

    if not opens_inside:
        return None
    return {"body_ratio": bodies[-1],
            "min_body_ratio": min(bodies),
            "trend": _trend(c, i)}


DETECTORS = (
    ("bullish_engulfing", _bullish_engulfing),
    ("bearish_engulfing", _bearish_engulfing),
    ("piercing_line", _piercing_line),
    ("dark_cloud_cover", _dark_cloud_cover),
    ("bullish_harami", _bullish_harami),
    ("bearish_harami", _bearish_harami),
    ("tweezer_bottom", _tweezer_bottom),
    ("tweezer_top", _tweezer_top),
    ("hammer", _hammer),
    ("hanging_man", _hanging_man),
    ("inverted_hammer", _inverted_hammer),
    ("shooting_star", _shooting_star),
    ("doji", _doji),
    ("dragonfly_doji", _dragonfly_doji),
    ("gravestone_doji", _gravestone_doji),
    ("spinning_top", _spinning_top),
    ("marubozu_bull", _marubozu_bull),
    ("marubozu_bear", _marubozu_bear),
    ("inside_bar", _inside_bar),
    ("outside_bar", _outside_bar),
    ("morning_star", _morning_star),
    ("evening_star", _evening_star),
    ("three_white_soldiers", _three_white_soldiers),
    ("three_black_crows", _three_black_crows),
)

NAMES = tuple(name for name, _ in DETECTORS)

assert set(NAMES) == set(BULLISH) | set(BEARISH) | set(NEUTRAL), \
    "BULLISH/BEARISH/NEUTRAL must classify every registered detector"


def detect_all(o, h, l, c, i):
    """Return [(name, features), ...] for every pattern matching at bar i.

    Deterministic and lookahead-free: only bars 0..i are read.
    """
    if i < 1 or i >= len(c) or h[i] <= l[i]:
        return []

    found = []
    for name, detector in DETECTORS:
        try:
            features = detector(o, h, l, c, i)
        except (IndexError, ZeroDivisionError, ValueError):
            continue
        if features is not None:
            # Attach the structural invalidation level here, where the
            # arrays are in hand. Detectors stay pure geometry; consumers
            # downstream (engine -> ledger) only see features.
            features = dict(features)
            features["invalidation"] = invalidation_level(name, o, h, l, c, i)
            found.append((name, features))
    return found


def bias_of(name):
    """+1 bullish, -1 bearish, 0 for shape-only patterns."""
    if name in BULLISH:
        return 1
    if name in BEARISH:
        return -1
    return 0


# Patterns that carry a natural invalidation level, and which side of the
# pattern that level comes from. Only families with a real structural level
# are listed; everything else gets None rather than an invented number.
#   "prev_low"  -> low of the previous (engulfed/mother) bar
#   "prev_high" -> high of the previous (engulfed/mother) bar
#   "own_low"   -> this bar's low  (lower-wick pins)
#   "own_high"  -> this bar's high (upper-wick pins)
_INVALIDATION_SIDE = {
    # Bullish engulfing: the level that proves the read wrong is the low of
    # the candle that was engulfed (the previous bar).
    "bullish_engulfing": "prev_low",
    "bearish_engulfing": "prev_high",
    # Pin bars and single-bar wick reversals: the wick extreme is the level.
    "hammer": "own_low",
    "inverted_hammer": "own_low",
    "hanging_man": "own_low",
    "shooting_star": "own_high",
    # Doji variants with a dominant wick, same idea.
    "dragonfly_doji": "own_low",
    "gravestone_doji": "own_high",
    # Harami: the mother (previous) bar's range bounds the setup.
    "bullish_harami": "prev_low",
    "bearish_harami": "prev_high",
    # Tweezers: the matched wick is the level.
    "tweezer_bottom": "own_low",
    "tweezer_top": "own_high",
    # Inside bar: the mother bar's range, whose break invalidates.
    "inside_bar": "prev_low",
    "outside_bar": "prev_low",
}


def invalidation_level(name, o, h, l, c, i):
    """Structural invalidation price for `name` at bar i, or None.

    Returns the price that, if traded through, proves the pattern read
    wrong. None means the pattern has no natural level - callers must treat
    that as "no invalidation", not substitute a guess. Reads only bars <= i.
    """
    side = _INVALIDATION_SIDE.get(name)
    if side is None:
        return None
    if i < 1:
        return None
    try:
        if side == "prev_low":
            return float(l[i - 1])
        if side == "prev_high":
            return float(h[i - 1])
        if side == "own_low":
            return float(l[i])
        if side == "own_high":
            return float(h[i])
    except IndexError:
        return None
    return None


def as_arrays(frame):
    """Convert an OHLC DataFrame into the float arrays detectors expect."""
    return (
        np.asarray(frame["Open"], dtype=float),
        np.asarray(frame["High"], dtype=float),
        np.asarray(frame["Low"], dtype=float),
        np.asarray(frame["Close"], dtype=float),
    )
