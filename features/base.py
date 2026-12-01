"""The feature contract (ARCHITECTURE.md §5, §13).

One rule governs every module in this package: a feature value at bar `i` may
be computed from `frame[:i+1]` alone. §13 makes that rule testable —
`f.compute(df[:i+1]) == f.compute(df)[i]` for every feature and every `i` —
so `lookback` is not documentation, it is the row from which a feature becomes
defined, and the gate checks both halves: correct after, still NaN before.

Nothing in `features/` decides whether an edge is real. A p-value written here
would be a second copy of the decision, and §5 says the spine is the one place
that owns it.
"""

import inspect

import pandas as pd

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close")

REGISTRY: dict = {}


class FrameError(ValueError):
    """The frame breaks the `bars.py` contract everything downstream assumes."""


class DuplicateFeature(KeyError):
    """A feature name is already taken."""


class UnknownFeature(KeyError):
    """No feature is registered under that name."""


class MissingContext(KeyError):
    """A feature needs data the frame does not carry and `build` was not given.

    Failing here is the point: a cross-asset feature that silently returned NaN
    when its peer series was absent would look exactly like a market with no
    print, and the report could not tell the two apart.
    """


class Feature:
    """One named, lookback-stamped computation over a frame prefix."""

    __slots__ = ("name", "family", "lookback", "fn", "unit", "wants_ctx")

    def __init__(self, name, family, lookback, fn, unit=None):
        if not name:
            raise ValueError("a feature needs a name")
        if lookback < 0:
            raise ValueError(f"{name}: lookback must be >= 0, got {lookback}")
        self.name = name
        self.family = family
        self.lookback = int(lookback)
        self.fn = fn
        self.unit = unit
        self.wants_ctx = len(inspect.signature(fn).parameters) >= 2

    def compute(self, frame, ctx=None):
        out = self.fn(frame, ctx) if self.wants_ctx else self.fn(frame)
        if not isinstance(out, pd.Series):
            raise TypeError(f"{self.name}: a feature must return a Series, "
                            f"got {type(out).__name__}")
        if not out.index.equals(frame.index):
            raise ValueError(f"{self.name}: returned series is not aligned to "
                             f"the frame index ({len(out)} rows vs {len(frame)})")
        return out

    def __repr__(self):
        return (f"Feature({self.name!r}, family={self.family!r}, "
                f"lookback={self.lookback}, unit={self.unit!r})")


def _add(feature):
    if feature.name in REGISTRY:
        raise DuplicateFeature(
            f"feature {feature.name!r} is already registered "
            f"(family {REGISTRY[feature.name].family})")
    REGISTRY[feature.name] = feature
    return feature


def register(fn=None, *, name, family, lookback, unit=None):
    """Register a feature. Usable bare or as a keyword decorator."""
    feature = Feature(name, family, lookback, fn, unit) if fn is not None else None

    if feature is not None:
        return _add(feature)

    def deco(real_fn):
        _add(Feature(name, family, lookback, real_fn, unit))
        return real_fn

    return deco


def unregister(name):
    """Drop a feature. Tests plant deliberate violations and must clean up."""
    return REGISTRY.pop(name, None) is not None


def names(family=None):
    if family is None:
        return sorted(REGISTRY)
    return sorted(n for n, f in REGISTRY.items() if f.family == family)


def families():
    return sorted({f.family for f in REGISTRY.values()})


def max_lookback(features=None):
    """Longest dependency window, in bars, across `features` (default: all).

    `harness.splits` buys its embargo with this number: a training row whose
    feature window reaches into a test row's label is a leak, and the purge
    width has to be set from what the features actually read rather than from a
    guess.
    """
    if features is None:
        items = list(REGISTRY.values())
    else:
        items = [REGISTRY[f] if isinstance(f, str) else f for f in features]
        missing = [f for f in features if isinstance(f, str) and f not in REGISTRY]
        if missing:
            raise UnknownFeature(", ".join(missing))
    return max((f.lookback for f in items), default=0)


def _check_frame(frame):
    if not isinstance(frame, pd.DataFrame):
        raise FrameError(f"expected a DataFrame, got {type(frame).__name__}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise FrameError(f"expected a DatetimeIndex, got {type(frame.index).__name__}")
    if frame.index.tz is None:
        raise FrameError("index must be tz-aware UTC (the bars.py frame contract); "
                         "a naive index silently reinterprets every timestamp")
    if not frame.index.is_monotonic_increasing:
        raise FrameError("index must be ascending; a reordered frame makes every "
                         "lookback mean something different")
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise FrameError(f"frame is missing {', '.join(missing)}; "
                         f"the frame contract is Open/High/Low/Close")
    return frame


def build(frame, *, only=None, ctx=None):
    """Compute selected features as one DataFrame on `frame.index`.

    Each feature sees the whole frame exactly once — prefix slicing belongs to
    the lookahead gate, not to the production path.
    """
    _check_frame(frame)
    if only is None:
        picked = [REGISTRY[n] for n in sorted(REGISTRY)]
    else:
        if isinstance(only, str):
            only = [only]
        missing = [n for n in only if n not in REGISTRY]
        if missing:
            raise UnknownFeature(
                f"no feature registered: {', '.join(sorted(missing))} "
                f"(known: {', '.join(sorted(REGISTRY))[:200]})")
        picked = [REGISTRY[n] for n in only]

    picked.sort(key=lambda f: (f.family, f.name))
    out = {}
    for feat in picked:
        out[feat.name] = feat.compute(frame, ctx)
    return pd.DataFrame(out, index=frame.index)
