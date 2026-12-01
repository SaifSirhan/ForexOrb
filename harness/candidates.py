"""What Stage 6 tests, declared in one place (ARCHITECTURE.md §7).

A *population* is a conditioning event: the set of bars at which the live
engine would have been asking a particular question. "Hour 21", "the Asian
range", "the low third of ATR", "after DXY rose". This module names them, turns
each into a boolean mask over a built feature matrix, and — the part that
decides whether the resulting report can be read at all — records which of them
belong to the **primary** family whose p-values get Benjamini-Hochberg adjusted
and which are **exploratory** context shown without entering the multiplicity
count.

Three rules the whole module exists to enforce:

**Nothing here looks forward.** Populations are read at the decision bar. There
is no forward-return, label, or `shift(-1)` in this file, and a test reads the
source to keep it that way. A mask that knew the outcome would make every
bucket predictive.

**An identical question is one test.** `is_rollover` and `hour 21` are the same
set of bars, because the rollover window is one hour wide. Counting both would
buy a free second bite at the same data, so the second is marked `alias_of` the
first and leaves the primary family.

**A cut is not a value.** Tercile boundaries are computed from the whole window,
so a bar's tier depends on bars printed after it. That is legitimate for the
descriptive report §7 asks for and disqualifying for an out-of-sample yardstick,
so every population carries `causal` and `ladder_eligible` filters on it instead
of leaving the reader to remember which is which.
"""

import numpy as np

import config
from patterns import WARMUP

# Registering the families is a side effect of importing them. A consumer that
# only imports this module would otherwise score populations over an empty
# registry and call it a report of 29 tests.
import features.base  # noqa: F401  (registry contract)
import features.timing  # noqa: F401
import features.volatility  # noqa: F401
import features.momentum  # noqa: F401
import features.cross_asset  # noqa: F401

FAMILY_TIMING = "timing"
FAMILY_STATE = "state"
FAMILY_CROSS = "cross_asset"
FAMILIES = (FAMILY_TIMING, FAMILY_STATE, FAMILY_CROSS)

# The scored grid. Two horizons because §8's holding question is 12 vs 24 bars,
# both sides because a short is a different trade on the same bars. Horizons 1
# and 4 and the wider k values are exploratory: they are shown, never counted.
PRIMARY_HORIZONS = (12, 24)
EXPLORATORY_HORIZONS = (1, 4)
SIDES = ("LONG", "SHORT")
K_DEFAULT = 1.0
EXPLORATORY_K = (1.5, 2.0)

# Same floor `correction.correct_grid` uses, so "thin" means one thing in the
# whole spine: a bucket too small to survive its own correction.
MIN_N = 200

# Declared in advance, from the Stage 5 feature matrix. Adding a feature to
# this tuple adds `len(horizons) x len(sides)` tests to m, which is the honest
# price of asking another question.
TERCILE_FEATURES = ("atr14", "ret12", "asian_width", "realised_vol12",
                    "bar_range")
SIGN_FEATURES = ("ret12",)
WINDOW_FEATURES = ("is_asian_window", "is_london_window", "is_rollover")


def peer_features():
    """The cross-asset columns the peer basket publishes (`config.PEERS`)."""
    return tuple(f"{config.label(sym)}_ret1" for sym in config.PEERS)


def declared():
    """Every column name this module conditions on, whether archived or not."""
    return tuple(list(WINDOW_FEATURES) + list(TERCILE_FEATURES)
                 + list(SIGN_FEATURES) + list(peer_features()))


def missing(feat, *, terciles=TERCILE_FEATURES):
    """Declared columns the frame does not carry.

    The report prints these. A run that quietly lost twelve peer tests while
    still quoting yesterday's `m` would be a report with a number in it that is
    no longer true.
    """
    wanted = set(TERCILE_FEATURES) | set(WINDOW_FEATURES) | set(peer_features())
    return sorted(name for name in wanted if name not in feat.columns)


def timing_masks(index, *, warmup=WARMUP, n=None):
    """The 24 hour + 5 weekday buckets §3 measured, keys and all.

    `harness.grid.bucket_masks` delegates here. The warmup rule is the same one
    `backtest.base_rates` uses, so a bar that cannot print a feature is not
    counted as a bar that declined a trade.
    """
    n = len(index) if n is None else int(n)
    hours = np.array([t.hour for t in index], dtype=int)
    weekdays = np.array([t.weekday() for t in index], dtype=int)
    live = np.arange(n) >= int(warmup)
    out = [(f"hour {h}", live & (hours == h)) for h in range(24)]
    out += [(f"weekday {d}", live & (weekdays == d)) for d in range(5)]
    return out


def _bool_mask(feat, name, live):
    # Nullable boolean so a NaN in a window column reads as "not in the
    # window", never as the truthiness of the float nan.
    flags = feat[name].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return live & flags


def _values(feat, name, live):
    vals = np.asarray(feat[name].to_numpy(), dtype=float)
    return vals, live & ~np.isnan(vals)


def populations(feat, *, terciles=TERCILE_FEATURES, signs=SIGN_FEATURES,
                windows=WINDOW_FEATURES, peers=None, warmup=WARMUP,
                min_n=MIN_N):
    """One `(key, bool mask, meta)` per candidate the report will score.

    `feat` is the *built feature matrix* (`features.base.build(frame)`), not raw
    bars: conditioning on the same columns a model would see is what keeps the
    report and the Stage 7 ladder asking questions about the same world.
    """
    n = len(feat)
    live = np.arange(n) >= int(warmup)
    peer_names = peer_features() if peers is None else tuple(peers)

    out = []
    seen = {}            # row count -> [(key, mask)]: the alias prefilter

    def add(key, mask, family, feature, level, *, primary=True, causal=True):
        mask = np.asarray(mask, dtype=bool)
        count = int(mask.sum())
        meta = {"family": family, "feature": feature, "level": level,
                "primary": bool(primary), "causal": bool(causal)}
        for other_key, other_mask in seen.get(count, ()):
            if np.array_equal(mask, other_mask):
                meta["alias_of"] = other_key
                meta["primary"] = False
                break
        meta["n"] = count
        meta["thin"] = count < int(min_n)
        out.append((key, mask, meta))
        seen.setdefault(count, []).append((key, mask))

    for key, mask in timing_masks(feat.index, warmup=warmup):
        add(key, mask, FAMILY_TIMING, key.split()[0], key)

    for name in windows:
        if name in feat.columns:
            add(name, _bool_mask(feat, name, live), FAMILY_TIMING, name, name)

    for name in terciles:
        if name not in feat.columns:
            continue
        vals, readable = _values(feat, name, live)
        if int(readable.sum()) < 3:
            continue
        cuts = np.quantile(vals[readable], [1.0 / 3.0, 2.0 / 3.0])
        tiers = [readable & (vals <= cuts[0]),
                 readable & (vals > cuts[0]) & (vals <= cuts[1]),
                 readable & (vals > cuts[1])]
        for level, mask in zip(("t1", "t2", "t3"), tiers):
            add(f"{name}:{level}", mask, FAMILY_STATE, name, level,
                causal=False)

    for name in signs:
        if name not in feat.columns:
            continue
        vals, readable = _values(feat, name, live)
        add(f"{name}:pos", readable & (vals > 0), FAMILY_STATE, name, "pos")
        add(f"{name}:neg", readable & (vals < 0), FAMILY_STATE, name, "neg")

    for name in peer_names:
        if name not in feat.columns:
            continue
        vals, readable = _values(feat, name, live)
        add(f"{name}:pos", readable & (vals > 0), FAMILY_CROSS, name, "pos",
            primary=False)
        add(f"{name}:neg", readable & (vals < 0), FAMILY_CROSS, name, "neg",
            primary=False)

    return out


def ladder_eligible(pops):
    """Populations whose membership is decided at the bar, not after it."""
    return [p for p in pops if p[2]["causal"]]


def primary(pops):
    return [p for p in pops if p[2]["primary"]]


def n_tests(pops, *, horizons=PRIMARY_HORIZONS, sides=SIDES,
            primary_only=True):
    """How many inferences the report is about to draw, before any p-value.

    Counted, not remembered: the number printed as `m` has to be the number of
    tests actually run, which is why it is derived from the population list the
    caller passed rather than from a constant.
    """
    rows = primary(pops) if primary_only else list(pops)
    return len(rows) * len(horizons) * len(sides)


def families(pops, *, primary_only=False):
    """Population count per family, for the header of the multiplicity block."""
    out = {name: 0 for name in FAMILIES}
    for _, _, meta in pops:
        if primary_only and not meta["primary"]:
            continue
        out[meta["family"]] = out.get(meta["family"], 0) + 1
    return {k: v for k, v in out.items() if v}
