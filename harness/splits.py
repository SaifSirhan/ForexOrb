"""Purged walk-forward folds with an embargo gap (ARCHITECTURE.md §7).

A triple-barrier label on bar i is decided by bars i+1 .. i+horizon, so two
adjacent labels share almost all of their information. Walk-forward alone
does not fix that: putting the boundary at bar t still leaves the rows at
t-horizon .. t-1 answering with bars that live inside the test block. Purge
removes them.

Two gaps, both applied between train and test:

  purge    >= the label horizon. Kills label-window overlap outright.
  embargo  >= the longest feature lookback. Features are serially correlated
           on their own, and Stage 5 sets this number per feature module.

The gap is bought from the holdout, never from `min_train`: widening it
pushes every test block later and shrinks the total out-of-sample span. That
is the honest trade — an embargo you fund by cutting training data below the
requested floor is not an embargo, it is a smaller test.

Random K-fold is deliberately absent. Training on rows that *follow* the
test block, with overlapping labels and autocorrelated returns, makes an
"out-of-sample" score an in-sample one; §3 measured how large that error is
(naive t=7.70 for a Tuesday effect whose honest t is ~2.2).
"""

import numpy as np


def walk_forward(n, *, min_train, folds=5, purge=0, embargo=0):
    """Expanding-window folds; the last fold's test block runs to `n - 1`.

    Returns one dict per fold: {"fold", "train", "test", "purge", "embargo",
    "gap"} where train/test are integer index arrays and gap = purge +
    embargo is the empty stretch between them.

    `min_train` is required rather than defaulted: a fold that trains on
    nothing scores perfectly and means nothing, and the caller has to pick the
    floor knowing the holdout shrinks as the gap grows.
    """
    if folds < 1:
        raise ValueError(f"folds must be >= 1, got {folds}")
    if purge < 0 or embargo < 0 or min_train < 1:
        raise ValueError(
            f"n={n}: purge/embargo must be non-negative and min_train >= 1, "
            f"got {min_train}/{purge}/{embargo}")

    gap = purge + embargo
    first_test = min_train + gap
    if n <= first_test:
        raise ValueError(
            f"n={n} leaves no test block: min_train={min_train} + gap={gap} "
            f"already reaches {first_test}")

    room = n - first_test
    block = room // folds
    if block < 1:
        raise ValueError(
            f"n={n}: {room} bars cannot split into {folds} test blocks")

    out = []
    for k in range(folds):
        test_start = first_test + k * block
        test_end = test_start + block if k < folds - 1 else n
        train_end = test_start - gap
        out.append({
            "fold": k,
            "train": np.arange(0, max(0, train_end), dtype=int),
            "test": np.arange(test_start, test_end, dtype=int),
            "purge": purge,
            "embargo": embargo,
            "gap": gap,
        })
    return out


def label_overlap(train, test, horizon):
    """How many training rows can see into the test block through their label.

    Row i is decided by bars i+1 .. i+horizon, so it leaks when
    i + horizon >= test[0]. Counting the rows that satisfy that gives the
    number of training rows holding a partial answer; zero means the split is
    purged for that horizon, and a partial purge of `p` bars against a
    horizon of `h` leaks exactly h - p rows.
    """
    if horizon <= 0 or len(train) == 0 or len(test) == 0:
        return 0
    return max(0, int(train[-1]) - int(test[0]) + horizon + 1)


def describe(fold):
    """One audit line a reader can check against their own split."""
    return (f"fold {fold['fold']}: train={len(fold['train'])} "
            f"[{fold['train'][0]}..{fold['train'][-1]}] "
            f"test={len(fold['test'])} "
            f"[{fold['test'][0]}..{fold['test'][-1]}] "
            f"gap={fold['gap']} (purge={fold['purge']} "
            f"embargo={fold['embargo']})")
