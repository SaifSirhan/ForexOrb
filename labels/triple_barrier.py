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
            vals = np.full(len(base), np.nan, dtype=float)
            vals[good] = np.log(nxt[good] / base[good])
            arr[:n - step] = vals
        out[step] = arr
    return out
