"""Cross-asset context features (ARCHITECTURE.md §5, §12 item 5).

Peer instruments - DXY, rates, silver, crude, equities, vol - arrive through
`ctx` rather than the frame because they are a different symbol with a
different bar clock. That distinction is the whole design of this module:

  * a peer's bar stamped T is joined to the gold bar stamped T (and to every
    later gold bar until a newer peer print exists), so the feature is the
    last *known* peer print, never an interpolated one;
  * the join is backward-only, which is what makes the point-in-time check in
    §13 meaningful: restating a peer print may move the gold rows at and after
    it, and must never move the rows before it;
  * every feature here declares `lookback=0`. `lookback` counts bars of *the
    gold frame*; a peer's own history is external context, so letting it
    inflate the embargo would widen splits for data the spine never reads.

Because these features need something the frame does not carry, they raise
`base.MissingContext` when `ctx` is absent instead of returning NaN: a missing
DXY archive and a quiet market would otherwise look identical downstream.
"""

import numpy as np
import pandas as pd

import config
from features import base


def _peer_frame(ctx, label):
    peers = (ctx or {}).get("peers") if isinstance(ctx, dict) else None
    if not peers or label not in peers:
        raise base.MissingContext(
            f"peer {label!r} is not in the build context. Load it once per "
            f"run with features.cross_asset.load_peers(tf) and pass the "
            f"result to build(frame, ctx=...).")
    frame = peers[label]
    base._check_frame(frame)
    return frame


def _join(frame, ctx, label):
    """Backward as-of join of the peer's close and 1-bar return onto `frame`."""
    peer = _peer_frame(ctx, label)
    close = peer["Close"].astype(float)
    if not close.index.is_monotonic_increasing:
        close = close.sort_index()
    # The archive hands back second-resolution stamps (it stores epoch seconds)
    # while the pinned fixture and yfinance frames are microseconds, and
    # merge_asof refuses mismatched datetime64 units outright. Same unit first.
    right = pd.DataFrame({
        "peer_ts": close.index.as_unit("ns"),
        "close": close.to_numpy(),
        "ret1": np.log(close).diff().to_numpy(),
    })
    return pd.merge_asof(pd.DataFrame({"ts": frame.index.as_unit("ns")}), right,
                         left_on="ts", right_on="peer_ts",
                         direction="backward", allow_exact_matches=True)


def load_peers(tf="1h", *, loader=None, symbols=None):
    """Read every peer instrument once and return the ctx `build` expects.

    One fetch per peer, not one per feature: six peers currently produce
    twelve columns, and a loader that re-reads the archive per column would
    make the spine's cost scale with the feature count.
    """
    loader = loader or _load_bars
    symbols = symbols if symbols is not None else [
        sym for sym, rec in config.INSTRUMENTS.items() if rec["role"] == "peer"]
    peers = {}
    for sym in symbols:
        frame, _source = loader(sym, tf)
        if frame is None or len(frame) == 0:
            continue
        peers[config.label(sym)] = frame
    return {"peers": peers}


def _load_bars(symbol, tf):
    """Deferred import: the GUI must not pay for the backtest chain."""
    import backtest
    return backtest.load_bars(symbol, tf)


def _ret1(label):
    def feature(frame, ctx):
        return pd.Series(_join(frame, ctx, label)["ret1"].to_numpy(),
                         index=frame.index)
    feature.__name__ = f"{label}_ret1"
    feature.__doc__ = (f"Log return of the last closed {label} bar at or "
                       f"before this gold bar's close.")
    return feature


def _age_min(label):
    def feature(frame, ctx):
        joined = _join(frame, ctx, label)
        age = (joined["ts"] - joined["peer_ts"]).dt.total_seconds() / 60.0
        return pd.Series(age.to_numpy(dtype=float), index=frame.index)
    feature.__name__ = f"{label}_age_min"
    feature.__doc__ = (f"Minutes since the {label} print this row resolves "
                       f"to; the hole detector the carried value needs.")
    return feature


for _sym, _rec in config.INSTRUMENTS.items():
    if _rec["role"] != "peer":
        continue
    _lbl = _rec["label"]
    base.register(_ret1(_lbl), name=f"{_lbl}_ret1", family="cross_asset",
                  lookback=0, unit="log_return")
    base.register(_age_min(_lbl), name=f"{_lbl}_age_min",
                  family="cross_asset", lookback=0, unit="minutes")
del _sym, _rec, _lbl
