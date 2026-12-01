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
