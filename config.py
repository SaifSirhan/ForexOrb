"""Configuration registries for ForexOrb.

One place that knows three things which used to be duplicated and disagreed:

  * which instruments this project recognises, and what a price unit means
    for each - the old PIP_SIZE_BY_PAIR said 1 point = 0.10 USD while
    ledger.py commented "1 pt = 0.01 USD", making range_pips and pnl
    incomparable by 10x
  * what each timeframe is, and what yfinance and MT5 each call it - this
    table used to exist three times (config, bars.py, chart.py) with two
    different defaults
  * where logs, state and the database go

Units are deliberately called `tick_usd`, not `pip` or `point`: both words
are provider slang. A tick is the smallest increment the feed prints, which
is an observable property of the stored data and is verified against it in
tests/test_config.py rather than asserted here.

Nothing in this module does I/O or imports a third-party package, so it is
safe to import from anywhere, including the GUI thread.
"""

import math

# -- instruments -----------------------------------------------------------

# label:       name shown in alerts, CSV rows and console output.
# yf_symbol:   the ticker actually fetched. Rows are stored under the
#              instrument that supplied them, so spot XAUUSD and GC=F futures
#              - which differ by a $5-15 basis and whose bars do not align -
#              can never be merged into one series.
# tick_usd:    price value in USD of one tick. None means "never measured";
#              tick_usd() raises rather than guessing, because a silent
#              fallback to a forex pipette inflated gold figures ~1000x.
# role:        "target" is analysed and alerted on; "peer" is context, used
#              only through returns, which need no tick unit.
INSTRUMENTS = {
    "GC=F": {
        "label": "GC=F",
        "yf_symbol": "GC=F",
        "tick_usd": 0.10,       # verified 2026-12-01 on 54,884 stored values
        "role": "target",
    },
    # yfinance has no reliable spot gold (XAUUSD=X returns stale data), so
    # spot requests are served by the futures feed and filed under GC=F.
    "XAUUSD": {
        "label": "XAUUSD",
        "yf_symbol": "GC=F",
        "tick_usd": 0.10,
        "role": "target",
    },
    # Peer basket: context for cross-asset features, never alerted on.
    "DX-Y.NYB": {"label": "DXY", "yf_symbol": "DX-Y.NYB",
                 "tick_usd": None, "role": "peer"},
    "^TNX": {"label": "US10Y", "yf_symbol": "^TNX",
             "tick_usd": None, "role": "peer"},
    "SI=F": {"label": "Silver", "yf_symbol": "SI=F",
             "tick_usd": None, "role": "peer"},
    "CL=F": {"label": "Crude", "yf_symbol": "CL=F",
             "tick_usd": None, "role": "peer"},
    "^GSPC": {"label": "SPX", "yf_symbol": "^GSPC",
              "tick_usd": None, "role": "peer"},
    "^VIX": {"label": "VIX", "yf_symbol": "^VIX",
             "tick_usd": None, "role": "peer"},
}

TARGETS = [s for s, v in INSTRUMENTS.items() if v["role"] == "target"]
PEERS = [s for s, v in INSTRUMENTS.items() if v["role"] == "peer"]

DEFAULT_INSTRUMENT = "GC=F"

# The archive default, not the chart default: 15m is the deepest timeframe
# whose history is time-gated (60 days from yfinance), so it is the one that
# has to start collecting now. The GUI passes its own selection explicitly.
DEFAULT_TIMEFRAME = "15m"


class UnknownInstrument(KeyError):
    """No unit was ever established for this instrument."""


class UnknownTimeframe(KeyError):
    """Not a timeframe this project fetches."""


def instrument(symbol):
    """The registry record for `symbol`. Raises UnknownInstrument."""
    try:
        return INSTRUMENTS[symbol]
    except KeyError:
        raise UnknownInstrument(
            f"{symbol!r} is not registered. Add it to INSTRUMENTS with a "
            f"measured tick_usd, or resolve it as a peer (returns only).") \
            from None


def label(symbol):
    return instrument(symbol)["label"]


def yf_symbol(symbol):
    """The ticker to fetch `symbol` with."""
    return instrument(symbol)["yf_symbol"]


def tick_usd(symbol):
    """USD price value of one tick. Never guesses.

    Raising here is the point: a dict lookup that missed and defaulted to
    0.0001 silently multiplied every gold range by ~1000.
    """
    rec = instrument(symbol)
    tick = rec["tick_usd"]
    if tick is None:
        raise UnknownInstrument(
            f"{symbol!r} has no measured tick size. Peers are used through "
            f"returns; convert nothing for them.")
    return float(tick)


def price_decimals(symbol):
    """Display precision implied by the tick, not a separate constant.

    One extra digit below the tick, so 0.10 -> 2 and 0.0001 -> 5, which
    reproduces the values config.py and the alerter declared by hand. The
    epsilon is subtracted so ceil() leaves an exact integer alone.
    """
    tick = tick_usd(symbol)
    return max(0, int(math.ceil(-math.log10(tick) - 1e-9)) + 1)


# -- timeframes ------------------------------------------------------------

# yf_period is the window a normal chart pull asks for; max_period is the
# deepest the provider allows, used by the backtester and the archive's cold
# start. Intraday lookback is capped (60 days of 5m/15m, 730 of 1h) and that
# cap is why the archive is a correctness requirement, not a convenience.
TIMEFRAMES = {
    "1m": {"minutes": 1, "yf_interval": "1m", "yf_period": "5d",
           "max_period": "7d", "mt5_name": "TIMEFRAME_M1"},
    "5m": {"minutes": 5, "yf_interval": "5m", "yf_period": "5d",
           "max_period": "60d", "mt5_name": "TIMEFRAME_M5"},
    "15m": {"minutes": 15, "yf_interval": "15m", "yf_period": "5d",
            "max_period": "60d", "mt5_name": "TIMEFRAME_M15"},
    "30m": {"minutes": 30, "yf_interval": "30m", "yf_period": "1mo",
            "max_period": "60d", "mt5_name": "TIMEFRAME_M30"},
    "1h": {"minutes": 60, "yf_interval": "1h", "yf_period": "1mo",
           "max_period": "730d", "mt5_name": "TIMEFRAME_H1"},
    # No native 4h on yfinance: fetched as 1h and resampled by bars._resample_4h.
    "4h": {"minutes": 240, "yf_interval": "1h", "yf_period": "1mo",
           "max_period": "730d", "mt5_name": "TIMEFRAME_H4"},
    "1D": {"minutes": 1440, "yf_interval": "1d", "yf_period": "6mo",
           "max_period": "max", "mt5_name": "TIMEFRAME_D1"},
}


def timeframe(tf):
    try:
        return TIMEFRAMES[tf]
    except KeyError:
        raise UnknownTimeframe(
            f"{tf!r} is not a registered timeframe "
            f"({', '.join(sorted(TIMEFRAMES))}).") from None


def tf_minutes(tf):
    """Bar length in minutes."""
    return timeframe(tf)["minutes"]


def tf_seconds(tf):
    return tf_minutes(tf) * 60


def yf_args(tf):
    """(interval, period) for an ordinary chart-sized pull."""
    spec = timeframe(tf)
    return spec["yf_interval"], spec["yf_period"]


def yf_max_period(tf):
    """Deepest lookback the provider allows for `tf`."""
    return timeframe(tf)["max_period"]


def mt5_const_name(tf):
    """Attribute name on the MetaTrader5 module for `tf`."""
    return timeframe(tf)["mt5_name"]


# -- sessions --------------------------------------------------------------

# Asian range window in UTC: [ASIAN_START_HOUR, ASIAN_END_HOUR), i.e. bars
# opening 00:00 through 04:00 inclusive. 05:00 is where breakout checks start
# and belongs to the pre-London session.
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 5

# Breakout window [LONDON_OPEN_HOUR, SESSION_END_HOUR): bars at or after
# 21:00 belong to the next day's Asian range.
LONDON_OPEN_HOUR = 5
SESSION_END_HOUR = 21

# -- runtime ---------------------------------------------------------------

# --loop scheduling interval.
LOOP_MINUTES = 15

LOG_DIR = "logs"
ALERT_CSV = "logs/alerts.csv"

# Scheduled runs are headless, so every run also appends to this file.
# Rotated so a long-running loop cannot fill the disk.
LOG_FILE = "logs/forex_alert.log"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3

STATE_FILE = "logs/alert_state.json"

# range_pips now holds ticks: (high - low) / tick_usd. The header name is
# legacy so an existing alerts.csv still reads.
ALERT_HEADER = [
    "timestamp_utc",
    "pair",
    "direction",
    "asian_high",
    "asian_low",
    "range_pips",
    "close_price",
]


# -- transitional aliases (DELETED IN TASK 3) --------------------------------

# chart.py:22, chat_panel.py:46, monitor.py:54, ledger.py:54 and backtest.py:35
# all read config.PAIRS at module import time, so removing these names in the
# same edit that adds the registry would leave the GUI unlaunchable until three
# later tasks land. Each alias is derived from the registry rather than
# restated, so there is still exactly one number behind each value. Task 3
# migrates the last consumer and deletes this block, with a test asserting the
# names are gone.
PAIRS = TARGETS
PAIR_LABELS = {s: v["label"] for s, v in INSTRUMENTS.items()}
PIP_SIZE_BY_PAIR = {s: v["tick_usd"] for s, v in INSTRUMENTS.items()
                    if v["tick_usd"] is not None}
PRICE_DECIMALS = {s: price_decimals(s) for s in PIP_SIZE_BY_PAIR}
DEFAULT_PIP_SIZE = 0.0001          # the value that made gold look 1000x wider

# The alerter predates the registry and is 1h-only end to end; it moves to an
# explicit timeframe in Task 3. HISTORY_PERIOD stays a literal rather than
# yf_args("1h")[1] (which is "1mo", a chart-sized window): the alerter has
# always asked for 5d, and widening a live fetch window during a units refactor
# is not a refactor.
TIMEFRAME = "1h"
INTERVAL_MINUTES = tf_minutes(TIMEFRAME)
HISTORY_PERIOD = "5d"
