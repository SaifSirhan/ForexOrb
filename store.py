"""SQLite data spine for ForexOrb.

One database, one connection helper, fixed schema. Everything that wants to
remember something across runs (bars, alerts, signals, scans, trades, news)
lives here so the live loop and the backtester read the same bytes.

The DB lives under logs/ (gitignored), next to alerts.csv.

  import store
  with store.connect() as conn:
      store.upsert_bars(conn, rows)
"""

import os
import sqlite3

import config

DB_PATH = os.path.join(config.LOG_DIR, "forex.db")

# Bars are keyed by (symbol, timeframe, epoch-second) so re-fetching an
# overlapping window is idempotent: an upsert refreshes the row instead of
# duplicating it. ts is seconds since epoch, UTC.
SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT NOT NULL,
    tf     TEXT NOT NULL,
    ts     INTEGER NOT NULL,
    o REAL, h REAL, l REAL, c REAL, v REAL,
    PRIMARY KEY (symbol, tf, ts)
);

CREATE INDEX IF NOT EXISTS idx_bars_lookup ON bars (symbol, tf, ts DESC);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER,
    pair TEXT,
    direction TEXT,
    asian_high REAL,
    asian_low REAL,
    range_pips REAL,
    close_price REAL,
    UNIQUE (ts, pair, direction)
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER,
    symbol TEXT,
    tf TEXT,
    direction TEXT,
    reason TEXT,
    features_json TEXT,
    confidence INTEGER,
    source TEXT
);

CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER,
    symbol TEXT,
    tf TEXT,
    bar_ts INTEGER,
    image_path TEXT,
    text_response TEXT,
    token_in INTEGER,
    token_out INTEGER,
    bias TEXT
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER,
    entry_ts INTEGER,
    entry_px REAL,
    exit_ts INTEGER,
    exit_px REAL,
    size REAL,
    pnl REAL,
    spread REAL,
    slippage REAL,
    exit_reason TEXT,
    symbol TEXT,
    tf TEXT,
    cost_version TEXT,
    FOREIGN KEY (signal_id) REFERENCES signals (id)
);

CREATE TABLE IF NOT EXISTS news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER,
    event TEXT,
    importance INTEGER,
    actual TEXT,
    forecast TEXT,
    source_url TEXT,
    UNIQUE (ts, event)
);

CREATE TABLE IF NOT EXISTS telegram_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER,                    -- when the message was received
    channel TEXT,                  -- channel name/id
    message_id INTEGER,            -- telegram message id (for dedup)
    raw_text TEXT,                 -- full message
    parsed_json TEXT,              -- the parser's output, or NULL if rejected
    status TEXT,                   -- 'traded' | 'skipped' | 'rejected' | 'error'
    reason TEXT,                   -- human-readable why (missing SL, absurd entry, etc.)
    ticket INTEGER,                -- MT5 order ticket if placed
    entry_px REAL,
    sl REAL,
    tp REAL,
    exit_px REAL,
    pnl REAL,
    UNIQUE (channel, message_id)
);

CREATE TABLE IF NOT EXISTS paper_fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    tf TEXT NOT NULL,
    side TEXT NOT NULL,            -- LONG | SHORT (labels.triple_barrier.SIDES)
    rung TEXT NOT NULL,            -- base_rate | timing | alert
    rule TEXT NOT NULL,            -- what opened it: population key, or 'orb'
    bar_ts INTEGER NOT NULL,       -- decision bar's open stamp (epoch s)
    entry_ts INTEGER,
    entry_px REAL,
    exit_ts INTEGER,
    exit_px REAL,
    horizon INTEGER,
    k REAL,
    reason TEXT,                   -- pending | tp | sl | time | no_atr
    ambiguous INTEGER NOT NULL DEFAULT 0,  -- 1: barrier and stop in one bar
    net_usd REAL,                  -- NULL until resolved; costs inside (section 8)
    cost_version TEXT,             -- ledger cost model the net was stamped under
    refit_ts INTEGER,              -- which paper-state fit produced the decision
    UNIQUE (symbol, tf, side, rung, rule, bar_ts)
);

CREATE INDEX IF NOT EXISTS idx_paper_open
    ON paper_fills (symbol, tf, reason, bar_ts);
"""

TABLES = ("bars", "alerts", "signals", "scans", "trades", "news",
          "telegram_signals", "paper_fills")


def connect(path=None):
    """Open a connection with row access by name and FK enforcement on.

    Creates the logs/ directory and the schema if they are not there yet.
    """
    target = path or DB_PATH
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn):
    """Add columns that predate a schema change on an existing database.

    CREATE TABLE IF NOT EXISTS leaves an already-created table untouched, so
    a column added later has to be back-filled with ALTER TABLE. Each entry
    is (table, column, type); ALTER TABLE ADD COLUMN is a no-op error if the
    column is already there, which we swallow.
    """
    additions = [
        ("scans", "bias", "TEXT"),
        ("trades", "exit_reason", "TEXT"),
        ("trades", "symbol", "TEXT"),
        ("trades", "tf", "TEXT"),
        # NULL = the pattern had a clear historical prior at signal time;
        # 'no_prior' / 'ci_straddles' = the prior was not informative, so the
        # trade is observation-only and excluded from Guard #3's counting.
        ("trades", "prior_status", "TEXT"),
        # Hash of the cost-model constants the P&L was computed under. Guard
        # #3 refuses rows whose version differs from the current one, so a
        # stale cost model cannot silently underwrite a live verdict. Rows
        # written before this column existed back-fill to NULL: an unknown
        # version must not be guessed, and NULL reads as stale.
        ("trades", "cost_version", "TEXT"),
    ]
    for table, column, decl in additions:
        have = {row["name"] for row in
                conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if not have:
            continue  # table does not exist yet; SCHEMA just made it
        if column in have:
            continue
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        except sqlite3.OperationalError:
            pass
    # Tables added after the first release. executescript(SCHEMA) already
    # issued the CREATE above, so this is a belt-and-braces no-op for a fresh
    # DB - it exists so a DB opened by an older code path still gains the
    # table on the next connect().
    conn.execute(
        "CREATE TABLE IF NOT EXISTS telegram_signals ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, channel TEXT, "
        "message_id INTEGER, raw_text TEXT, parsed_json TEXT, status TEXT, "
        "reason TEXT, ticket INTEGER, entry_px REAL, sl REAL, tp REAL, "
        "exit_px REAL, pnl REAL, UNIQUE (channel, message_id))")
    _backfill_trade_labels(conn)
    conn.commit()


def _backfill_trade_labels(conn):
    """Fill trades.symbol/tf from the linked signal row where available.

    Older trades were written before those columns existed. The signal row
    carries the instrument and timeframe, so a join recovers them. Rows with
    no signal (or a null in the signal) stay NULL - an unknown label must not
    be guessed.
    """
    try:
        conn.execute(
            "UPDATE trades SET "
            "  symbol = COALESCE(symbol, (SELECT s.symbol FROM signals s "
            "                            WHERE s.id = trades.signal_id)), "
            "  tf = COALESCE(tf, (SELECT s.tf FROM signals s "
            "                    WHERE s.id = trades.signal_id)) "
            "WHERE symbol IS NULL OR tf IS NULL"
        )
    except sqlite3.OperationalError:
        pass


def upsert_bars(conn, symbol, tf, rows):
    """Insert or refresh `rows` (iterable of (ts, o, h, l, c, v)).

    Returns the number of rows written. TS must be epoch seconds, UTC.
    """
    payload = [
        (symbol, tf, int(ts), float(o), float(h), float(l), float(c),
         float(v) if v is not None else 0.0)
        for ts, o, h, l, c, v in rows
    ]
    if not payload:
        return 0

    conn.executemany(
        "INSERT INTO bars (symbol, tf, ts, o, h, l, c, v) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (symbol, tf, ts) DO UPDATE SET "
        "o = excluded.o, h = excluded.h, l = excluded.l, "
        "c = excluded.c, v = excluded.v",
        payload,
    )
    conn.commit()
    return len(payload)


def bar_count(conn, symbol, tf):
    """Number of stored bars for one (symbol, timeframe)."""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM bars WHERE symbol = ? AND tf = ?",
        (symbol, tf),
    ).fetchone()
    return int(row["n"])


def bar_span(conn, symbol, tf):
    """Row count and time extent of one (symbol, timeframe) series.

    Returns ints as epoch seconds, UTC, or None when the series is empty. The
    archive reads last_ts to decide what is missing, so an empty series and a
    failed query must not look alike: this raises rather than returning
    None-for-both.
    """
    row = conn.execute(
        "SELECT COUNT(*) AS n, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
        "FROM bars WHERE symbol = ? AND tf = ?",
        (symbol, tf),
    ).fetchone()
    return {"n": int(row["n"]), "first_ts": row["first_ts"],
            "last_ts": row["last_ts"]}


def upsert_news(conn, rows):
    """Insert or refresh `rows` (iterable of (ts, event, importance,
    actual, forecast, source_url)).

    Keyed by (ts, event) so re-fetching overlapping calendar windows is
    idempotent. Returns the number of rows written. TS is epoch seconds.
    """
    payload = [
        (int(ts), str(event), int(importance),
         actual, forecast, source_url)
        for ts, event, importance, actual, forecast, source_url in rows
    ]
    if not payload:
        return 0

    conn.executemany(
        "INSERT INTO news (ts, event, importance, actual, forecast, "
        "source_url) VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (ts, event) DO UPDATE SET "
        "importance = excluded.importance, actual = excluded.actual, "
        "forecast = excluded.forecast, source_url = excluded.source_url",
        payload,
    )
    conn.commit()
    return len(payload)
