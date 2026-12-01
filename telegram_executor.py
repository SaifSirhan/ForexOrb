"""Telegram signal executor for ForexOrb (Phase 7).

Consumes logs/telegram_queue.jsonl written by telegram_reader.py, parses
each message, and - only when every check passes - places a fixed 0.01-lot
DEMO order through broker.send_order. Every message produces exactly one
row in telegram_signals, so what happened (and what was refused) is always
auditable.

DEMO ONLY. Before any order is sent the account is re-asserted to be
trade_mode == DEMO; a non-demo account sets the kill switch and refuses.
The kill switch file logs/telegram_trading.off stops all sending while
leaving the reader free to keep queueing.

Runs inside the reader process as a consumer thread (see telegram_reader);
it is not a standalone Procfile entry.
"""

import json
import os
import time

import broker
import config
import signal_parser
import store

QUEUE_PATH = os.path.join(config.LOG_DIR, "telegram_queue.jsonl")
CURSOR_PATH = os.path.join(config.LOG_DIR, "telegram_cursor.json")
KILL_SWITCH_PATH = os.path.join(config.LOG_DIR, "telegram_trading.off")
LOG_PATH = os.path.join(config.LOG_DIR, "telegram_trading.log")

FIXED_VOLUME = 0.01
ABSURD_ENTRY_PCT = 0.05     # entry more than 5% from mid -> reject
MARKET_BAND_PCT = 0.002     # market within +/-0.2% of midpoint -> market order
DUP_TEXT_WINDOW = 60        # same text in same channel within 60s -> duplicate
POLL_SECONDS = 1.0


def _log(message):
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[executor {ts}Z] {message}"
    print(line, flush=True)
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def kill_switch_on():
    return os.path.exists(KILL_SWITCH_PATH)


def set_kill_switch(reason):
    """Create the kill switch file, recording why it tripped."""
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(KILL_SWITCH_PATH, "w", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z "
                     f"{reason}\n")
    except OSError as exc:
        _log(f"could not set kill switch: {exc}")


def _load_cursor():
    """Byte offset already consumed from the queue file."""
    try:
        with open(CURSOR_PATH, encoding="utf-8") as fh:
            return int(json.load(fh).get("offset", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _save_cursor(offset):
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(CURSOR_PATH, "w", encoding="utf-8") as fh:
            json.dump({"offset": int(offset)}, fh)
    except OSError as exc:
        _log(f"could not save cursor: {exc}")


def _record(ts, channel, message_id, raw_text, parsed, status, reason,
            ticket=None, entry_px=None, sl=None, tp=None):
    """Write one telegram_signals row. Dedup by (channel, message_id)."""
    parsed_json = json.dumps(parsed, ensure_ascii=False) if parsed else None
    try:
        with store.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO telegram_signals "
                "(ts, channel, message_id, raw_text, parsed_json, status, "
                "reason, ticket, entry_px, sl, tp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (int(ts), str(channel), int(message_id), raw_text,
                 parsed_json, status, reason, ticket, entry_px, sl, tp))
            conn.commit()
    except Exception as exc:  # noqa: BLE001 - logging a row must not crash
        _log(f"could not record message {channel}/{message_id}: {exc}")


def _recent_text(channel, text):
    """True if same text in same channel was seen within DUP_TEXT_WINDOW."""
    try:
        with store.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM telegram_signals "
                "WHERE channel = ? AND raw_text = ? AND ts >= ?",
                (str(channel), text, int(time.time()) - DUP_TEXT_WINDOW),
            ).fetchone()
        return int(row["n"] or 0) > 0
    except Exception:  # noqa: BLE001
        return False


def process_item(item):
    """Handle one queued message end to end. Returns the status written."""
    ts = item.get("ts") or int(time.time())
    channel = item.get("channel")
    message_id = item.get("message_id")
    text = item.get("text") or ""

    # The reader tags items while the kill switch is up; they still get a
    # row so the queue and the table agree.
    parsed = signal_parser.parse(text)

    if parsed is None:
        _record(ts, channel, message_id, text, None, "rejected",
                "parser returned null")
        return "rejected"

    if parsed.get("sl") is None:
        _record(ts, channel, message_id, text, parsed, "skipped", "missing SL")
        return "skipped"

    # Duplicate text within the window is refused before any market lookup.
    if _recent_text(channel, text):
        _record(ts, channel, message_id, text, parsed, "skipped", "duplicate")
        return "skipped"

    direction = "LONG" if parsed["side"] == "BUY" else "SHORT"
    sl = parsed["sl"]
    tp = parsed.get("tp1")

    if kill_switch_on():
        _record(ts, channel, message_id, text, parsed, "skipped",
                "kill switch on")
        return "skipped"

    prices = broker.market_prices()
    if prices is None:
        _record(ts, channel, message_id, text, parsed, "error",
                "no market price available")
        return "error"
    mid = prices["mid"]

    entry_low = parsed.get("entry_low")
    entry_high = parsed.get("entry_high")
    entry_px = None
    use_market = True

    if entry_low is not None or entry_high is not None:
        lo = entry_low if entry_low is not None else entry_high
        hi = entry_high if entry_high is not None else entry_low
        for level in (lo, hi):
            if mid and abs(level - mid) / mid > ABSURD_ENTRY_PCT:
                _record(ts, channel, message_id, text, parsed, "skipped",
                        "entry absurd vs market")
                return "skipped"
        entry_px = (lo + hi) / 2.0
        use_market = abs(mid - entry_px) / mid <= MARKET_BAND_PCT

    # A non-market setup (limit at the midpoint) is not yet wired to a
    # pending-order path; refuse it explicitly rather than silently sending
    # a market fill the signal did not ask for.
    if not use_market:
        _record(ts, channel, message_id, text, parsed, "skipped",
                "limit entry not supported")
        return "skipped"

    # Last-line demo re-assert before any order leaves the process.
    ok, detail = broker.ensure_demo()
    if not ok:
        set_kill_switch(f"not demo: {detail}")
        _record(ts, channel, message_id, text, parsed, "error", "not demo")
        return "error"

    result = broker.send_order(direction, FIXED_VOLUME, sl=sl, tp=tp)
    if not result.get("ok"):
        _record(ts, channel, message_id, text, parsed, "error",
                f"order failed: {result.get('reason')}")
        return "error"

    _record(ts, channel, message_id, text, parsed, "traded", "order placed",
            ticket=result.get("order_id"), entry_px=result.get("price"),
            sl=sl, tp=tp)
    _log(f"traded {channel}/{message_id}: {direction} {FIXED_VOLUME} "
         f"@ {result.get('price')} sl={sl} tp={tp}")
    return "traded"


def consume_once():
    """Read any new lines from the queue and process them.

    Returns the number of messages processed. The cursor advances past
    every consumed line, including malformed ones, so a bad line cannot
    wedge the loop.
    """
    if not os.path.exists(QUEUE_PATH):
        return 0
    start = _load_cursor()
    processed = 0
    try:
        with open(QUEUE_PATH, "r", encoding="utf-8") as fh:
            fh.seek(start)
            # readline() in an explicit loop, NOT `for line in fh`: the file
            # iterator protocol disables tell() on CPython, and the cursor
            # here is a byte offset that must survive a restart. Mixing the
            # two raises "telling position disabled by next() call" on every
            # poll.
            while True:
                line = fh.readline()
                if not line:
                    break
                start = fh.tell()
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError as exc:
                    _log(f"skipping malformed queue line: {exc}")
                    continue
                try:
                    process_item(item)
                except Exception as exc:  # noqa: BLE001 - never crash the consumer
                    _log(f"failed processing an item: {exc}")
                processed += 1
    except OSError as exc:
        _log(f"could not read queue: {exc}")
        return processed
    _save_cursor(start)
    return processed


def consume_forever(stop_event):
    """Poll the queue until `stop_event` is set."""
    _log("executor consumer started")
    while not stop_event.is_set():
        try:
            consume_once()
        except Exception as exc:  # noqa: BLE001
            _log(f"consume loop error: {exc}")
        stop_event.wait(POLL_SECONDS)
    _log("executor consumer stopped")


if __name__ == "__main__":
    import threading
    consume_forever(threading.Event())
