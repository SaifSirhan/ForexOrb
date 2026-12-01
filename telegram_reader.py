"""Telegram channel reader for ForexOrb (Phase 7).

Long-lived process. Watches every channel listed in
logs/telegram_channels.json and appends each new message to
logs/telegram_queue.jsonl (one JSON object per line), which the executor
consumes. It places no orders itself - reading and acting are deliberately
separated so a parser or broker fault can never corrupt the reader's
cursor.

Dedup is two-layered: a message already present in the queue file or in the
telegram_signals table is skipped, so a restart cannot double-queue and a
re-consumed queue line cannot double-trade.

Run:  python telegram_reader.py
First run logs in interactively (phone + code); later runs are silent via
logs/telegram.session.
"""

import asyncio
import json
import os
import threading
import time

from dotenv import load_dotenv

import config

load_dotenv()  # TELEGRAM_API_ID / TELEGRAM_API_HASH live in .env only

SESSION_PATH = os.path.join(config.LOG_DIR, "telegram.session")
CHANNELS_PATH = os.path.join(config.LOG_DIR, "telegram_channels.json")
QUEUE_PATH = os.path.join(config.LOG_DIR, "telegram_queue.jsonl")
KILL_SWITCH_PATH = os.path.join(config.LOG_DIR, "telegram_trading.off")

_lock = threading.Lock()


def _log(message):
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[reader {ts}Z] {message}", flush=True)


def load_channels():
    """Channels to watch from logs/telegram_channels.json.

    Accepts either a bare JSON list (["@a", "@b"]) or an object wrapping
    one ({"channels": [...]}) - both shapes show up in the wild and neither
    should be silently ignored. Creates the file with an empty list if
    missing, so a fresh install starts clean rather than crashing on a
    missing config.
    """
    if not os.path.exists(CHANNELS_PATH):
        _write_default_channels()
        _log(f"no channels file; created default at {CHANNELS_PATH}")
        return []
    try:
        with open(CHANNELS_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
    except (ValueError, OSError) as exc:
        # Genuinely unreadable or empty (e.g. truncated by an interrupted
        # write): repair to the default. A valid parse of any shape is never
        # healed - only a parse failure reaches this branch.
        _log(f"channels file unreadable ({exc}); resetting to []")
        _write_default_channels()
        return []

    if isinstance(data, dict):
        data = data.get("channels", [])
    if not isinstance(data, list):
        _log(f"channels file has unexpected shape "
             f"({type(data).__name__}); treating as 0 channels")
        return []

    data = [c for c in data if isinstance(c, (str, int))]
    _log(f"loaded {len(data)} channels from {CHANNELS_PATH}")
    return data


def _write_default_channels():
    """Write the empty-list default channels file, creating logs/ if needed."""
    try:
        os.makedirs(os.path.dirname(CHANNELS_PATH), exist_ok=True)
        with open(CHANNELS_PATH, "w", encoding="utf-8") as fh:
            json.dump([], fh, indent=2)
    except OSError as exc:
        _log(f"could not write default {CHANNELS_PATH}: {exc}")


def kill_switch_on():
    """True while the trading kill switch file exists."""
    return os.path.exists(KILL_SWITCH_PATH)


def _queued_keys():
    """(channel, message_id) pairs already present in the queue file."""
    keys = set()
    if not os.path.exists(QUEUE_PATH):
        return keys
    try:
        with open(QUEUE_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                keys.add((obj.get("channel"), obj.get("message_id")))
    except OSError:
        pass
    return keys


def _db_keys():
    """(channel, message_id) pairs already recorded in telegram_signals."""
    keys = set()
    try:
        import store
        with store.connect() as conn:
            for row in conn.execute(
                    "SELECT channel, message_id FROM telegram_signals"):
                keys.add((row["channel"], row["message_id"]))
    except Exception as exc:  # noqa: BLE001 - a DB hiccup must not stop reads
        _log(f"could not read telegram_signals for dedup: {exc}")
    return keys


def queue_message(ts, channel, message_id, text):
    """Append one message to the queue file unless already seen.

    Returns True when the line was written, False when it was a duplicate.
    The write is line-buffered and flushed so the executor tailing the file
    sees the message immediately.
    """
    with _lock:
        if (channel, message_id) in _queued_keys():
            return False
        if (channel, message_id) in _db_keys():
            return False
        item = {
            "ts": int(ts),
            "channel": channel,
            "message_id": message_id,
            "text": text or "",
        }
        if kill_switch_on():
            item["paused"] = True
        with open(QUEUE_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            fh.flush()
    return True


def _message_text(message):
    """Best-effort plain text from a Telethon message, or None."""
    text = getattr(message, "message", None)
    if text:
        return text
    raw = getattr(message, "raw_text", None)
    return raw or None


async def run_reader(stop_event=None):
    """Connect to Telegram and queue messages from the watched channels."""
    api_id = os.getenv("TELEGRAM_API_ID")
    api_hash = os.getenv("TELEGRAM_API_HASH")
    if not api_id or not api_hash:
        _log("TELEGRAM_API_ID / TELEGRAM_API_HASH not set; refusing to start")
        return

    try:
        from telethon import TelegramClient, events
    except ImportError as exc:
        _log(f"telethon is not installed: {exc}")
        return

    channels = load_channels()
    if not channels:
        _log(f"no channels configured in {CHANNELS_PATH}; idling")

    client = TelegramClient(SESSION_PATH, int(api_id), api_hash)

    @client.on(events.NewMessage(chats=channels or None))
    async def _on_new(event):
        try:
            channel = getattr(event, "chat_id", None)
            message_id = getattr(event, "id", None)
            text = _message_text(event.message)
            if message_id is None or text is None:
                return
            ts = int(getattr(event.message, "date", None).timestamp()) \
                if getattr(event.message, "date", None) else int(time.time())
            wrote = queue_message(ts, channel, message_id, text)
            if wrote:
                tag = " (paused)" if kill_switch_on() else ""
                _log(f"queued {channel}/{message_id}{tag}")
        except Exception as exc:  # noqa: BLE001 - one bad message must not kill the loop
            _log(f"failed to queue a message: {exc}")

    await client.start()
    _log(f"connected; watching {len(channels)} channel(s)")
    if stop_event is None:
        await client.run_until_disconnected()
    else:
        while not stop_event.is_set():
            await asyncio.sleep(1)
        await client.disconnect()


def main():
    """Start the reader, with the executor as a consumer thread."""
    import telegram_executor

    os.makedirs(config.LOG_DIR, exist_ok=True)

    stop = threading.Event()
    consumer = threading.Thread(
        target=telegram_executor.consume_forever, args=(stop,),
        name="telegram-executor", daemon=True)
    consumer.start()

    try:
        asyncio.run(run_reader())
    except KeyboardInterrupt:
        _log("interrupted; shutting down")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
