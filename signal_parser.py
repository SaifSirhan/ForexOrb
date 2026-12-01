"""Telegram gold-signal parser (Phase 7).

One job: turn a raw Telegram message into a structured signal dict, or None
when the message is not a trade signal. The judgement is delegated to
DeepSeek with a strict system prompt and temperature 0; this module only
owns the request, the response hygiene, and the schema check.

Rejections are returned, never raised: a malformed message must not take
down the caller's loop.

  import signal_parser
  parsed = signal_parser.parse(text)   # dict | None
"""

import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()  # DEEPSEEK_API_KEY lives in .env only

API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
REQUEST_TIMEOUT = 60
# The endpoint occasionally returns an empty content string even at
# temperature 0 (observed on the same input that succeeds on a retry). One
# retry turns that into a real answer; an empty reply is never treated as a
# rejection on the first try, because a silently dropped signal is exactly
# the failure mode this pipeline must not have.
#
# Only an EMPTY string ("" after fence stripping) triggers a retry. An
# explicit "null" is the model's deliberate non-signal verdict and returns
# immediately - retrying it would just burn calls to get the same null.
EMPTY_RETRIES = 2

SYSTEM_PROMPT = """You extract gold trade signals from Telegram messages. Output ONLY valid JSON, no prose, no markdown fences.

A signal MUST contain:
- an asset: GOLD, XAUUSD, or GC=F (case-insensitive)
- a side: BUY / LONG / SELL / SHORT
- at least one numeric level for SL

Entry is OPTIONAL. TP is OPTIONAL (0, 1, or 2 levels).

Output schema:
{"symbol": "XAUUSD", "side": "BUY"|"SELL", "entry_low": <float|null>, "entry_high": <float|null>,
 "sl": <float>, "tp1": <float|null>, "tp2": <float|null>}

If the message is NOT a signal, output exactly: null
A message is NOT a signal if it lacks both an asset and a side, or lacks any numeric SL.
Messages in any language are fine - Malay, English, mixed. Judge only by the presence of asset + side + SL + numbers.
Reject: account updates, feedback posts, advertisements, motivational text, emoji-only posts, hype, "good morning" posts."""

# The schema keys every accepted payload must carry, and nothing else.
_SCHEMA_KEYS = ("symbol", "side", "entry_low", "entry_high", "sl", "tp1", "tp2")
_VALID_SIDES = ("BUY", "SELL")


class ParseError(Exception):
    """Internal marker for a transport/API failure. Never escapes parse()."""


def _strip_fences(text):
    """Drop a ```json ... ``` wrapper, if the model added one anyway."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s[3:]
        if s[:4].lower() == "json":
            s = s[4:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def _coerce(parsed):
    """Validate a decoded payload against the schema, or return None.

    Only an exact match is accepted: every schema key present, no extra
    keys, side already normalised to BUY/SELL, and sl a real number. A
    partial or off-schema dict is treated as a rejection, not repaired -
    guessing at a half-formed signal is how a bad trade gets placed.
    """
    if not isinstance(parsed, dict):
        return None
    if set(parsed.keys()) != set(_SCHEMA_KEYS):
        return None

    side = parsed.get("side")
    if isinstance(side, str):
        side = side.strip().upper()
    if side not in _VALID_SIDES:
        return None

    sl = parsed.get("sl")
    if isinstance(sl, bool) or not isinstance(sl, (int, float)):
        return None

    def _opt_num(v):
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v)

    entry_low = _opt_num(parsed.get("entry_low"))
    entry_high = _opt_num(parsed.get("entry_high"))
    tp1 = _opt_num(parsed.get("tp1"))
    tp2 = _opt_num(parsed.get("tp2"))

    symbol = parsed.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        return None

    return {
        "symbol": symbol.strip().upper(),
        "side": side,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "sl": float(sl),
        "tp1": tp1,
        "tp2": tp2,
    }


def _log_tokens(usage):
    """Console cost line, same shape as chat_panel's [tokens] output.

    hit_rate is over the prompt tokens the cache was asked about (hit+miss),
    which can sum to less than prompt_tokens; the zero case is guarded.
    """
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or 0)
    cache_hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_miss = int(usage.get("prompt_cache_miss_tokens") or 0)
    denom = cache_hit + cache_miss
    rate = f"{cache_hit / denom:.0%}" if denom else "n/a"
    print(f"[tokens] prompt={prompt} completion={completion} "
          f"total={total} hit={cache_hit} miss={cache_miss} "
          f"hit_rate={rate}", flush=True)


def _request_content(key, text):
    """One model call. Returns (content, usage) or None on failure.

    None means the request or response envelope failed (transport, HTTP,
    JSON shape) - distinct from an empty string, which is a valid but empty
    model reply that the caller may retry. Usage is logged here so every
    billable call is counted, including ones that end up retried.
    """
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text or ""},
        ],
        "temperature": 0,
        "max_tokens": 200,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(API_URL, json=payload, headers=headers,
                             timeout=REQUEST_TIMEOUT)
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
        usage = data.get("usage") or {}
        content = data["choices"][0]["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError):
        return None

    _log_tokens(usage)
    return content, usage


def parse(text):
    """Parse one Telegram message into a signal dict, or None.

    Returns None for a non-signal, a malformed model reply, a transport
    failure, or a missing API key. Never raises.

    An empty model reply is retried a small fixed number of times before it
    is accepted as a rejection, because the endpoint intermittently returns
    empty content for a message it parses correctly on the next call. Only
    an explicit "null" (or a reply that fails the schema) is a real
    rejection.
    """
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None

    for attempt in range(EMPTY_RETRIES + 1):
        result = _request_content(key, text)
        if result is None:
            return None  # transport/envelope failure: retrying is not useful
        content, _usage = result

        cleaned = _strip_fences(content)
        if not cleaned:
            if attempt < EMPTY_RETRIES:
                continue  # transient empty reply: try again
            return None
        if cleaned.lower() == "null":
            # Deliberate non-signal verdict: return now, do NOT retry.
            return None

        try:
            decoded = json.loads(cleaned)
        except (ValueError, TypeError):
            return None

        if decoded is None:
            return None
        return _coerce(decoded)

    return None
