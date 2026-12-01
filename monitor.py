"""Auto-scan monitor for ForexOrb.

Periodically re-analyses the live chart with the DeepSeek vision model and
reports bias changes. GUI-only: there is no daemon and nothing runs while
the app is closed.

The scan cadence is a dropdown (5/10/15/30 minutes, default 15). Each tick:

  1. Read the newest closed bar's timestamp from bars.py. If it matches the
     last scan, skip: no capture, no API call. (Cheap guard first - the
     canvas capture is the expensive step and it runs on the GUI thread.)
  2. Otherwise capture the chart canvas via canvas.toDataURL (never
     QWidget.grab(), which returns blank for WebEngine content), hash the
     PNG, and skip the API call if the hash also matches the last scan.
  3. Otherwise POST the image to DeepSeek, parse the structured block, and
     record a row in scans.

Results leave this object as Qt signals only; no widget is touched from a
worker, and the monitor thread is stopped with quit() + wait(), never
QThread.terminate().

Scan cadence and pause state persist in logs/monitor_state.json. The scans
row carries a `bias` column (added to the schema by Phase C2) so the bias
history is queryable without re-parsing text_response.
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone

import requests
from PySide6.QtCore import QObject, QThread, QTimer, Signal

import bars
import config
import store
from rag import retrieve as rag_retrieve

API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
REQUEST_TIMEOUT = 60

STATE_FILE = os.path.join(config.LOG_DIR, "monitor_state.json")
SCAN_DIR = os.path.join(config.LOG_DIR, "scans")

# Instrument label written to the scans row. The chart, the stored bars and
# the captured image are all the yfinance futures feed (config.PAIRS[0]),
# not spot XAUUSD - so the row must say so. Spot XAUUSD and GC=F differ by a
# $5-15 basis and their bars do not align; mislabelling one as the other
# makes the table lie. One constant so the row dict and the INSERT cannot
# drift apart again.
SCAN_SYMBOL = config.PAIRS[0] if config.PAIRS else "GC=F"

# Bars of history RAG measures base rates over for a scan.
RAG_LOOKBACK_BARS = 500

# Cadence options offered in the dropdown, in minutes. Default 15.
CADENCES = (5, 10, 15, 30)
DEFAULT_CADENCE_MIN = 15

VALID_BIASES = ("NEUTRAL", "LEAN LONG", "LEAN SHORT", "LONG", "SHORT")

# DeepSeek off-peak discount window, in UTC. The provider halves the price
# during 16:30-00:30 UTC and bills full price otherwise; the window wraps
# midnight, so the comparison cannot be a plain between().
OFFPEAK_START = (16, 30)
OFFPEAK_END = (0, 30)


def pricing_window(when=None):
    """Return ("OFF-PEAK"|"PEAK", label) for the given UTC time.

    Display only: nothing branches on this. `when` is a datetime for tests;
    the default is now, in UTC.
    """
    now = when or datetime.now(timezone.utc)
    minutes = now.hour * 60 + now.minute
    start = OFFPEAK_START[0] * 60 + OFFPEAK_START[1]
    end = OFFPEAK_END[0] * 60 + OFFPEAK_END[1]
    if start <= end:
        offpeak = start <= minutes < end
    else:
        offpeak = minutes >= start or minutes < end
    if offpeak:
        return "OFF-PEAK", "DeepSeek pricing: OFF-PEAK (half price)"
    return "PEAK", "DeepSeek pricing: PEAK (full price)"


# The monitor asks the same vision question the panel does, but always names
# the timeframe so the structured block can be attributed in scans.
SCAN_PROMPT = (
    "Read this {tf} gold chart. Describe what you see in at most 2 sentences, "
    "then output the structured block exactly as specified "
    "(Bias / Confidence / Reason / Invalidation)."
)

# JavaScript run inside the chart page to serialise the main canvas to PNG.
# Duplicated from chat_panel deliberately: the monitor must not import the
# chat widget, and the two capture paths are allowed to diverge later.
_CANVAS_JS = """
(function () {
  var canvases = document.querySelectorAll('canvas');
  if (!canvases.length) { return 'NOCANVAS'; }
  var target = null, best = 0;
  for (var i = 0; i < canvases.length; i++) {
    var c = canvases[i];
    if (c.width * c.height > best) { best = c.width * c.height; target = c; }
  }
  if (!target) { return 'NOCANVAS'; }
  try { return target.toDataURL('image/png'); }
  catch (e) { return 'ERR:' + e.message; }
})();
"""


def parse_structured_block(text):
    """Extract Bias / Confidence from a reply, or (None, None).

    Mirrors the panel's contract: the model is asked for a fixed block, but
    a malformed reply must not crash a scan, so this never raises. Returns
    the bias as a normalised upper-case string only when it is one of the
    five valid labels; anything else is treated as absent.
    """
    if not text:
        return None, None

    bias = None
    confidence = None
    for raw in text.splitlines():
        line = raw.strip()
        low = line.lower()
        if low.startswith("bias:"):
            value = line.split(":", 1)[1].strip().upper()
            value = " ".join(value.split())
            if value in VALID_BIASES:
                bias = value
        elif low.startswith("confidence:"):
            tail = line.split(":", 1)[1].strip()
            digits = "".join(ch for ch in tail if ch.isdigit())
            if digits:
                try:
                    confidence = max(1, min(5, int(digits[0])))
                except ValueError:
                    confidence = None
    return bias, confidence


def _png_from_data_url(data_url):
    """Decode a data:image/png;base64,... URL into raw PNG bytes."""
    if not data_url or "," not in data_url:
        return None
    import base64
    try:
        return base64.b64decode(data_url.split(",", 1)[1])
    except (ValueError, TypeError):
        return None


def _rag_block(symbol, tf):
    """Retrieved base rates for the scanned setup, or "".

    Wrapped so a retrieval problem can never fail a scan: the scan's job is
    the vision read, and RAG is grounding on top of it. Slots in as a second
    system message above the image, below the monitor's own prompt.
    """
    try:
        return rag_retrieve(symbol, tf, lookback_bars=RAG_LOOKBACK_BARS)
    except Exception:  # noqa: BLE001 - RAG must never break a scan
        return ""


def _load_state():
    """Read persisted {cadence_min, paused}. Missing/corrupt -> defaults."""
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        cadence = int(data.get("cadence_min", DEFAULT_CADENCE_MIN))
        if cadence not in CADENCES:
            cadence = DEFAULT_CADENCE_MIN
        return {"cadence_min": cadence, "paused": bool(data.get("paused", False))}
    except (OSError, ValueError, TypeError):
        return {"cadence_min": DEFAULT_CADENCE_MIN, "paused": False}


def _save_state(state):
    """Persist monitor state. Failures are non-fatal."""
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
    except OSError:
        pass


class _ScanWorker(QObject):
    """Runs one blocking DeepSeek vision request off the GUI thread."""

    finished = Signal(str, int, int, int, int)   # reply, prompt, completion, hit, miss
    failed = Signal(str)

    def __init__(self, tf, png_bytes, symbol=None):
        super().__init__()
        self._tf = tf
        self._png = png_bytes
        self._symbol = symbol or SCAN_SYMBOL

    def run(self):
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            self.failed.emit("DEEPSEEK_API_KEY is not set")
            return

        import base64
        b64 = base64.b64encode(self._png).decode("ascii")
        messages = [
            {"role": "system", "content":
             "You are a gold trading analysis assistant. Follow the "
             "structured block format exactly. No financial advice."},
        ]
        rag_block = _rag_block(self._symbol, self._tf)
        if rag_block:
            messages.append({"role": "system", "content": rag_block})
        messages.append({"role": "user", "content": [
            {"type": "text", "text": SCAN_PROMPT.format(tf=self._tf)},
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + b64}},
        ]})
        payload = {
            "model": MODEL,
            "stream": False,
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

        try:
            resp = requests.post(API_URL, json=payload, headers=headers,
                                 timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            self.failed.emit(f"Request failed: {exc}")
            return

        if resp.status_code != 200:
            self.failed.emit(f"HTTP {resp.status_code}. {resp.text[:200]}")
            return

        try:
            data = resp.json()
            reply = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self.failed.emit(f"Unexpected API response: {exc}")
            return

        self.finished.emit(
            reply,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            int(usage.get("prompt_cache_hit_tokens") or 0),
            int(usage.get("prompt_cache_miss_tokens") or 0),
        )


class Monitor(QObject):
    """Owns the auto-scan cadence and one scan at a time.

    Signals
      scan_complete(dict)       - one row's worth of result
      bias_changed(str, str, str)  - (old_bias, new_bias, tf)
      scan_failed(str)          - human-readable failure reason

    The capture step is driven by the GUI via request_capture(): the monitor
    cannot reach into QtWebEngine from the worker thread, so the host widget
    runs the JS and hands the data URL back to on_canvas().
    """

    scan_complete = Signal(dict)
    bias_changed = Signal(str, str, str)
    scan_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        state = _load_state()
        self._cadence_min = state["cadence_min"]
        self._paused = state["paused"]

        self._tf = bars.DEFAULT_TIMEFRAME
        self._chart_view = None
        self._on_bias = None
        self._last_bar_ts = None
        self._last_hash = None
        self._last_bias = None
        self._in_flight = False
        self._capture_pending = False

        self._thread = None
        self._worker = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        if not self._paused:
            self._timer.start(self._cadence_min * 60_000)

    # -- configuration -----------------------------------------------------

    def set_chart_view(self, view):
        """Give the monitor the chart's QWebEngineView for capture."""
        self._chart_view = view

    def set_timeframe(self, tf):
        """Follow the GUI's timeframe so scans describe the visible chart."""
        self._tf = tf

    def set_bias_handler(self, handler):
        """Callback invoked (old_bias, new_bias, tf) on every bias change."""
        self._on_bias = handler

    @property
    def cadence_min(self):
        return self._cadence_min

    @property
    def paused(self):
        return self._paused

    # -- lifecycle ---------------------------------------------------------

    def start(self):
        """Begin periodic scanning (respecting the persisted pause state)."""
        self._paused = False
        _save_state(self._state())
        self._timer.start(self._cadence_min * 60_000)

    def pause(self):
        """Stop periodic scanning but keep the last state."""
        self._paused = True
        _save_state(self._state())
        self._timer.stop()

    def set_cadence(self, minutes):
        """Change the scan interval and restart the timer accordingly."""
        minutes = int(minutes)
        if minutes not in CADENCES:
            raise ValueError(f"cadence must be one of {CADENCES}")
        self._cadence_min = minutes
        _save_state(self._state())
        if not self._paused:
            self._timer.start(minutes * 60_000)

    def stop(self):
        """Stop the timer and tear down any in-flight worker thread."""
        self._timer.stop()
        self._stop_thread()

    def _state(self):
        return {"cadence_min": self._cadence_min, "paused": self._paused}

    def _stop_thread(self):
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None

    # -- scan pipeline -----------------------------------------------------

    def _latest_bar_ts(self):
        """Timestamp of the newest closed bar, or None.

        Reads stored bars first (no network); falls back to a network fetch
        only when the table is empty. Returns epoch seconds.
        """
        try:
            with store.connect() as conn:
                row = conn.execute(
                    "SELECT MAX(ts) AS ts FROM bars WHERE tf = ?",
                    (self._tf,),
                ).fetchone()
            if row and row["ts"] is not None:
                return int(row["ts"])
        except Exception:  # noqa: BLE001 - a DB read must not stop a scan
            pass

        try:
            df = bars.fetch(prefer="yfinance", persist=False, tf=self._tf, n=2)
            if df is not None and len(df):
                return int(df.index[-1].timestamp())
        except Exception:  # noqa: BLE001
            return None
        return None

    def _tick(self):
        """Timer slot: cheap bar_ts guard, then request a capture."""
        if self._paused or self._in_flight or self._capture_pending:
            return

        bar_ts = self._latest_bar_ts()
        if bar_ts is not None and bar_ts == self._last_bar_ts:
            # Same closed bar since the last scan: nothing to re-analyse.
            return

        if self._chart_view is None:
            self.scan_failed.emit("chart not ready")
            return

        self._capture_pending = True
        self._pending_bar_ts = bar_ts
        self._chart_view.page().runJavaScript(_CANVAS_JS, self.on_canvas)

    def on_canvas(self, data_url):
        """GUI-thread callback with the canvas data URL (or an error code).

        Hashes the PNG and skips the API call when the image is unchanged,
        which catches the case where a new bar closed but the chart pixels
        did not move (flat bar).
        """
        if not self._capture_pending:
            return
        self._capture_pending = False

        if not isinstance(data_url, str) or not data_url.startswith(
                "data:image/png;base64,"):
            self.scan_failed.emit("chart canvas not ready")
            return

        png = _png_from_data_url(data_url)
        if not png or len(png) < 1000:
            self.scan_failed.emit("chart canvas empty")
            return

        digest = hashlib.sha256(png).hexdigest()
        if digest == self._last_hash:
            # Pixels identical to the last scan: record nothing new.
            self._last_bar_ts = self._pending_bar_ts
            return

        self._in_flight = True
        self._pending_hash = digest
        self._pending_png = png

        self._thread = QThread(self)
        self._worker = _ScanWorker(self._tf, png, symbol=SCAN_SYMBOL)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_scan_ok)
        self._worker.failed.connect(self._on_scan_fail)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_scan_ok(self, reply, token_in, token_out, cache_hit, cache_miss):
        """GUI-thread slot: persist the row and broadcast the result."""
        self._stop_thread()
        self._in_flight = False

        denom = cache_hit + cache_miss
        rate = f"{cache_hit / denom:.0%}" if denom else "n/a"
        print(f"[tokens] scan prompt={token_in} completion={token_out} "
              f"hit={cache_hit} miss={cache_miss} hit_rate={rate}", flush=True)

        bias, confidence = parse_structured_block(reply)
        bar_ts = self._pending_bar_ts
        now = int(time.time())

        image_path = self._save_image(self._pending_png, now)
        self._record_scan(now, bar_ts, image_path, reply, token_in, token_out,
                          bias)

        row = {
            "ts": now,
            "symbol": SCAN_SYMBOL,
            "tf": self._tf,
            "bar_ts": bar_ts,
            "bias": bias,
            "confidence": confidence,
            "text_response": reply,
            "token_in": token_in,
            "token_out": token_out,
        }
        self._last_bar_ts = bar_ts
        self._last_hash = self._pending_hash

        self.scan_complete.emit(row)

        if bias is not None and bias != self._last_bias:
            old = self._last_bias
            self._last_bias = bias
            self.bias_changed.emit(old or "\u2014", bias, self._tf)
            if self._on_bias is not None:
                try:
                    self._on_bias(old, bias, self._tf)
                except Exception:  # noqa: BLE001 - a bad handler is not fatal
                    pass

    def _on_scan_fail(self, message):
        """GUI-thread slot: release the worker and report the failure."""
        self._stop_thread()
        self._in_flight = False
        self.scan_failed.emit(message)

    def _save_image(self, png, when):
        """Write the scanned PNG under logs/scans and return its path."""
        try:
            os.makedirs(SCAN_DIR, exist_ok=True)
            stamp = datetime.fromtimestamp(when, timezone.utc).strftime(
                "%Y%m%d_%H%M%S")
            path = os.path.join(SCAN_DIR, f"{self._tf}_{stamp}.png")
            with open(path, "wb") as fh:
                fh.write(png)
            return path
        except OSError:
            return None

    def _record_scan(self, ts, bar_ts, image_path, text, token_in, token_out,
                     bias):
        """Insert one scans row. Failures are non-fatal."""
        try:
            with store.connect() as conn:
                conn.execute(
                    "INSERT INTO scans (ts, symbol, tf, bar_ts, image_path, "
                    "text_response, token_in, token_out, bias) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (ts, SCAN_SYMBOL, self._tf, bar_ts, image_path, text,
                     token_in, token_out, bias),
                )
                conn.commit()
        except Exception:  # noqa: BLE001 - the DB must never stop the monitor
            pass
