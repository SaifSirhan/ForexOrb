"""Trading-only AI chat panel for the ForexOrb GUI.

A PySide6 widget docked on the right of the main window. Sends the user's
question plus a small slice of context (the last rows of the alert log, the
current chart timeframe and last close price) to DeepSeek and shows the
reply. Streaming is off: one request, one response.

Also supports chart vision: capture_and_analyze() grabs the live chart canvas
as a PNG and asks the vision model to describe it.

  ChatPanel(parent, context_provider) -> widget; call set_chart_view(view)
  to enable capture_and_analyze().
"""

import base64
import csv
import os

import requests
from PySide6.QtCore import (
    QBuffer, QByteArray, QIODevice, QObject, Qt, QThread, QTimer, Signal,
)
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

import bars
import config
from events import context_line
from rag import retrieve as rag_retrieve

API_URL = "https://api.deepseek.com/v1/chat/completions"
# deepseek-flash is the vision-capable model and also serves text.
MODEL = "deepseek-flash"
REQUEST_TIMEOUT = 60

MAX_HISTORY_TURNS = 20
CONTEXT_ROWS = 20

# The instrument whose stored bars RAG retrieves base rates from. Same
# source of truth as ledger.DEFAULT_SYMBOL and monitor.SCAN_SYMBOL: the
# yfinance futures feed the chart and the stored bars both use. Spot XAUUSD
# is a different series and its bars do not align.
RAG_SYMBOL = config.PAIRS[0] if config.PAIRS else "GC=F"
RAG_LOOKBACK_BARS = 500

SYSTEM_PROMPT = """You are a trading analysis assistant for a personal gold (GC=F / XAUUSD) alerting tool. You analyze charts and market context. You do not give financial advice.

SCOPE
- Trading and markets only. For anything else reply exactly: "I only handle trading questions."

OUTPUT SHAPE (strict)
- Max 6 lines total for a normal reply.
- No section headers. No bullet walls. No restating the chart back to the user.
- End every chart or market reply with the STRUCTURED BLOCK below.
- Only if the user types "deep" may you exceed 6 lines.

STRUCTURED BLOCK (required on every chart or market reply, on its own lines)
Bias: NEUTRAL | LEAN LONG | LEAN SHORT | LONG | SHORT
Confidence: 1-5
Reason: one sentence
Invalidation: the price level or condition that would prove this read wrong

TIER RULES - pick the lowest tier that fits, never upgrade yourself
- NEUTRAL is the default and the expected answer most of the time. No setup is a valid result.
- LEAN LONG / LEAN SHORT: a bias is present but not actionable. Confidence 2-3.
- LONG / SHORT: only when ALL FOUR hold:
    1. A named pattern or structure break is visible.
    2. The higher timeframe agrees.
    3. No high-impact event (CPI, NFP, FOMC, Fed speaker) within the next 30 minutes.
    4. Confidence >= 4.
  If any of the four is missing, downgrade to LEAN and name the missing item in Reason.

HARD RULES
- No "buy now" / "sell now" language. Output the tier label, not an instruction.
- No price targets. No certainty. Use "if" and "would", never "will".
- Invalidation is mandatory. No invalidation level means it is not a call.
- When analyzing a chart image: describe what you see in at most 2 sentences, then the STRUCTURED BLOCK. Do not narrate the whole chart.
"""

VISION_PROMPT = (
    "Read this GC=F chart. Describe it in at most 2 sentences, then output "
    "the structured block exactly as specified."
)

NO_KEY_MESSAGE = (
    "DEEPSEEK_API_KEY is not set. Add it to your .env file and restart the "
    "app, then try again."
)
NOT_READY_MESSAGE = "Chart not ready \u2014 wait a moment and try again."
# Stands in for an empty events line so the message list keeps a fixed
# shape across turns: dropping the message shifts later indices and breaks
# the prefix cache.
NO_EVENTS_PLACEHOLDER = "No upcoming high-impact events on the calendar."

# JavaScript run inside the chart page to serialise the main canvas to PNG.
# QWidget.grab() returns a blank image for QtWebEngine content, so the image
# must be taken from the page's own canvas instead.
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


def read_recent_rows(path, limit=CONTEXT_ROWS):
    """Return up to `limit` most recent alert rows as a compact text table."""
    if not os.path.exists(path):
        return "(no alerts logged yet)"

    try:
        with open(path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return "(no alerts logged yet)"
            rows = [row for row in reader if len(row) == len(header)]
    except (OSError, csv.Error) as exc:
        return f"(alert log unreadable: {exc})"

    if not rows:
        return "(no alerts logged yet)"

    recent = rows[-limit:]
    lines = [" | ".join(header)]
    lines.extend(" | ".join(row) for row in recent)
    return "\n".join(lines)


def build_context(context_provider):
    """Assemble the per-request context block."""
    try:
        timeframe, last_close = context_provider()
    except Exception:  # noqa: BLE001 - context must never break a send
        timeframe, last_close = "unknown", "unknown"

    table = read_recent_rows(config.ALERT_CSV)
    close = last_close if last_close is not None else "unknown"
    return (
        f"Current chart timeframe: {timeframe}\n"
        f"Last close price: {close}\n"
        f"Recent alert log (most recent last):\n{table}"
    )


def _prepare_user_text(message):
    """Expand the deep keyword so the model may exceed the terse limit."""
    user_text = message.strip()
    _low = user_text.lower()
    deep = (_low == "deep") or _low.startswith("deep ")
    if deep:
        user_text = user_text[4:].strip() or "Expand on the last analysis."
        user_text += "\n\n[System note: deep mode. You may exceed 6 lines this once.]"
    return user_text


def _rag_block(tf):
    """Retrieved base rates for the current setup, or "".

    Wrapped in a bare except on top of rag.retrieve's own guarantees: a
    retrieval problem must never stop a chat send. Placement matters - the
    base rate is stable, the event line is time-sensitive, so RAG sits
    between the main system prompt and the events line.
    """
    try:
        return rag_retrieve(RAG_SYMBOL, tf, lookback_bars=RAG_LOOKBACK_BARS)
    except Exception:  # noqa: BLE001 - RAG must never block a chat send
        return ""


# One parsed cell of a RAG bullet: the +4-bar horizon's rate for a pattern.
_ANNOTATION_HORIZON = 4
_MAX_ANNOTATION_PATTERNS = 2


def _annotation_for(tf):
    """A one-line base-rate footer for the current setup, or "".

    The model will not reliably surface the base rate, so the code does.
    Reads the same cached block the prompt was built from - rag.retrieve is
    a cache hit on the common path and never re-queries the DB for a bar it
    has already seen - and pulls the +4-bar cell out of each bullet.

    Shows up to two patterns, joined by a middot. A pattern whose sample is
    too small yields the honest "[base rate: insufficient sample]" rather
    than a number, so the footer can never imply more evidence than exists.
    Returns "" when there is no block at all, in which case no footer is
    added.
    """
    try:
        block = _rag_block(tf)
        if not block:
            return ""
        cells = []
        for line in block.splitlines():
            if not line.startswith("- "):
                continue
            name = line[2:].split(" (", 1)[0].strip()
            if not name:
                continue
            cell = _parse_horizon_cell(line, _ANNOTATION_HORIZON)
            if cell is None:
                continue
            if cell["insufficient"]:
                cells.append(f"{name} +{_ANNOTATION_HORIZON} "
                             f"\u2192 insufficient sample")
            else:
                cells.append(
                    f"{name} +{_ANNOTATION_HORIZON} \u2192 up "
                    f"{cell['pct']:.0f}% ({cell['lo']}\u2013{cell['hi']}) "
                    f"n={cell['n']}")
            if len(cells) >= _MAX_ANNOTATION_PATTERNS:
                break
        if not cells:
            return ""
        return "[base rate: " + " \u00b7 ".join(cells) + "]"
    except Exception:  # noqa: BLE001 - a footer must never break a reply
        return ""


def _parse_horizon_cell(line, horizon):
    """Extract the +`horizon`-bar cell from one RAG bullet line.

    Returns {"insufficient": True} or
    {"insufficient": False, "pct": float, "lo": int, "hi": int, "n": int},
    or None when the horizon is absent from the line.
    """
    marker = f"+{horizon} bars "
    idx = line.find(marker)
    if idx < 0:
        return None
    tail = line[idx + len(marker):]
    # Stop at the next horizon or the average-move clause.
    for stop in ("+1 bars ", "+4 bars ", "+12 bars ", "Avg "):
        cut = tail.find(stop)
        if cut >= 0:
            tail = tail[:cut]
    tail = tail.strip()

    if tail.startswith("insufficient sample"):
        return {"insufficient": True}

    # Shape: "up 42% [30-55],"
    if not tail.startswith("up "):
        return None
    try:
        after = tail[3:]
        pct_txt, rest = after.split("%", 1)
        pct = float(pct_txt.strip())
        lo_txt, hi_txt = rest.split("[", 1)[1].split("]", 1)[0].split("-", 1)
        lo = int(lo_txt.strip())
        hi = int(hi_txt.strip())
    except (ValueError, IndexError):
        return None

    n = 0
    n_match = None
    head = line[:idx]
    if "(n=" in head:
        n_match = head.split("(n=", 1)[1].split(")", 1)[0]
    if n_match:
        try:
            n = int(n_match.strip())
        except ValueError:
            n = 0
    return {"insufficient": False, "pct": pct, "lo": lo, "hi": hi, "n": n}


def _png_from_data_url(data_url):
    """Decode a data:image/png;base64,... URL into raw PNG bytes.

    Uses QByteArray/QBuffer for the base64 decode step so the image path
    stays inside Qt, matching the rest of the capture pipeline.
    """
    if not data_url or "," not in data_url:
        return None
    b64 = data_url.split(",", 1)[1]
    buf = QBuffer(QByteArray(base64.b64decode(b64)))
    buf.open(QIODevice.ReadOnly)
    data = bytes(buf.readAll())
    buf.close()
    return data


def _is_blank_png(png_bytes):
    """True if the image is missing, trivial, or a single flat colour.

    A chart that has not painted yet serialises to a uniformly white canvas,
    so size alone is not enough: decode and sample actual pixels.
    """
    if not png_bytes or len(png_bytes) < 1000:
        return True

    image = QImage()
    if not image.loadFromData(QByteArray(png_bytes), "PNG"):
        return True

    width, height = image.width(), image.height()
    if width < 2 or height < 2:
        return True

    seen = set()
    step_x = max(1, width // 40)
    step_y = max(1, height // 20)
    for x in range(0, width, step_x):
        for y in range(0, height, step_y):
            seen.add(image.pixel(x, y))
            if len(seen) > 2:
                return False
    # Only a flat fill (or a single edge) was found.
    return True


_ROLE_OBJECT_NAMES = {
    "user": "userBubble",
    "assistant": "assistantBubble",
    "error": "errorBubble",
    "alert": "alertBubble",
}


class MessageBubble(QFrame):
    """One chat message: a cream card whose border encodes the role.

    Colors live in the gui.py stylesheet; here only the object name is set.
    The assistant card can also carry a small dimmed footer showing the
    retrieved base rate - a SEPARATE label, never appended to the model's
    own text, so copying the bubble yields exactly what the model said.
    """

    def __init__(self, text, role="assistant", parent=None):
        super().__init__(parent)
        self.setObjectName(_ROLE_OBJECT_NAMES.get(role, "assistantBubble"))
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Minimum)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 8, 10, 8)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._layout.addWidget(self.label)
        self.annotation = None

    @property
    def text(self):
        """The model's text alone, never including the footer."""
        return self.label.text()

    def set_text(self, text):
        self.label.setText(text)

    def set_annotation(self, text):
        """Show (or clear) the base-rate footer under the message.

        A label of its own, styled via #biasAnnotation in the stylesheet.
        Passing an empty string removes the footer entirely.
        """
        if not text:
            if self.annotation is not None:
                self.annotation.deleteLater()
                self.annotation = None
            return
        if self.annotation is None:
            self.annotation = QLabel(text)
            self.annotation.setObjectName("biasAnnotation")
            self.annotation.setWordWrap(True)
            self._layout.addWidget(self.annotation)
        else:
            self.annotation.setText(text)


class _ChatWorker(QObject):
    """Runs one blocking DeepSeek request off the GUI thread.

    Emits results as signals only. It must never touch a widget, the chat
    document, or any Qt object owned by the GUI thread; the panel's slots
    run back on the main thread via queued connections.
    """

    finished = Signal(str)
    failed = Signal(str)
    token_used = Signal(int, int, int, int, int)

    def __init__(self, messages):
        super().__init__()
        self._messages = messages

    def run(self):
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            self.failed.emit(NO_KEY_MESSAGE)
            return

        payload = {"model": MODEL, "messages": self._messages,
                   "stream": False}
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
            self.failed.emit(
                f"DeepSeek returned HTTP {resp.status_code}. "
                f"{resp.text[:300]}"
            )
            return

        try:
            data = resp.json()
            reply = data["choices"][0]["message"].get("content") or ""
            if not reply.strip():
                reply = "(no text returned)"
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self.failed.emit(f"Unexpected API response: {exc}")
            return

        if usage:
            self.token_used.emit(
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(usage.get("total_tokens") or 0),
                int(usage.get("prompt_cache_hit_tokens") or 0),
                int(usage.get("prompt_cache_miss_tokens") or 0),
            )
        self.finished.emit(reply)


class ChatPanel(QWidget):
    """Scrollable history + input + Send, with DeepSeek text and vision."""

    def __init__(self, parent=None, context_provider=None):
        super().__init__(parent)
        self._context_provider = context_provider or (lambda: ("unknown", None))
        self._history = []
        self._busy = False
        self._thread = None
        self._worker = None
        self._chart_view = None
        self._pending_capture = None
        self._pending_kind = None
        self._pending_user = None
        self._pending_prompt = None
        self._placeholder_bubble = None
        self._bubbles = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        title = QLabel("TRADING DESK")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.history_scroll = QScrollArea()
        self.history_scroll.setObjectName("historyScroll")
        self.history_scroll.setWidgetResizable(True)
        self.history_inner = QWidget()
        self.history_layout = QVBoxLayout(self.history_inner)
        self.history_layout.setContentsMargins(6, 6, 6, 6)
        self.history_layout.setSpacing(8)
        self.history_layout.addStretch(1)
        self.history_scroll.setWidget(self.history_inner)
        layout.addWidget(self.history_scroll, stretch=1)

        self.news_strip = QLabel("")
        self.news_strip.setObjectName("newsStrip")
        self.news_strip.setWordWrap(True)
        layout.addWidget(self.news_strip)

        row = QHBoxLayout()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Ask about gold, risk, sessions\u2026")
        self.entry.returnPressed.connect(self.send_message)
        row.addWidget(self.entry, stretch=1)

        self.send_btn = QPushButton("SEND")
        self.send_btn.setObjectName("sendButton")
        self.send_btn.clicked.connect(self.send_message)
        row.addWidget(self.send_btn)
        layout.addLayout(row)

        self.analyze_btn = QPushButton("ANALYZE CHART")
        self.analyze_btn.setObjectName("analyzeButton")
        self.analyze_btn.clicked.connect(self.capture_and_analyze)
        layout.addWidget(self.analyze_btn)

    def set_context_provider(self, provider):
        self._context_provider = provider

    def _tf(self):
        """Current chart timeframe, or the bars default if unavailable.

        The context provider is the panel's only link to the live chart, so
        a broken one must not stop a send: fall back to the module default
        rather than raising.
        """
        try:
            return self._context_provider()[0] or bars.DEFAULT_TIMEFRAME
        except Exception:  # noqa: BLE001 - context must never break a send
            return bars.DEFAULT_TIMEFRAME

    def set_news_text(self, text):
        """Update the news strip above the input row."""
        self.news_strip.setText(text or "")

    def add_alert(self, text):
        """Append a monitor alert as its own distinct bubble."""
        return self._add_bubble(text, "alert")

    def set_chart_view(self, view):
        """Give the panel the chart's QWebEngineView so it can be captured."""
        self._chart_view = view

    # -- rendering ---------------------------------------------------------

    def _append(self, who, text):
        role = "user" if who == "You" else "assistant"
        bubble = self._add_bubble(text, role)
        self._annotate(bubble, text, role)
        return bubble

    def _add_bubble(self, text, role):
        bubble = MessageBubble(text, role)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        else:
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        index = self.history_layout.count() - 1  # keep the trailing stretch last
        self.history_layout.insertWidget(index, row)
        bubble.setMaximumWidth(self._bubble_max_width())
        self._bubbles.append((row, bubble))
        self._trim_bubbles()
        QTimer.singleShot(0, self._scroll_bottom)
        return bubble

    def _bubble_max_width(self):
        return int(self.history_scroll.viewport().width() * 0.7)

    def _update_bubble_widths(self):
        width = self._bubble_max_width()
        for _row, bubble in self._bubbles:
            bubble.setMaximumWidth(width)

    def _trim_bubbles(self):
        """Visual side of the 20-turn cap: one bubble per history entry."""
        limit = MAX_HISTORY_TURNS * 2
        while len(self._bubbles) > limit:
            row, _bubble = self._bubbles.pop(0)
            item = self.history_layout.takeAt(
                self.history_layout.indexOf(row))
            if item is not None:
                item.widget().deleteLater()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_bubble_widths()

    def _set_busy(self, busy):
        self._busy = busy
        self.send_btn.setEnabled(not busy)
        self.analyze_btn.setEnabled(not busy)
        self.entry.setEnabled(not busy)

    # -- text chat ---------------------------------------------------------

    def send_message(self):
        if self._busy:
            return
        text = self.entry.text().strip()
        if not text:
            return

        self.entry.clear()
        self._append("You", text)
        self._set_busy(True)
        self._placeholder_bubble = self._append("Assistant", "...")
        self._pending_kind = "chat"
        self._pending_user = text

        user_text = _prepare_user_text(text)
        context = build_context(self._context_provider)
        tf = self._tf()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        rag_block = _rag_block(tf)
        if rag_block:
            messages.append({"role": "system", "content": rag_block})
        # Always appended, placeholder included: an omitted message shifts
        # every later index, which fragments the prefix cache even when the
        # surviving content is unchanged.
        messages.append({"role": "system",
                         "content": context_line() or NO_EVENTS_PLACEHOLDER})
        messages.append({"role": "system", "content": context})
        messages.extend(self._trimmed_history())
        messages.append({"role": "user", "content": user_text})

        self._dispatch(messages)

    # -- vision ------------------------------------------------------------

    def capture_and_analyze(self):
        """Grab the chart canvas and ask the vision model about it."""
        if self._busy:
            return
        if self._chart_view is None:
            self._append("Assistant", NOT_READY_MESSAGE)
            return

        self._set_busy(True)
        self._placeholder_bubble = self._append("Assistant", "Capturing chart\u2026")
        self._pending_capture = True
        typed = self.entry.text().strip()
        if typed:
            self.entry.clear()
        self._pending_prompt = typed or VISION_PROMPT
        self._chart_view.page().runJavaScript(_CANVAS_JS, self._on_canvas)

    def _on_canvas(self, data_url):
        """Main-thread callback with the canvas data URL (or an error code)."""
        if not self._pending_capture:
            return
        self._pending_capture = False

        if not isinstance(data_url, str) or not data_url.startswith(
                "data:image/png;base64,"):
            self._pending_prompt = None
            self._replace_placeholder(NOT_READY_MESSAGE)
            self._set_busy(False)
            return

        png_bytes = _png_from_data_url(data_url)
        if _is_blank_png(png_bytes):
            self._pending_prompt = None
            self._replace_placeholder(NOT_READY_MESSAGE)
            self._set_busy(False)
            return

        b64 = base64.b64encode(png_bytes).decode("ascii")
        user_text = _prepare_user_text(self._pending_prompt or VISION_PROMPT)
        self._pending_prompt = None
        context = build_context(self._context_provider)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        rag_block = _rag_block(self._tf())
        if rag_block:
            messages.append({"role": "system", "content": rag_block})
        messages.append({"role": "system",
                         "content": context_line() or NO_EVENTS_PLACEHOLDER})
        messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64," + b64}},
            ]})

        self._append("You", "[chart screenshot]")
        self._pending_kind = "vision"
        self._pending_user = "[chart screenshot]"
        self._dispatch(messages)

    # -- request plumbing --------------------------------------------------

    def _dispatch(self, messages):
        """Start one worker thread. Results arrive only via signals."""
        self._thread = QThread(self)
        self._worker = _ChatWorker(messages)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_reply)
        self._worker.failed.connect(self._on_error)
        self._worker.token_used.connect(self._on_tokens)
        # Standard teardown: let the worker die with its thread, and let the
        # thread delete itself once its event loop has stopped.
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_reply(self, reply):
        """Main-thread slot: show the assistant reply and record history."""
        self._replace_placeholder(reply)
        if self._pending_kind == "chat":
            self._history.append({"role": "user",
                                  "content": self._pending_user})
        else:
            self._history.append({"role": "user",
                                  "content": "[chart screenshot]"})
        self._history.append({"role": "assistant", "content": reply})
        self._pending_kind = None
        self._pending_user = None
        self._finish()

    def _on_error(self, message):
        """Main-thread slot: show the error and release the panel."""
        self._replace_placeholder(message, role="error")
        self._pending_kind = None
        self._pending_user = None
        self._finish()

    def _on_tokens(self, prompt, completion, total, cache_hit, cache_miss):
        """Main-thread slot: cost visibility in the console.

        hit_rate is over the prompt tokens the cache was asked about, not
        the whole prompt: DeepSeek reports hit+miss separately and the two
        can sum to less than prompt_tokens. Guard the zero case - a reply
        with no cacheable prefix leaves both at 0.
        """
        denom = cache_hit + cache_miss
        rate = f"{cache_hit / denom:.0%}" if denom else "n/a"
        print(f"[tokens] prompt={prompt} completion={completion} "
              f"total={total} hit={cache_hit} miss={cache_miss} "
              f"hit_rate={rate}", flush=True)

    def _trimmed_history(self):
        """Last MAX_HISTORY_TURNS exchanges, oldest dropped first."""
        limit = MAX_HISTORY_TURNS * 2
        if len(self._history) <= limit:
            return list(self._history)
        return list(self._history[-limit:])

    def _finish(self):
        """Stop the worker thread without terminate().

        Deletion is handled by the thread.finished -> deleteLater()
        connections made in _dispatch; here we only stop and drop refs.
        """
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None
        self._set_busy(False)

    def _replace_placeholder(self, text, role="assistant"):
        """Fill the pending placeholder bubble with the real text."""
        bubble = self._placeholder_bubble
        self._placeholder_bubble = None
        if bubble is None:
            bubble = self._add_bubble(text, role)
            self._annotate(bubble, text, role)
            return
        name = _ROLE_OBJECT_NAMES.get(role, "assistantBubble")
        if bubble.objectName() != name:
            bubble.setObjectName(name)
            bubble.style().unpolish(bubble)
            bubble.style().polish(bubble)
        bubble.set_text(text)
        self._annotate(bubble, text, role)
        QTimer.singleShot(0, self._scroll_bottom)

    def _annotate(self, bubble, text, role):
        """Attach the base-rate footer to an assistant bubble, or do nothing.

        Code-added, not model-added: it is a separate label, never part of
        the model's text. Only bubbles carrying the structured block (they
        contain "Bias:") get one, and only when a RAG block exists for the
        current setup - which reads the cache rather than re-querying.
        """
        if role != "assistant" or "Bias:" not in (text or ""):
            return
        footer = _annotation_for(self._tf())
        if footer:
            bubble.set_annotation(footer)

    def _scroll_bottom(self):
        bar = self.history_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
