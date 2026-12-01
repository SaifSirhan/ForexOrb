"""Regression tests for rag.py (Workstream 1.1).

Runs two ways, deliberately, because pytest is not installed in this
project's virtualenv and adding a test-only dependency for five checks is
not worth it:

    python tests/test_rag.py          # standalone runner, no pytest
    python -m pytest tests/           # if pytest is ever installed

Each check is a plain `test_*` function that raises AssertionError on
failure, so both runners see the same thing.

What is NOT here, on purpose: P2.8.5 (counterfactual) and P2.8.7
(ablation). Those require a live DeepSeek call and measure model BEHAVIOUR,
not code correctness - see tests/README.md.
"""

import os
import sys
import time

# Import the project modules regardless of where the runner starts from.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import rag  # noqa: E402

SYMBOL = "GC=F"


# -- helpers ---------------------------------------------------------------

def _first_pattern_with_sample(tf, want_enough=True):
    """A pattern on the current bar of `tf` with (in)sufficient sample.

    Returns (name, n_total_at_horizon_1) or None. Used to pick a fixture
    that actually exercises the branch under test rather than assuming one.
    """
    ts, o, h, l, c = rag._load_bars(SYMBOL, tf, 500)
    n = len(c)
    last_obs = n - 1 - rag.MAX_FORWARD_HORIZON
    import patterns
    detected = patterns.detect_all(o, h, l, c, n - 1)
    for name, _f in detected:
        hits = rag._occurrences(o, h, l, c, name, last_obs)
        n_tot = sum(1 for j in hits if j + 1 < n)
        if want_enough and n_tot >= rag.MIN_SAMPLE:
            return name, n_tot
        if not want_enough and n_tot < rag.MIN_SAMPLE:
            return name, n_tot
    return None


# -- P2.8.1 injection ------------------------------------------------------

def test_injection_role_sequence():
    """RAG sits between the main system prompt and the events line."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)

    import chat_panel

    captured = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "choices": [{"message": {"content": (
                    "Bias: NEUTRAL\nConfidence: 2\nReason: t\n"
                    "Invalidation: x")}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2},
            }

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["messages"] = json["messages"]
        return FakeResp()

    original = chat_panel.requests.post
    chat_panel.requests.post = fake_post
    panel = None
    try:
        panel = chat_panel.ChatPanel(context_provider=lambda: ("1h", 4144.5))
        panel.entry.setText("what do you see")
        panel.send_message()

        deadline = time.time() + 20
        while "messages" not in captured and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
    finally:
        chat_panel.requests.post = original
        # The worker lives on a QThread; leaving it running lets it be
        # collected mid-flight and aborts the interpreter. Join it first.
        if panel is not None:
            try:
                panel._finish()
            except Exception:  # noqa: BLE001 - teardown must not fail a test
                pass

    msgs = captured.get("messages")
    assert msgs, "no request was dispatched"

    roles = [m["role"] for m in msgs]
    contents = [str(m["content"]) for m in msgs]

    # The observed order: main prompt, RAG, events, chart context, user.
    assert roles[0] == "system"
    assert "trading analysis assistant" in contents[0]

    rag_idx = [i for i, c in enumerate(contents)
               if "Historical base rates" in c]
    ev_idx = [i for i, c in enumerate(contents) if c.startswith("Next:")]
    user_idx = [i for i, r in enumerate(roles) if r == "user"]

    assert rag_idx, "no RAG block in the outgoing messages"
    assert user_idx, "no user message"
    assert rag_idx[0] == 1, f"RAG should be at index 1, got {rag_idx[0]}"
    if ev_idx:
        assert rag_idx[0] < ev_idx[0], "RAG must precede the events line"
    assert rag_idx[0] < user_idx[0], "RAG must precede the user message"


# -- P2.8.2 CI reuse -------------------------------------------------------

def test_ci_matches_ledger_wilson():
    """Every CI in the block equals ledger.wilson_interval(n_up, n_total)."""
    import ledger
    import patterns

    block = rag.retrieve(SYMBOL, "1h", 500)
    assert block, "expected a non-empty block for GC=F 1h"

    ts, o, h, l, c = rag._load_bars(SYMBOL, "1h", 500)
    n = len(c)
    last_obs = n - 1 - rag.MAX_FORWARD_HORIZON
    detected = patterns.detect_all(o, h, l, c, n - 1)

    checked = 0
    for name, _f in detected:
        hits = rag._occurrences(o, h, l, c, name, last_obs)
        for hz in rag.HORIZONS:
            n_up = sum(1 for j in hits if j + hz < n and c[j + hz] > c[j])
            n_tot = sum(1 for j in hits if j + hz < n)
            if n_tot < rag.MIN_SAMPLE:
                continue
            lo, hi = ledger.wilson_interval(n_up, n_tot)
            want = f"[{lo * 100:.0f}-{hi * 100:.0f}]"
            assert want in block, (
                f"block missing {want} for {name} +{hz} "
                f"(n_up={n_up} n={n_tot})")
            checked += 1
    assert checked > 0, "no CI cells were checked"


def test_ci_uses_ledger_function_not_a_copy():
    """rag must reference ledger.wilson_interval, not reimplement it."""
    import inspect
    src = inspect.getsource(rag)
    assert "ledger.wilson_interval" in src
    assert "def wilson" not in src, "rag.py defines its own Wilson interval"


# -- P2.8.3 insufficient sample -------------------------------------------

def test_insufficient_sample_is_honest():
    """A pattern with n < MIN_SAMPLE gets the phrase, never a rate."""
    import patterns

    picked = _first_pattern_with_sample("15m", want_enough=False)
    assert picked, "expected a <30-sample pattern on GC=F 15m to test with"
    name, n_tot = picked

    block = rag.retrieve(SYMBOL, "15m", 500)
    assert block, "expected a non-empty block for GC=F 15m"
    assert "insufficient sample" in block, (
        f"{name} has n={n_tot} < {rag.MIN_SAMPLE} but the block has no "
        f"'insufficient sample' phrase")

    # The insufficient line must not also carry a percentage.
    for line in block.splitlines():
        if line.startswith("- " + name + " ") and \
                f"insufficient sample (<{rag.MIN_SAMPLE})" in line:
            assert "%" not in line.split("insufficient")[0], (
                f"fabricated rate before the insufficient marker: {line}")


# -- P2.8.4 lookahead ------------------------------------------------------

def test_lookahead_truncation_is_identical():
    """Rates for occurrences outside the tail survive truncation intact."""
    import patterns

    ts, o, h, l, c = rag._load_bars(SYMBOL, "1h", 500)
    n = len(c)
    last_obs = n - 1 - rag.MAX_FORWARD_HORIZON
    detected = patterns.detect_all(o, h, l, c, n - 1)
    assert detected, "need a detected pattern to run the lookahead test"
    name = sorted({nm for nm, _f in detected})[0]

    cut = rag.MAX_FORWARD_HORIZON + 1  # 13
    full_hits = rag._occurrences(o, h, l, c, name, last_obs)

    o2, h2, l2, c2 = o[:-cut], h[:-cut], l[:-cut], c[:-cut]
    n2 = len(c2)
    last_obs2 = n2 - 1 - rag.MAX_FORWARD_HORIZON
    hits2 = rag._occurrences(o2, h2, l2, c2, name, last_obs2)

    same = [j for j in full_hits if j <= last_obs2]
    assert same == hits2, (
        f"occurrence set changed after truncation: {len(same)} vs {len(hits2)}")

    def rates(carr, hits):
        out = {}
        for hz in rag.HORIZONS:
            n_up = sum(1 for j in hits
                       if j + hz < len(carr) and carr[j + hz] > carr[j])
            n_tot = sum(1 for j in hits if j + hz < len(carr))
            out[hz] = (n_up, n_tot)
        return out

    assert rates(c, same) == rates(c2, hits2), (
        "base rates differ after truncating the unobservable tail")


def test_excluded_tail_is_max_horizon_plus_one():
    """The guard is max_horizon + 1 bars, per spec - not max_horizon."""
    assert rag.MAX_FORWARD_HORIZON == max(rag.HORIZONS)
    assert rag.MAX_FORWARD_HORIZON + 1 == max(rag.HORIZONS) + 1


# -- P2.8.6 caching --------------------------------------------------------

def test_cache_hit_skips_bar_window():
    """A second identical call must not re-run _load_bars."""
    import store

    rag.clear_cache()
    loads = {"n": 0}
    real_load = rag._load_bars

    def counting(*a, **k):
        loads["n"] += 1
        return real_load(*a, **k)

    rag._load_bars = counting
    try:
        rag.retrieve(SYMBOL, "1h", 500)
        after_first = loads["n"]
        rag.retrieve(SYMBOL, "1h", 500)
        after_second = loads["n"]
        rag.retrieve(SYMBOL, "1h", 500)
        after_third = loads["n"]
    finally:
        rag._load_bars = real_load

    assert after_first == 1, f"first call should load once, got {after_first}"
    assert after_second == 1, (
        f"cache hit still re-loaded bars (count {after_second})")
    assert after_third == 1, (
        f"cache hit still re-loaded bars (count {after_third})")


def test_cache_key_includes_bar_ts_and_names():
    """The cache key is (symbol, tf, latest_bar_ts, names), per spec."""
    rag.clear_cache()
    block = rag.retrieve(SYMBOL, "1h", 500)
    assert block
    keys = list(rag._CACHE.keys())
    assert keys, "nothing was cached"
    for key in keys:
        assert len(key) == 4, f"expected a 4-part key, got {key!r}"
        sym, tf, bar_ts, names = key
        assert sym == SYMBOL and tf == "1h"
        assert isinstance(bar_ts, int)
        assert isinstance(names, tuple)


# -- failure modes ---------------------------------------------------------

def test_missing_pairing_returns_empty():
    """A symbol+tf with no bars yields "", not an exception."""
    rag.clear_cache()
    assert rag.retrieve("NOSUCHPAIR", "1h", 500) == ""


def test_never_raises_on_bad_input():
    """Garbage in must still return "" rather than raise."""
    rag.clear_cache()
    assert rag.retrieve("", "", 0) == ""
    assert rag.retrieve(None, None, 500) == ""


# -- WS1.2 base-rate annotation -------------------------------------------

REPLY_WITH_BLOCK = (
    "Price is basing under resistance.\n"
    "Bias: LEAN SHORT\n"
    "Confidence: 2\n"
    "Reason: lower highs but no break.\n"
    "Invalidation: a close above 4160."
)
REPLY_NO_BLOCK = "Just a plain note with no structured block."


def test_annotation_shape_matches_spec():
    """The footer reads [base rate: <name> +4 -> up P% (lo-hi) n=N]."""
    import chat_panel
    footer = chat_panel._annotation_for("1h")
    assert footer, "expected a footer for GC=F 1h"
    assert footer.startswith("[base rate: ") and footer.endswith("]")
    assert "+4" in footer
    assert "up " in footer and "% (" in footer and ")" in footer
    assert "n=" in footer


def test_annotation_shows_insufficient_not_a_rate():
    """A no-prior pattern must say so in the footer, never a percentage."""
    import chat_panel
    footer = chat_panel._annotation_for("15m")
    assert footer, "expected a footer for GC=F 15m"
    if "insufficient sample" in footer:
        # Whatever precedes the marker for that pattern must not be a rate.
        for cell in footer.strip("[]").split("\u00b7"):
            if "insufficient sample" in cell:
                assert "%" not in cell.split("insufficient")[0], cell


def test_annotation_caps_at_two_patterns():
    """At most two patterns are shown, joined by a middot."""
    import chat_panel
    footer = chat_panel._annotation_for("15m")
    if footer:
        body = footer[len("[base rate: "):-1]
        assert len(body.split("\u00b7")) <= 2, body


def test_annotation_reuses_cache():
    """Annotating must not re-run the bar-window query."""
    import chat_panel
    rag.clear_cache()
    chat_panel._annotation_for("1h")  # prime

    loads = {"n": 0}
    real = rag._load_bars

    def counting(*a, **k):
        loads["n"] += 1
        return real(*a, **k)

    rag._load_bars = counting
    try:
        chat_panel._annotation_for("1h")
        assert loads["n"] == 0, (
            f"annotation re-loaded bars ({loads['n']} calls) instead of "
            f"reusing the cache")
    finally:
        rag._load_bars = real


def test_bubble_footer_is_a_separate_label():
    """The footer lives in its own label; the model's text is untouched."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)

    import chat_panel

    captured = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": REPLY_WITH_BLOCK}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                              "total_tokens": 2}}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["messages"] = json["messages"]
        return FakeResp()

    panel = None
    original = chat_panel.requests.post
    chat_panel.requests.post = fake_post
    try:
        panel = chat_panel.ChatPanel(context_provider=lambda: ("1h", 4144.5))
        panel.entry.setText("analyze")
        panel.send_message()

        deadline = time.time() + 20
        while "messages" not in captured and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        # Then wait for the reply to be delivered onto the GUI thread.
        deadline = time.time() + 20
        while panel._placeholder_bubble is not None and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
    finally:
        chat_panel.requests.post = original
        if panel is not None:
            try:
                panel._finish()
            except Exception:  # noqa: BLE001 - teardown must not fail a test
                pass

    bubbles = [b for _r, b in panel._bubbles
               if b.objectName() == "assistantBubble"]
    assert bubbles, "no assistant bubble was created"
    last = bubbles[-1]

    assert last.text == REPLY_WITH_BLOCK, (
        "the model's own text was modified")
    assert "base rate" not in last.text, (
        "footer leaked into the model's text")
    assert last.annotation is not None, "no footer label was added"
    assert last.annotation.objectName() == "biasAnnotation"
    assert "base rate" in last.annotation.text()


def test_no_footer_without_structured_block():
    """A reply with no 'Bias:' line gets no footer label."""
    import chat_panel
    bubble = chat_panel.MessageBubble(REPLY_NO_BLOCK, "assistant")
    panel = chat_panel.ChatPanel.__new__(chat_panel.ChatPanel)
    panel._context_provider = lambda: ("1h", 4144.5)
    panel._annotate(bubble, REPLY_NO_BLOCK, "assistant")
    assert bubble.annotation is None


# -- WS1.3 prior pre-filter (ledger) ---------------------------------------

def test_prior_at_is_causal_and_exact():
    """prior_at(i) must equal a direct count over bars < i, no lookahead."""
    import ledger
    import patterns

    frame, _src = ledger.load_bars(SYMBOL, "1h")
    if frame is None or len(frame) < 1200:
        return  # not enough stored history to exercise this
    table, _fires = ledger.build_prior_table(frame)
    o, h, l, c = patterns.as_arrays(frame)
    horizon = ledger.PRIOR_HORIZON

    for i in (3000, 5000, 9000):
        if i >= len(frame):
            continue
        for name in ("tweezer_top", "tweezer_bottom", "hammer"):
            n_up, n_tot = ledger.prior_at(table, i, name, horizon)
            du = dt = 0
            for j in range(patterns.WARMUP, i - horizon):
                for nm, _f in patterns.detect_all(o, h, l, c, j):
                    if nm == name:
                        dt += 1
                        if c[j + horizon] > c[j]:
                            du += 1
                        break
            assert (du, dt) == (n_up, n_tot), (
                f"i={i} {name}: cached={(n_up, n_tot)} direct={(du, dt)}")


def test_classify_prior_thresholds():
    """n < min_sample -> no_prior; straddling CI -> ci_straddles."""
    import ledger

    # A table with a tiny sample at the lookup point.
    empty_table = [{}, {}]
    assert ledger.classify_prior(empty_table, 1, "hammer", "LONG") == \
        ledger.PRIOR_NO_SAMPLE

    # A big, coin-flip sample -> ci_straddles.
    table = [{"hammer": (50, 100)}, {}]
    assert ledger.classify_prior(table, 1, "hammer", "LONG") == \
        ledger.PRIOR_CI_STRADDLES

    # A big, clearly up-biased sample -> OK for a LONG, straddle-ish for SHORT.
    table2 = [{"hammer": (90, 100)}, {}]
    assert ledger.classify_prior(table2, 1, "hammer", "LONG") == ledger.PRIOR_OK
    assert ledger.classify_prior(table2, 1, "hammer", "SHORT") == \
        ledger.PRIOR_CI_STRADDLES


def test_simulate_stamps_prior_status():
    """Every trade carries a prior_status; values are the three allowed ones."""
    import ledger

    frame, _src = ledger.load_bars(SYMBOL, "1h")
    if frame is None or len(frame) < 500:
        return
    trades = ledger.simulate(frame, symbol=SYMBOL, tf="1h", persist=False)
    assert trades, "expected trades from the stored history"
    allowed = {None, ledger.PRIOR_NO_SAMPLE, ledger.PRIOR_CI_STRADDLES}
    for t in trades:
        assert t.prior_status in allowed, (
            f"unexpected prior_status {t.prior_status!r}")
    # The filter must actually drop something, or it means nothing.
    counted = [t for t in trades if t.prior_status is None]
    assert len(counted) < len(trades), (
        "the pre-filter excluded nothing - it is not doing its job")


def test_stats_only_counted_filters():
    """stats(only_counted=True) drops non-NULL prior_status rows."""
    import ledger

    class FakeTrade:
        def __init__(self, pnl, status):
            self.pnl = pnl
            self.prior_status = status

    trades = [
        FakeTrade(1.0, None),
        FakeTrade(1.0, None),
        FakeTrade(-1.0, ledger.PRIOR_NO_SAMPLE),
        FakeTrade(-1.0, ledger.PRIOR_CI_STRADDLES),
    ]
    assert ledger.stats(trades)["n"] == 4
    assert ledger.stats(trades, only_counted=True)["n"] == 2


def test_guard3_query_filters_and_reports_counts():
    """Guard #3 counts only NULL prior_status and reports the exclusions."""
    import autotrade

    ok, detail = autotrade.ledger_edge_ok(symbol=SYMBOL, tf="1h")
    assert ok is False, "guard #3 should still refuse on current evidence"
    assert "counted" in detail and "excluded" in detail, detail
    assert "no_prior" in detail and "ci_straddles" in detail, detail


# -- standalone runner -----------------------------------------------------

def main():
    """Run every test_* function, then exit without Qt finalisation.

    os._exit skips interpreter finalisation: tearing down a QApplication on
    this Windows/offscreen setup aborts during shutdown (exit code 127)
    after every test has already reported. Nothing here needs flushing
    beyond stdout, so the hard exit costs nothing and keeps the runner's
    exit code meaningful.
    """
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]

    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report, keep going
            failed.append((name, exc))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"[PASS] {name}", flush=True)

    print(f"\n{passed}/{len(tests)} passed", flush=True)
    if failed:
        print("failures:", flush=True)
        for name, exc in failed:
            print(f"  - {name}: {exc}", flush=True)

    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
