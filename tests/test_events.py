"""The economic-calendar context layer (events.py).

Hermetic: every network entry point is replaced with a counter or a stub, and
`_save_calendar` / `_load_cached` are stubbed so no test touches `logs/forex.db`.
What is under test is the *cadence* and the honesty of the fail-closed flag — the
arithmetic that decides whether the desk prints a warning five times an hour and
whether the event blackout can be evaluated at all.

Measured on this install before writing these checks: the Finnhub key is present
(40 chars) and `calendar/economic` answers HTTP 403 on every call, while the
keyless biquote branch returns the gold-relevant rows. So a 403 line is expected
noise, not a broken config — which is why it must not repeat, and why the chain
asks biquote first: a healthy keyless provider never pays for a keyed request.

`_Sandbox(real_chain=True)` keeps the provider-chain walker and stubs only the two
fetchers — `calendar` feeds biquote, `finnhub_rows` feeds Finnhub — which is how
the ordering and warning tests reach `fetch_calendar_any` itself.
"""

import io
import os
import re
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import events  # noqa: E402

_ROWS = [{"ts": datetime(2026, 12, 2, 13, 15, tzinfo=timezone.utc),
          "event": "ADP Nonfarm Employment Change", "importance": 3,
          "actual": None, "forecast": "48.0K"}]


class _Sandbox:
    """Patch every external edge of events.py and restore it on exit."""

    _SAVED = ("fetch_calendar_any", "fetch_calendar", "fetch_calendar_biquote",
              "fetch_dxy", "fetch_10y", "_save_calendar", "_load_cached",
              "_calendar_events", "_dxy", "_teny", "_last_calendar_fetch",
              "_last_good_calendar_at")

    def __init__(self, calendar=None, quotes=None, cached=None,
                 real_chain=False, provider_raises=(), finnhub_rows=None):
        # `calendar` is what the keyless biquote branch returns; the chain
        # asks it first, so it is the default source for every test.
        self.calendar = list(calendar or [])
        self.finnhub_rows = list(finnhub_rows or self.calendar)
        self.quotes = quotes if quotes is not None else {"value": 100.0,
                                                        "dir": "flat"}
        self.cached = list(cached or [])
        self.real_chain = real_chain
        self.provider_raises = set(provider_raises)
        self.order = []
        self.n_calendar = 0
        self.n_dxy = 0
        self.n_10y = 0
        self.saved = []
        self._old = {}

    def _provider(self, name, rows):
        def fetch():
            self.order.append(name)
            if name in self.provider_raises:
                raise RuntimeError(f"{name} HTTP 403")
            return list(rows)
        return fetch

    def _fake_calendar_any(self):
        self.n_calendar += 1
        return list(self.calendar)

    def _fake_dxy(self):
        self.n_dxy += 1
        return dict(self.quotes)

    def _fake_10y(self):
        self.n_10y += 1
        return dict(self.quotes)

    def _fake_save(self, rows):
        self.saved.append(len(rows))

    def _fake_load(self):
        return list(self.cached)

    def __enter__(self):
        for name in self._SAVED:
            self._old[name] = getattr(events, name)
        self._old_warned = set(events._warned)
        events._warned.clear()
        events.fetch_dxy = self._fake_dxy
        events.fetch_10y = self._fake_10y
        events._save_calendar = self._fake_save
        events._load_cached = self._fake_load
        if self.real_chain:
            events.fetch_calendar = self._provider("finnhub",
                                                    self.finnhub_rows)
            events.fetch_calendar_biquote = self._provider("biquote",
                                                           self.calendar)
        else:
            events.fetch_calendar_any = self._fake_calendar_any
        events._last_calendar_fetch = 0.0
        events._last_good_calendar_at = 0.0
        events._calendar_events = []
        return self

    def __exit__(self, *_exc):
        for name, value in self._old.items():
            setattr(events, name, value)
        events._warned = self._old_warned
        return False


def test_biquote_answers_first_and_finnhub_is_never_asked():
    # The reorder's whole payoff: the keyless provider answers, so the
    # unentitled Finnhub call never happens and prints nothing at all.
    with _Sandbox(real_chain=True, calendar=_ROWS,
                  finnhub_rows=[dict(_ROWS[0], event="Should Not Be Read")]) as sb:
        buf = io.StringIO()
        with redirect_stdout(buf):
            got = events.fetch_calendar_any()
        assert [e["event"] for e in got] == ["ADP Nonfarm Employment Change"], got
        assert sb.order == ["biquote"], sb.order
        assert buf.getvalue() == "", buf.getvalue()


def test_the_keyed_provider_is_only_asked_when_biquote_misses():
    # Finnhub stays a fallback, not a ritual: it earns a request only when
    # biquote has nothing, and even then its 403 is stated once.
    with _Sandbox(real_chain=True, calendar=[], provider_raises=("finnhub",)) as sb:
        buf = io.StringIO()
        with redirect_stdout(buf):
            for _ in range(3):
                assert events.fetch_calendar_any() == []
        out = buf.getvalue()
        assert sb.order == ["biquote", "finnhub"] * 3, sb.order
        assert len(re.findall(r"finnhub calendar unavailable", out)) == 1, out
        assert len(re.findall(r"biquote calendar returned no events", out)) == 1, out


def test_a_repeated_provider_failure_prints_one_line():
    # The whole point: a provider that fails identically every time is a fact
    # about this install, not an event worth five lines an hour.
    with _Sandbox(real_chain=True, provider_raises=("biquote",),
                  finnhub_rows=_ROWS) as sb:
        buf = io.StringIO()
        with redirect_stdout(buf):
            first = events.fetch_calendar_any()
            for _ in range(4):
                events.fetch_calendar_any()
        out = buf.getvalue()
        hits = re.findall(r"biquote calendar unavailable", out)
        assert len(hits) == 1, f"the failure printed {len(hits)} times:\n{out}"
        assert "HTTP 403" in out, out
        # The chain still worked: the failure was survivable, not fatal.
        assert [e["event"] for e in first] == ["ADP Nonfarm Employment Change"], first
        assert sb.order == ["biquote", "finnhub"] * 5, sb.order


def test_no_provider_keeps_the_cached_rows():
    with _Sandbox(real_chain=True, provider_raises=("finnhub", "biquote"),
                  cached=[dict(_ROWS[0], event="Stored In DB")]):
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert events.fetch_calendar_any() == [], "a raise must not escape"
            assert events.refresh_if_stale() is True
        assert [e["event"] for e in events._calendar_events] == ["Stored In DB"], \
            events._calendar_events


def test_an_empty_result_never_overwrites_the_news_table():
    with _Sandbox(calendar=[], cached=[dict(_ROWS[0], event="Stored In DB")]) as sb:
        assert events.refresh_if_stale() is True
        assert sb.saved == [], "an empty fetch must not replace stored rows"
        assert events._last_good_calendar_at == 0.0, \
            "an empty fetch may not count as a good calendar"


def test_the_first_call_fetches_and_the_window_blocks_the_rest():
    with _Sandbox(calendar=_ROWS) as sb:
        assert events.refresh_if_stale() is True, "the first call did not fetch"
        assert sb.n_calendar == 1, sb.n_calendar
        for _ in range(4):
            assert events.refresh_if_stale() is False, \
                "a call inside the interval fetched again"
        assert sb.n_calendar == 1, (
            f"{sb.n_calendar} fetches in one {events.FETCH_INTERVAL_MIN}-min "
            "window; the ungated version did one per 5-min GUI timer tick")


def test_quotes_are_skipped_with_the_calendar():
    # One refresh is one refresh: a blocked call must not hand the desk context
    # it never fetched, and DXY/US10Y must not be re-pulled behind the gate.
    with _Sandbox(calendar=_ROWS) as sb:
        events.refresh_if_stale()
        assert (sb.n_dxy, sb.n_10y) == (1, 1), (sb.n_dxy, sb.n_10y)
        events.refresh_if_stale()
        events.refresh_if_stale()
        assert (sb.n_dxy, sb.n_10y) == (1, 1), (sb.n_dxy, sb.n_10y)


def test_a_fetch_older_than_the_interval_refreshes_again():
    interval = events.FETCH_INTERVAL_MIN * 60
    with _Sandbox(calendar=_ROWS) as sb:
        events.refresh_if_stale()
        events._last_calendar_fetch = time.time() - interval - 1
        assert events.refresh_if_stale() is True, "an expired cache never refills"
        assert sb.n_calendar == 2, sb.n_calendar
        # Exactly at the age the window is no longer inside itself.
        events._last_calendar_fetch = time.time() - interval - 1
        assert events.refresh_if_stale() is True


def test_calendar_available_is_fail_closed():
    with _Sandbox(calendar=_ROWS):
        assert events.calendar_available() is False, \
            "a calendar that never answered cannot be 'available'"
        events.refresh_if_stale()
        assert events.calendar_available() is True
        events._last_good_calendar_at = (
            time.time() - 2 * 60 * events.FETCH_INTERVAL_MIN - 1)
        assert events.calendar_available() is False, "stale calendar read as fresh"


def test_a_non_empty_fetch_stamps_the_answer_key():
    with _Sandbox(calendar=_ROWS) as sb:
        events.refresh_if_stale()
        assert [e["event"] for e in events._calendar_events] == \
            ["ADP Nonfarm Employment Change"], events._calendar_events
        assert sb.saved == [1], sb.saved
        assert events._last_good_calendar_at > 0.0
        assert events._last_calendar_fetch > 0.0


def test_the_news_timer_is_faster_than_the_fetch_interval():
    # Documents the relationship the gate depends on: the desk polls on a timer
    # shorter than the interval, so refresh_if_stale is the thing that must
    # throttle. Remove the gate and the console fills up again.
    src = open(os.path.join(_ROOT, "gui.py"), encoding="utf-8").read()
    m = re.search(r"NEWS_REFRESH_MS\s*=\s*([0-9_]+)", src)
    assert m, "NEWS_REFRESH_MS not found in gui.py"
    ms = int(m.group(1).replace("_", ""))
    assert ms < events.FETCH_INTERVAL_MIN * 60_000, (ms, events.FETCH_INTERVAL_MIN)


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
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
