"""bars.py must fetch what it is asked for (Stage 1 prerequisite for peers).

No network: _fetch_yfinance is exercised through an injected yf.Ticker so the
resolution logic is testable on a machine with no connection.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd  # noqa: E402

import bars  # noqa: E402
import config  # noqa: E402

_ASKED = []


class _FakeTicker:
    """Records which ticker was constructed and returns one valid bar."""

    def __init__(self, ticker):
        _ASKED.append(ticker)

    def history(self, period=None, interval=None, auto_adjust=False):
        idx = pd.date_range("2026-01-01", periods=3, freq="15min",
                            tz="UTC")
        return pd.DataFrame(
            {"Open": [1.0, 2.0, 3.0], "High": [1.5, 2.5, 3.5],
             "Low": [0.5, 1.5, 2.5], "Close": [1.2, 2.2, 3.2],
             "Volume": [10.0, 20.0, 30.0]}, index=idx)


class _FakeYf:
    """Stands in for the yfinance module: bars.py calls yf.Ticker(...)."""

    Ticker = _FakeTicker


def _fetch(symbol):
    global _ASKED
    _ASKED = []
    real = bars.yf
    bars.yf = _FakeYf
    try:
        out = bars._fetch_yfinance(symbol, "15m", 3, period="5d")
    finally:
        bars.yf = real
    return out, _ASKED[-1] if _ASKED else None


def test_peer_symbol_is_not_replaced_by_the_target():
    """Before the fix this fetched GC=F for ^VIX and filed the rows as GC=F."""
    out, asked = _fetch("^VIX")
    assert asked == "^VIX", f"fetched {asked!r} when asked for ^VIX"
    df, resolved = out
    assert resolved == "^VIX", resolved
    assert len(df) == 3


def test_every_registered_peer_fetches_itself():
    for peer in config.PEERS:
        out, asked = _fetch(peer)
        assert asked == peer, (peer, asked)


def test_spot_gold_maps_to_the_futures_feed_and_says_so():
    """XAUUSD=X is unreliable on yfinance, so spot resolves to GC=F. The
    returned instrument is what gets stored, which is what keeps the two
    series from merging."""
    out, asked = _fetch("XAUUSD")
    _df, resolved = out
    assert asked == "GC=F", asked
    assert resolved == "GC=F", resolved


def test_unregistered_symbol_raises():
    try:
        _fetch("NOT_A_TICKER")
    except config.UnknownInstrument:
        return
    raise AssertionError("an unregistered symbol was fetched without a record")


def test_frame_contract_survives():
    out, _asked = _fetch("GC=F")
    df, _resolved = out
    assert df.index.tz is not None
    assert str(df.index.tz).upper() in ("UTC", "UTC+00:00")
    for col in ("Open", "High", "Low", "Close"):
        assert col in df.columns
    assert df["Close"].notna().all()
    assert df.index.is_monotonic_increasing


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
