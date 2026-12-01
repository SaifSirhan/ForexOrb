"""One-shot MetaTrader 5 probe for ForexOrb.

Run this *after* opening the MetaTrader 5 terminal, logging into a demo
account, and enabling Tools -> Options -> Expert Advisors -> "Allow
algorithmic trading". Until the terminal is running, initialize() fails with
(-10005, 'IPC timeout') and there is nothing to probe.

It prints, in order:
  - whether the Python package and the terminal are reachable
  - the account's trade_mode, spelled out as DEMO / REAL / CONTEST
  - the exact broker symbol name for gold (XAUUSD vs XAUUSD.m vs GOLD ...)
  - the measured server-timezone offset, and a sample of recent bars

  & "C:\\Users\\USER\\.pyenv\\pyenv-win\\versions\\3.11.9\\python.exe" mt5_probe.py
"""

import sys
import time as _time

import bars

TRADE_MODES = {
    0: "DEMO",
    1: "CONTEST",
    2: "REAL",
}


def main():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("FAIL: MetaTrader5 package is not installed in this interpreter.")
        print(f"interpreter: {sys.executable}")
        return 1

    print(f"package   : MetaTrader5 {getattr(mt5, '__version__', '?')}")
    print(f"interpreter: {sys.executable}")
    print()

    if not mt5.initialize():
        code, message = mt5.last_error()
        print(f"FAIL: mt5.initialize() -> ({code}, {message!r})")
        print()
        print("Likely cause: the MetaTrader 5 terminal is not running, or no")
        print("account is logged in. Open MT5, log into a demo account, enable")
        print("Tools -> Options -> Expert Advisors -> Allow algorithmic")
        print("trading, then run this script again.")
        return 1

    try:
        terminal = mt5.terminal_info()
        account = mt5.account_info()

        if terminal is not None:
            print(f"terminal  : {terminal.name} build {terminal.build}")
            print(f"company   : {terminal.company}")
            print(f"connected : {terminal.connected}")

        if account is None:
            print("FAIL: no account is logged in (account_info() is None).")
            return 1

        mode = TRADE_MODES.get(account.trade_mode, f"UNKNOWN({account.trade_mode})")
        print(f"account   : {account.login} @ {account.server}")
        print(f"trade_mode: {mode}")
        print(f"balance   : {account.balance} {account.currency}")
        if mode == "REAL":
            print()
            print("WARNING: this is a REAL account, not a demo. broker.py will")
            print("refuse to send orders against it.")

        symbol = bars.resolve_symbol(mt5)
        print()
        if symbol is None:
            print("FAIL: no gold symbol found (looked for XAU*, GOLD).")
            print("Available symbol count:", mt5.symbols_total())
            return 1

        print(f"gold symbol: {symbol}")
        info = mt5.symbol_info(symbol)
        if info is not None:
            print(f"  digits    : {info.digits}")
            print(f"  spread    : {info.spread} points")
            print(f"  point     : {info.point}")

        if not mt5.symbol_select(symbol, True):
            print(f"  (warning: could not add {symbol} to Market Watch)")

        offset = bars.probe_broker_offset(mt5)
        print(f"\nserver UTC offset: {offset:+d} s ({offset / 3600:+.1f} h)")

        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 5)
        if rates is not None and len(rates):
            print("\nlast 5 H1 bars (server time after offset -> UTC):")
            for r in rates:
                utc = _time.strftime("%Y-%m-%d %H:%M",
                                     _time.gmtime(int(r["time"]) - offset))
                print(f"  {utc} UTC  O {r['open']:.2f}  H {r['high']:.2f} "
                      f"L {r['low']:.2f}  C {r['close']:.2f}")
        else:
            print("  (no bars returned - symbol may still be loading history)")

        print("\nOK: probe complete.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
