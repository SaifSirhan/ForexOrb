# test_trade.py — prove MT5 demo trading works end-to-end.
# Safe: refuses if account is not DEMO. Only closes the position it opened (magic 990001).
# Run: & "C:\Users\USER\.pyenv\pyenv-win\versions\3.11.9\python.exe" test_trade.py

import sys, time
import MetaTrader5 as mt5

VOLUME = 0.01
MAGIC  = 990001
TAG    = "cap-test"

def find_gold():
    for s in ("XAUUSD", "XAUUSD.m", "XAUUSD#", "GOLD", "GOLD.m"):
        if mt5.symbol_info(s) is not None:
            return s
    for s in mt5.symbols_get() or []:
        u = s.name.upper()
        if "XAU" in u or "GOLD" in u:
            return s.name
    return None

def main():
    if not mt5.initialize():
        print("FAIL: mt5.initialize()", mt5.last_error()); return 1
    acc = mt5.account_info()
    if acc is None:
        print("FAIL: account_info()", mt5.last_error()); mt5.shutdown(); return 1

    mode = "DEMO" if acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else "NOT-DEMO"
    print(f"server={acc.server} mode={mode}")
    if mode != "DEMO":
        print("REFUSED: not a DEMO account."); mt5.shutdown(); return 2

    sym = find_gold()
    if not sym:
        print("FAIL: no gold symbol found"); mt5.shutdown(); return 1
    mt5.symbol_select(sym, True)
    info = mt5.symbol_info(sym)
    tick = mt5.symbol_info_tick(sym)
    print(f"symbol={sym} bid={tick.bid} ask={tick.ask} "
          f"vol_min={info.volume_min} step={info.volume_step}")

    vol = max(VOLUME, info.volume_min)
    if info.volume_step:
        vol = round(round(vol / info.volume_step) * info.volume_step, 2)

    def send(**kw):
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": vol,
            "deviation": 30,
            "magic": MAGIC,
            "comment": TAG,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
            **kw,
        }
        r = mt5.order_send(req)
        if r is None:
            print(f"  order_send None: {mt5.last_error()}")
            return None
        if r.retcode != mt5.TRADE_RETCODE_DONE:
            req["type_filling"] = mt5.ORDER_FILLING_FOK
            r2 = mt5.order_send(req)
            return r2 or r
        return r

    print("BUY...")
    r = send(type=mt5.ORDER_TYPE_BUY, price=tick.ask)
    if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"FAIL buy: retcode={getattr(r,'retcode',None)} "
              f"comment={getattr(r,'comment',None)}")
        mt5.shutdown(); return 1
    print(f"  done ticket={r.order} deal={r.deal} price={r.price}")

    time.sleep(1.0)
    pos = [p for p in (mt5.positions_get(symbol=sym) or []) if p.magic == MAGIC]
    print(f"open (ours): {len(pos)}")
    for p in pos:
        print(f"  ticket={p.ticket} type={p.type} vol={p.volume} "
              f"open={p.price_open} profit={p.profit}")

    for p in pos:
        ctick = mt5.symbol_info_tick(sym)
        ctype = (mt5.ORDER_TYPE_SELL if p.type == mt5.POSITION_TYPE_BUY
                 else mt5.ORDER_TYPE_BUY)
        cprice = ctick.bid if ctype == mt5.ORDER_TYPE_SELL else ctick.ask
        print(f"CLOSE ticket={p.ticket}...")
        cr = send(type=ctype, price=cprice, position=p.ticket)
        print(f"  retcode={getattr(cr,'retcode',None)} "
              f"comment={getattr(cr,'comment',None)}")

    time.sleep(1.0)
    left = [p for p in (mt5.positions_get(symbol=sym) or []) if p.magic == MAGIC]
    print(f"open after close: {len(left)}")
    mt5.shutdown()
    return 0 if not left else 1

if __name__ == "__main__":
    sys.exit(main())