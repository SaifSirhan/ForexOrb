"""One headless collection pass (ARCHITECTURE.md §10).

Qt-free deliberately: the tray app, a terminal and a Task Scheduler task must
run the same code, and a defect that only shows up inside a QTimer callback is
still a defect. `tray.py` and `python -m runtime` are both thin shells here.

Per pass, in order:

  archive.sync_all      the long pole — history only grows with wall-clock time
  paper.tick            book and resolve the forward fills on the new bars
  forex_alert.run_check the ORB alerts (Telegram + CSV), skippable
  archive.staleness     how far behind the newest bar is, on the market anchor

Every step is wrapped: this runs unattended for days, and one dead feed must
not stop the archiver that is the reason the process exists. Failures come back
in `errors` instead of raising, because a traceback in a scheduled task is
indistinguishable from no task at all.
"""

import argparse
import json
import time
from datetime import datetime, timezone

import config
import paper
import store
from marketdata import archive


def collect(symbol=None, tf=None, *, now=None, sync=None, alerts=True,
            alert_check=None, state_path=None, conn=None, tfs=None,
            alert_csv=None):
    """Run one pass. Returns a dict; never raises for a feed or DB problem.

    `now` is one clock for the whole pass: the staleness anchor and the age of
    the frozen rule are compared against the same instant, so a replayed pass
    cannot book against today while gating on yesterday's data.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or paper.DEFAULT_TF
    now = now or datetime.now(timezone.utc)
    sync = sync or archive.sync_all
    tfs = list(tfs) if tfs else sorted({config.DEFAULT_TIMEFRAME, tf})

    out = {
        "ts": int(now.timestamp()), "symbol": symbol, "tf": tf, "tfs": tfs,
        "added": 0, "bars": None, "newest_bar_ts": None, "opened": 0,
        "resolved": 0, "pending": None, "refitted": False, "rule": None,
        "cost_version": None, "alerts": "skipped", "staleness": None,
        "errors": [],
    }

    try:
        results = sync(tfs=tfs)
        for res in results or ():
            out["added"] += int(res.get("added") or 0)
            if res.get("error"):
                out["errors"].append(
                    f"sync {res.get('symbol')} {res.get('tf')}: {res['error']}")
    except Exception as exc:  # noqa: BLE001 - unattended: report, keep going
        out["errors"].append(f"sync: {type(exc).__name__}: {exc}")

    own = conn is None
    if own:
        conn = store.connect()
    try:
        try:
            kw = {"symbol": symbol, "tf": tf}
            if state_path:
                kw["path"] = state_path
            if alert_csv:
                # Which alert log is a caller's choice, not a global: a test
                # must not read the operator's real alerts.csv.
                kw["csv_path"] = alert_csv
            res = paper.tick(conn, now=now, **kw)
            out.update({k: res[k] for k in
                        ("bars", "newest_bar_ts", "opened", "resolved",
                         "pending", "refitted", "rule", "cost_version")})
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"paper: {type(exc).__name__}: {exc}")

        if alerts:
            check = alert_check
            if check is None:
                import forex_alert
                check = forex_alert.run_check
            try:
                check()
                out["alerts"] = "ran"
            except Exception as exc:  # noqa: BLE001
                out["alerts"] = "failed"
                out["errors"].append(f"alerts: {type(exc).__name__}: {exc}")

        try:
            out["staleness"] = archive.staleness(symbol, tf, conn=conn,
                                                 now=now)
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"staleness: {type(exc).__name__}: {exc}")
    finally:
        if own:
            conn.close()
    return out


def format_line(report):
    """One line for the tray status row and the console loop."""
    stale = (report.get("staleness") or {}).get("state", "?")
    parts = [
        f"{datetime.fromtimestamp(report['ts'], timezone.utc):%H:%M:%S}",
        f"archive {stale}",
        f"bars {report.get('bars')}",
        f"+{report.get('added')} synced",
        f"{report.get('opened')} booked",
        f"{report.get('resolved')} resolved",
        f"pending {report.get('pending')}",
        f"alerts {report.get('alerts')}",
    ]
    if report.get("errors"):
        parts.append(f"{len(report['errors'])} error(s): "
                     + "; ".join(report["errors"][:2]))
    return " | ".join(p for p in parts if p is not None)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Headless collection pass (ARCHITECTURE.md §10). Archive, "
                    "book the forward paper fills, run the ORB alerts.")
    ap.add_argument("--symbol", default=config.DEFAULT_INSTRUMENT)
    ap.add_argument("--tf", default=paper.DEFAULT_TF)
    ap.add_argument("--no-alerts", action="store_true",
                    help="archive and book only; no Telegram")
    ap.add_argument("--loop", type=int, metavar="MINUTES",
                    help="keep running, one pass every MINUTES")
    ap.add_argument("--json", action="store_true",
                    help="print the pass report as JSON")
    args = ap.parse_args(argv)

    while True:
        report = collect(symbol=args.symbol, tf=args.tf,
                         alerts=not args.no_alerts)
        print(json.dumps(report, indent=2, default=str) if args.json
              else format_line(report), flush=True)
        if not args.loop:
            return 1 if report["errors"] else 0
        time.sleep(args.loop * 60)


if __name__ == "__main__":
    raise SystemExit(main())
