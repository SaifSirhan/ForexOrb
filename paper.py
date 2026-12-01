"""Forward paper-trade log (ARCHITECTURE.md §10 data collection).

Stage 6's verdict is `noise`, and history cannot settle it: every rule the grid
tested was chosen on the same bars it was then scored on. The one sample that
cannot be re-litigated is a bar that had not printed when the rule was picked.
This module books exactly those bars — the fills the §9 ladder would have made,
resolved with §8's cost-in-label arithmetic — so a re-judgement months from now
reads a forward sample instead of running the same backtest again.

Alert-only by construction: it writes rows to `paper_fills` and never imports
`autotrade` or `broker`. rung 0 ("do nothing") gets no row — an unopened trade
is the baseline every other rung is measured against, not an outcome.

Three rungs are booked per side:

  base_rate  §9 rung 1 — trade every closed bar in the side's direction
  timing     §9 rung 2 — trade only the bars inside the population that the
             *prefix* picked, before any of these bars existed
  alert      the ORB breaks the desk actually sends (logs/alerts.csv)

Every number a decision depends on is frozen at refit time into
`logs/paper_state.json`: the picked rule, its membership test, the horizon,
`k`, and the cost-model hash. Forward bars are then scored against that frozen
rule, never re-picked, which is the whole point.

The same boundary applies to all three rungs: nothing printed before the refit
is booked, including the ORB breaks already sitting in `logs/alerts.csv`. That
CSV is a year old, and backfilling it would put a backtest row in a forward
table under a newer timestamp.

    python paper.py --tick              # refit if stale, open, resolve
    python paper.py --refit             # force a new frozen pick
    python paper.py --status            # forward sample vs the MIN_TRADES gate
"""

import argparse
import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config
import ledger
import patterns
import store
from features import base as fbase
from harness import candidates as cand
from harness import economics as econ
from labels import triple_barrier as tb

# The report's primary frame: the grid that produced the Stage 6 verdict is
# scored on 1h bars at horizons (12, 24) with k=1.0, so the forward sample is
# only comparable to it if it books the same question.
DEFAULT_TF = "1h"
HORIZON = cand.PRIMARY_HORIZONS[0]
K = cand.K_DEFAULT

RUNG_BASE = "base_rate"
RUNG_TIMING = "timing"
RUNG_ALERT = "alert"
RUNGS = (RUNG_BASE, RUNG_TIMING, RUNG_ALERT)

RULE_EVERY_BAR = "every bar"
RULE_ORB = "orb"

STATE_FILE = os.path.join(config.LOG_DIR, "paper_state.json")

# A pick made on a thin prefix is a coin toss with extra steps; the harness
# already refuses to train on less than this (harness.report.ladder).
MIN_FIT_BARS = 2000
# Re-pick daily rather than per bar: the rule must be fixed *before* the bars
# it is scored on print, and a per-bar refit would let the pick chase the very
# sample it is supposed to be tested against.
REFIT_MAX_AGE_H = 24.0

PENDING = "pending"

_INSERT = (
    "INSERT OR IGNORE INTO paper_fills (symbol, tf, side, rung, rule, bar_ts, "
    "entry_ts, entry_px, reason, horizon, k, cost_version, refit_ts) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_RESOLVE = (
    "UPDATE paper_fills SET exit_ts = ?, exit_px = ?, net_usd = ?, "
    "ambiguous = ?, reason = ?, cost_version = ? WHERE id = ?"
)


def _ts(when=None):
    """Caller's clock as epoch seconds; `None` means wall-clock now.

    A replayed or backdated tick must age the state against its own clock, not
    against today's: otherwise `tick(now=<historic>)` refits on every pass and
    the freshness rule cannot be tested without waiting 24 hours.
    """
    if when is None:
        return int(datetime.now(timezone.utc).timestamp())
    return int(when.timestamp() if isinstance(when, datetime) else when)


# -- archive ----------------------------------------------------------------

def frame(symbol=None, tf=None, conn=None):
    """Bar frame from the archive only. Never a network call.

    A fill booked on a bar the archive did not have at the time is a leak with
    a timestamp on it, so this reads SQLite and nothing else. Empty frame when
    the archive has not been seeded; callers report that rather than fetch.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or DEFAULT_TF
    own = conn is None
    if own:
        conn = store.connect()
    try:
        rows = conn.execute(
            "SELECT ts, o, h, l, c FROM bars WHERE symbol = ? AND tf = ? "
            "ORDER BY ts ASC", (symbol, tf)).fetchall()
    finally:
        if own:
            conn.close()

    index = pd.to_datetime([r["ts"] for r in rows], unit="s", utc=True)
    return pd.DataFrame(
        {"Open": [r["o"] for r in rows], "High": [r["h"] for r in rows],
         "Low": [r["l"] for r in rows], "Close": [r["c"] for r in rows]},
        index=index)


def own_feature_names():
    """Registered features that need no peer print.

    The peer columns are the only ones whose value depends on a second feed,
    and a forward log runs for months unattended: a DXY archive gap must not
    silently change which rule is being tested mid-sample. Dropping the whole
    cross-asset family (its `*_ret1` and `*_age_min` columns, not just the six
    `candidates.peer_features()` names) keeps the population set fixed for the
    length of the sample; every other ladder-eligible rule survives the cut.
    """
    peers = set(fbase.names("cross_asset"))
    return [name for name in fbase.names() if name not in peers]


def build_features(frame):
    return fbase.build(frame, only=own_feature_names())


# -- the frozen pick --------------------------------------------------------

def describe_rule(key):
    """Turn a candidate key into a test that reads one bar and nothing else.

    `candidates.ladder_eligible` only ever returns hour/weekday buckets,
    session windows and sign splits, and each of those decides membership from
    the bar itself. Terciles are deliberately excluded from that set (§9: a
    tier cut uses the whole sample), so a tercile key here is a bug, not a
    rule to support — it raises instead of quietly leaking quantiles forward.
    """
    if key.startswith("hour "):
        return {"kind": "hour", "hour": int(key.split()[1])}
    if key.startswith("weekday "):
        return {"kind": "weekday", "weekday": int(key.split()[1])}
    if ":" in key:
        feature, level = key.split(":", 1)
        if level not in ("pos", "neg"):
            raise ValueError(
                f"rule {key!r} is not ladder-eligible (level {level!r}); "
                "rung 2 must not pick it")
        return {"kind": "sign", "feature": feature, "sign": level}
    return {"kind": "flag", "feature": key}


def in_rule(desc, ts, feat_row):
    """Did this bar belong to the picked population? Uses the bar's own row."""
    kind = desc["kind"]
    if kind == "hour":
        return ts.hour == desc["hour"]
    if kind == "weekday":
        return ts.weekday() == desc["weekday"]
    value = feat_row.get(desc["feature"]) if feat_row is not None else None
    if value is None:
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    if np.isnan(num):
        return False
    if kind == "sign":
        return num > 0 if desc["sign"] == "pos" else num < 0
    return bool(num)


def _mean_net(lab, mask):
    sel = np.asarray(mask, dtype=bool) & lab["ok"] & ~lab["ambiguous"]
    vals = lab["net"][sel]
    if vals.size == 0:
        return float("nan"), 0
    return float(vals.mean()), int(vals.size)


def pick(conn, symbol=None, tf=None, *, horizon=HORIZON, k=K, now=None):
    """The §9 rung-1 and rung-2 answers, fitted on the archive as it stands.

    Returns the state dict `open_fills` freezes its decisions to. Ambiguous
    bars are excluded from the means exactly as `harness.economics` excludes
    them from the grid, so a pick and a report row are the same statistic.
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or DEFAULT_TF
    frame_ = frame(symbol, tf, conn)
    n = len(frame_)
    if n < MIN_FIT_BARS:
        raise ValueError(
            f"archive has {n} {tf} bars for {symbol}, need {MIN_FIT_BARS} to "
            "pick a rule. Run the collector first (python -m marketdata.archive).")

    feat = build_features(frame_)
    pops = cand.populations(feat)
    bank = econ.label_bank(frame_, horizons=(horizon,), k=k)
    lab = bank[(tb.SIDE_LONG, int(horizon))]
    eligible = cand.ladder_eligible(pops)

    picks = {}
    for side in tb.SIDES:
        lab = bank[(side, int(horizon))]
        base_mean, base_n = _mean_net(lab, lab["ok"])
        best_key, best_mean, best_n = None, float("nan"), 0
        for key, mask, meta in eligible:
            if meta.get("alias_of"):
                continue
            mean, count = _mean_net(lab, mask)
            if count < cand.MIN_N or np.isnan(mean):
                continue
            if best_key is None or mean > best_mean or (
                    mean == best_mean and key < best_key):
                best_key, best_mean, best_n = key, mean, count
        picks[side] = {
            "rule": best_key,
            "descriptor": describe_rule(best_key) if best_key else None,
            "mean_net_usd": best_mean,
            "n": best_n,
            "base_rate_mean_net_usd": base_mean,
            "base_rate_n": base_n,
        }

    return {
        "symbol": symbol,
        "tf": tf,
        "horizon": int(horizon),
        "k": float(k),
        "refit_ts": _ts(now),
        "as_of_bar_ts": int(frame_.index[-1].timestamp()),
        "n_bars": int(n),
        "cost_version": ledger.cost_model_version(),
        "picks": picks,
        # Bars already printed cannot be forward evidence: the rule was chosen
        # with them in the training prefix, so booking them would rebuild the
        # in-sample table under a new name. The log starts at the newest bar
        # the pick could see, and only bars printed after it get filled.
        "last_booked_ts": int(frame_.index[-1].timestamp()),
    }


def needs_refit(state, now_ts=None, max_age_h=REFIT_MAX_AGE_H,
                cost_version=None):
    """Is the frozen pick still the right rule to be testing?

    A cost-model change invalidates every net figure the state was compared
    against, so a new version forces a refit rather than a silent mismatch.
    """
    if not state:
        return True
    if state.get("cost_version") != (cost_version or
                                     ledger.cost_model_version()):
        return True
    now_ts = int(now_ts if now_ts is not None else
                datetime.now(timezone.utc).timestamp())
    return (now_ts - int(state.get("refit_ts", 0))) > max_age_h * 3600


def load_state(path=STATE_FILE):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_state(state, path=STATE_FILE):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)


# -- booking ----------------------------------------------------------------

def _n_fills(conn, symbol, tf):
    """Rows currently booked, so `opened` can report inserts not attempts.

    The alert rung re-reads the whole CSV on every pass, so a count of the rows
    handed to `INSERT OR IGNORE` would reprint the same alerts forever.
    """
    return int(conn.execute(
        "SELECT COUNT(*) AS n FROM paper_fills WHERE symbol = ? AND tf = ?",
        (symbol, tf)).fetchone()["n"])


def open_fills(state, conn, *, frame_=None, feat=None):
    """Book a pending fill for every decision bar newer than the last one.

    A decision at bar i fills at bar i+1's open, so the newest bar is never
    booked: its fill has not printed yet. `last_booked_ts` advances to the
    newest decision bar actually processed, so a re-run adds nothing.
    """
    symbol, tf = state["symbol"], state["tf"]
    horizon, k = int(state["horizon"]), float(state["k"])
    frame_ = frame(symbol, tf, conn) if frame_ is None else frame_
    if feat is None:
        feat = build_features(frame_)
    feat = feat.reindex(frame_.index)
    o, _h, _l, _c = patterns.as_arrays(frame_)
    stamps = [int(t.timestamp()) for t in frame_.index]
    last = int(state.get("last_booked_ts", 0))
    before = _n_fills(conn, symbol, tf)

    rows = []
    for i in range(len(frame_) - 1):
        ts = stamps[i]
        if ts <= last:
            continue
        row_feat = feat.iloc[i].to_dict()
        for side in tb.SIDES:
            entry_ts = stamps[i + 1]
            entry_px = float(ledger.entry_price(float(o[i + 1]), side))
            rows.append((symbol, tf, side, RUNG_BASE, RULE_EVERY_BAR, ts,
                         entry_ts, entry_px, PENDING, horizon, k,
                         state["cost_version"], state["refit_ts"]))
            info = state["picks"].get(side) or {}
            desc = info.get("descriptor")
            rule = info.get("rule")
            if desc and rule and in_rule(desc, frame_.index[i], row_feat):
                rows.append((symbol, tf, side, RUNG_TIMING, rule, ts,
                             entry_ts, entry_px, PENDING, horizon, k,
                             state["cost_version"], state["refit_ts"]))

    if rows:
        conn.executemany(_INSERT, rows)
        conn.commit()
        state["last_booked_ts"] = max(r[5] for r in rows)
    return _n_fills(conn, symbol, tf) - before


def alert_rows(path=None):
    """(bar_ts, side) for every ORB break the desk sent, read-only.

    The CSV is the alert record of truth: `alerts` table has 0 rows because
    `forex_alert.append_csv` never writes one, and the CSV already carries the
    candle's open stamp, so no alert path has to change to feed the log.
    """
    path = path or config.ALERT_CSV
    out = []
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh):
                stamp = (rec.get("timestamp_utc") or "").strip()
                direction = (rec.get("direction") or "").strip().upper()
                side = {"BREAK_UP": tb.SIDE_LONG,
                        "BREAK_DOWN": tb.SIDE_SHORT}.get(direction)
                if not stamp or side is None:
                    continue
                try:
                    when = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    continue
                out.append((int(when.replace(tzinfo=timezone.utc)
                               .timestamp()), side))
    except OSError:
        return []
    return out


def open_alert_fills(state, conn, *, frame_=None, csv_path=None):
    """Book the ORB breaks as paper fills under their own rung."""
    symbol, tf = state["symbol"], state["tf"]
    horizon, k = int(state["horizon"]), float(state["k"])
    frame_ = frame(symbol, tf, conn) if frame_ is None else frame_
    if frame_.empty:
        return 0
    before = _n_fills(conn, symbol, tf)
    o, _h, _l, _c = patterns.as_arrays(frame_)
    stamps = [int(t.timestamp()) for t in frame_.index]
    pos = {ts: i for i, ts in enumerate(stamps)}

    rows = []
    as_of = int(state.get("as_of_bar_ts", 0))
    for bar_ts, side in alert_rows(csv_path):
        if bar_ts <= as_of:
            # The CSV is the whole alert history. A break that printed before
            # this state existed is a backtest row, not a forward one, and the
            # backtest already answered it (§9). Only new breaks count.
            continue
        i = pos.get(bar_ts)
        if i is None or i + 1 >= len(stamps):
            # A break printed on a bar the archive is missing, or on the
            # newest bar whose fill has not printed: nothing to book.
            continue
        rows.append((symbol, tf, side, RUNG_ALERT, RULE_ORB, bar_ts,
                     stamps[i + 1],
                     float(ledger.entry_price(float(o[i + 1]), side)),
                     PENDING, horizon, k, state["cost_version"],
                     state["refit_ts"]))
    if rows:
        conn.executemany(_INSERT, rows)
        conn.commit()
    return _n_fills(conn, symbol, tf) - before


def resolve_fills(state, conn, *, frame_=None):
    """Label every pending fill against the archive; leave the rest pending.

    `REASON_SHORT` means the horizon has not finished printing, which is the
    only state a pending row may keep for an unbounded time. A bar inside the
    ATR warmup is recorded as `no_atr` with no net: the label cannot be
    computed, and a row with no net never enters a mean.
    """
    symbol, tf = state["symbol"], state["tf"]
    horizon, k = int(state["horizon"]), float(state["k"])
    pending = conn.execute(
        "SELECT id, side, bar_ts FROM paper_fills WHERE symbol = ? AND tf = ? "
        "AND reason = ? ORDER BY bar_ts ASC",
        (symbol, tf, PENDING)).fetchall()
    if not pending:
        return 0

    frame_ = frame(symbol, tf, conn) if frame_ is None else frame_
    o, h, l, c = patterns.as_arrays(frame_)
    stamps = [int(t.timestamp()) for t in frame_.index]
    pos = {ts: i for i, ts in enumerate(stamps)}

    updated = 0
    for row in pending:
        i = pos.get(int(row["bar_ts"]))
        if i is None:
            continue
        res = tb.label_at(o, h, l, c, i, row["side"], k=k, horizon=horizon)
        if res["reason"] == tb.REASON_SHORT:
            continue
        if res["reason"] == tb.REASON_NO_ATR:
            conn.execute(_RESOLVE, (None, None, None, 0, tb.REASON_NO_ATR,
                                    state["cost_version"], row["id"]))
            updated += 1
            continue
        conn.execute(_RESOLVE, (
            stamps[int(res["exit_i"])], float(res["exit_px"]),
            float(res["net"]), int(bool(res["ambiguous"])), res["reason"],
            state["cost_version"], row["id"]))
        updated += 1
    conn.commit()
    return updated


def tick(conn=None, *, symbol=None, tf=None, csv_path=None, now=None,
         path=STATE_FILE, force_refit=False):
    """One collection pass: refit if stale, book, resolve.

    Shared by `python paper.py --tick` and the tray runtime, so the terminal
    and the resident app cannot drift into two different forward samples.
    """
    own = conn is None
    if own:
        conn = store.connect()
    try:
        symbol = symbol or config.DEFAULT_INSTRUMENT
        tf = tf or DEFAULT_TF
        state = load_state(path)
        now_ts = _ts(now)
        refitted = False
        if force_refit or needs_refit(state, now_ts) or not state or \
                state.get("tf") != tf or state.get("symbol") != symbol:
            state = pick(conn, symbol, tf, now=now_ts)
            refitted = True
        frame_ = frame(symbol, tf, conn)
        feat = build_features(frame_) if len(frame_) else None
        booked = open_fills(state, conn, frame_=frame_, feat=feat)
        booked += open_alert_fills(state, conn, frame_=frame_,
                                   csv_path=csv_path)
        resolved = resolve_fills(state, conn, frame_=frame_)
        if refitted or booked:
            save_state(state, path)
        return {
            "refitted": refitted,
            "rule": {side: (state["picks"].get(side) or {}).get("rule")
                     for side in tb.SIDES},
            "opened": booked,
            "resolved": resolved,
            "pending": pending_count(conn, symbol, tf),
            "bars": int(len(frame_)),
            "newest_bar_ts": (int(frame_.index[-1].timestamp())
                              if len(frame_) else None),
            "cost_version": state["cost_version"],
        }
    finally:
        if own:
            conn.close()


# -- reading it back -------------------------------------------------------

def pending_count(conn, symbol=None, tf=None):
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or DEFAULT_TF
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM paper_fills WHERE symbol = ? AND tf = ? "
        "AND reason = ?", (symbol, tf, PENDING)).fetchone()
    return int(row["n"])


def cells(conn, symbol=None, tf=None):
    """Per (side, rung, rule): resolved sample, excluded counts, pending.

    Two exclusions, both inherited from the harness rather than invented here:
    an ambiguous bar did not discriminate between barrier and stop (§8), and a
    row stamped under another cost version is not the same trade (§11's
    cost-version guard on the live ledger).
    """
    symbol = symbol or config.DEFAULT_INSTRUMENT
    tf = tf or DEFAULT_TF
    current = ledger.cost_model_version()
    rows = conn.execute(
        "SELECT side, rung, rule, reason, ambiguous, net_usd, cost_version "
        "FROM paper_fills WHERE symbol = ? AND tf = ? ORDER BY side, rung, "
        "rule, bar_ts ASC", (symbol, tf)).fetchall()

    out = {}
    for row in rows:
        key = (row["side"], row["rung"], row["rule"])
        cell = out.setdefault(key, {"side": row["side"], "rung": row["rung"],
                                    "rule": row["rule"], "n": 0, "hits": 0,
                                    "pnls": [], "pending": 0, "ambiguous": 0,
                                    "stale_cost": 0, "unlabelled": 0})
        if row["reason"] == PENDING:
            cell["pending"] += 1
        elif row["cost_version"] != current:
            cell["stale_cost"] += 1
        elif row["reason"] not in tb.REASONS_RESOLVED:
            cell["unlabelled"] += 1
        elif row["ambiguous"]:
            cell["ambiguous"] += 1
        else:
            cell["n"] += 1
            cell["pnls"].append(float(row["net_usd"]))
            if float(row["net_usd"]) > 0:
                cell["hits"] += 1
    return out


def summarise(conn=None, symbol=None, tf=None):
    """Forward verdict per rung, on the ledger's own gates."""
    own = conn is None
    if own:
        conn = store.connect()
    try:
        summary = []
        for cell in sorted(cells(conn, symbol, tf).values(),
                           key=lambda c: (c["side"], c["rung"], c["rule"])):
            # `expectancy_verdict` splits the sequence positionally by time,
            # so the rows arrive in bar order from the query and stay there.
            pnls = cell["pnls"]
            n = cell["n"]
            lo, hi = ledger.wilson_interval(cell["hits"], n)
            verdict, detail = ledger.expectancy_verdict(pnls)
            summary.append({
                "side": cell["side"], "rung": cell["rung"],
                "rule": cell["rule"], "n": n, "pending": cell["pending"],
                "ambiguous": cell["ambiguous"],
                "stale_cost": cell["stale_cost"],
                "unlabelled": cell["unlabelled"],
                "hit_rate": (cell["hits"] / n) if n else None,
                "hit_ci": (lo, hi),
                "mean_net_usd": (sum(pnls) / n) if n else None,
                "to_min_trades": max(0, ledger.MIN_TRADES - n),
                "verdict": verdict, "verdict_detail": detail,
            })
        return summary
    finally:
        if own:
            conn.close()


def format_status(state, summary):
    lines = []
    if state:
        when = datetime.fromtimestamp(int(state["refit_ts"]),
                                      timezone.utc).strftime("%Y-%m-%d %H:%M")
        lines.append(f"pick    refit {when} UTC on {state['n_bars']} "
                     f"{state['tf']} bars, horizon {state['horizon']}, "
                     f"k {state['k']}, cost {state['cost_version']}")
        for side in tb.SIDES:
            info = state["picks"].get(side) or {}
            lines.append(f"  {side:<5} rung1 base rate "
                         f"{info.get('base_rate_mean_net_usd', float('nan')):+.3f} "
                         f"USD/trade (n={info.get('base_rate_n')}) | rung2 "
                         f"{info.get('rule') or 'none'} "
                         f"{info.get('mean_net_usd', float('nan')):+.3f} "
                         f"(n={info.get('n')})")
    else:
        lines.append("pick    no refit recorded - run: python paper.py --refit")
    lines.append("")
    lines.append(f"{'side':<6}{'rung':<10}{'rule':<22}{'n':>6}{'pend':>6}"
                 f"{'hit':>7}{'net t/trade':>13}  verdict")
    for row in summary:
        hit = "n/a" if row["hit_rate"] is None else f"{row['hit_rate']:.3f}"
        mean = "n/a" if row["mean_net_usd"] is None else \
            f"{row['mean_net_usd']:+.3f}"
        lines.append(f"{row['side']:<6}{row['rung']:<10}{row['rule']:<22}"
                     f"{row['n']:>6}{row['pending']:>6}{hit:>7}{mean:>13}"
                     f"  {row['verdict']} ({row['verdict_detail']})")
        flags = [f"{row['ambiguous']} ambiguous", f"{row['stale_cost']} stale cost",
                 f"{row['unlabelled']} unlabelled",
                 f"{row['to_min_trades']} short of the n>={ledger.MIN_TRADES} gate"]
        lines.append(f"      excluded/not counted: {', '.join(flags)}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Forward paper-trade log (ARCHITECTURE.md §10). Books the "
                    "fills the §9 ladder would have made on bars printed after "
                    "the rule was picked. Paper only: no order is placed.")
    ap.add_argument("--symbol", default=config.DEFAULT_INSTRUMENT)
    ap.add_argument("--tf", default=DEFAULT_TF)
    ap.add_argument("--refit", action="store_true",
                    help="freeze a new pick now")
    ap.add_argument("--tick", action="store_true",
                    help="refit if stale, book new bars, resolve pending")
    ap.add_argument("--status", action="store_true",
                    help="print the forward sample (default with no flag)")
    ap.add_argument("--json", metavar="PATH",
                    help="also write the forward sample as JSON")
    args = ap.parse_args(argv)

    conn = store.connect()
    try:
        if args.refit:
            state = pick(conn, args.symbol, args.tf)
            save_state(state)
            print(f"refit frozen: {state['picks']['LONG']['rule']} / "
                  f"{state['picks']['SHORT']['rule']} on {state['n_bars']} bars")
        if args.tick:
            out = tick(conn, symbol=args.symbol, tf=args.tf)
            print(f"tick: refitted={out['refitted']} opened={out['opened']} "
                  f"resolved={out['resolved']} pending={out['pending']} "
                  f"bars={out['bars']}")
        summary = summarise(conn, args.symbol, args.tf)
        print(format_status(load_state(), summary))
        if args.json:
            os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, default=str)
            print(f"wrote {args.json}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
