"""Forward paper-trade log (ARCHITECTURE.md §10 data collection).

No network and no shared database: every entry point takes a connection built
by the test, a state path in a temp dir, and an alert CSV path, so the forward
bookkeeping is exercised the same way on a seeded machine and in CI. The
fixture series are synthetic on purpose — a rule booked on real gold bars is
evidence, and evidence belongs in the live table, not in a test.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
import ledger  # noqa: E402
import paper  # noqa: E402
import store  # noqa: E402

SYMBOL = "GC=F"
TF = "1h"
START = datetime(2026, 1, 5, 0, tzinfo=timezone.utc)


def _db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return store.connect(path), path


def _state_path():
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    return path


def _seed(conn, n, *, start=START, drift=1.0, symbol=SYMBOL, tf=TF):
    """`n` hourly bars, close stepping by `drift`, high/low +/- 0.5."""
    rows = []
    for i in range(n):
        ts = int((start + timedelta(hours=i)).timestamp())
        close = 4000.0 + drift * i
        rows.append((ts, close - drift, close + 0.5, close - 0.5, close, 10))
    return store.upsert_bars(conn, symbol, tf, rows)


def _state(**over):
    """A frozen pick shaped like paper.pick()'s output, no fitting needed."""
    state = {
        "symbol": SYMBOL, "tf": TF, "horizon": 12, "k": 1.0,
        "refit_ts": int(START.timestamp()), "as_of_bar_ts": 0, "n_bars": 0,
        "cost_version": ledger.cost_model_version(), "last_booked_ts": 0,
        "picks": {"LONG": {"rule": None, "descriptor": None,
                           "mean_net_usd": float("nan"), "n": 0,
                           "base_rate_mean_net_usd": float("nan"),
                           "base_rate_n": 0},
                  "SHORT": {"rule": None, "descriptor": None,
                            "mean_net_usd": float("nan"), "n": 0,
                            "base_rate_mean_net_usd": float("nan"),
                            "base_rate_n": 0}},
    }
    state.update(over)
    return state


def _hour_desc(hour):
    return {"rule": f"hour {hour}", "descriptor": {"kind": "hour",
                                                   "hour": hour},
            "mean_net_usd": 0.5, "n": 300,
            "base_rate_mean_net_usd": -0.2, "base_rate_n": 900}


def _count(conn, rung=None, reason=None):
    q = "SELECT COUNT(*) AS n FROM paper_fills WHERE 1=1"
    args = []
    if rung:
        q += " AND rung = ?"
        args.append(rung)
    if reason:
        q += " AND reason = ?"
        args.append(reason)
    return conn.execute(q, args).fetchone()["n"]


# -- rule descriptors ------------------------------------------------------

def test_describe_rule_covers_the_ladder_eligible_kinds():
    assert paper.describe_rule("hour 19") == {"kind": "hour", "hour": 19}
    assert paper.describe_rule("weekday 3") == {"kind": "weekday",
                                                "weekday": 3}
    assert paper.describe_rule("is_rollover") == {"kind": "flag",
                                                 "feature": "is_rollover"}
    assert paper.describe_rule("ret12:neg") == {"kind": "sign",
                                                "feature": "ret12",
                                                "sign": "neg"}


def test_describe_rule_refuses_a_tercile_instead_of_leaking_quartiles():
    # A tercile cut is computed from the whole sample, so `candidates` keeps it
    # out of the ladder. If one ever reaches here, booking it forward would
    # score a rule whose membership was chosen with the test bars in it.
    try:
        paper.describe_rule("realised_vol12:t1")
    except ValueError as exc:
        assert "not ladder-eligible" in str(exc), str(exc)
    else:
        raise AssertionError("a tercile rule must not be bookable")


def test_in_rule_uses_only_the_bar_it_is_asked_about():
    from features import base as fbase
    ts = START + timedelta(hours=14)
    assert paper.in_rule({"kind": "hour", "hour": 14}, ts, {}) is True
    assert paper.in_rule({"kind": "hour", "hour": 15}, ts, {}) is False
    assert paper.in_rule({"kind": "weekday", "weekday": 0}, ts, {}) is True
    assert paper.in_rule({"kind": "flag", "feature": "is_rollover"}, ts,
                         {"is_rollover": 1}) is True
    assert paper.in_rule({"kind": "flag", "feature": "is_rollover"}, ts,
                         {"is_rollover": None}) is False
    assert paper.in_rule({"kind": "sign", "feature": "ret12", "sign": "pos"},
                         ts, {"ret12": 0.3}) is True
    assert paper.in_rule({"kind": "sign", "feature": "ret12", "sign": "pos"},
                         ts, {"ret12": -0.3}) is False
    assert paper.in_rule({"kind": "sign", "feature": "ret12", "sign": "neg"},
                         ts, {"ret12": float("nan")}) is False
    assert paper.in_rule({"kind": "sign", "feature": "ret12", "sign": "neg"},
                         ts, {}) is False
    del fbase


# -- fitting ---------------------------------------------------------------

def test_pick_refuses_a_thin_archive():
    conn, path = _db()
    try:
        _seed(conn, 400)
        try:
            paper.pick(conn, SYMBOL, TF)
        except ValueError as exc:
            assert "need 2000" in str(exc), str(exc)
        else:
            raise AssertionError("a 400-bar archive must not pick a rule")
    finally:
        conn.close()
        os.remove(path)


def test_pick_freezes_the_cost_version_and_the_picks():
    conn, path = _db()
    try:
        # 2400 hourly bars, rising then falling, so both sides have a pick.
        rows = []
        for i in range(2400):
            ts = int((START + timedelta(hours=i)).timestamp())
            close = 4000.0 + (60.0 if i % 48 < 24 else -60.0) + 0.1 * i
            rows.append((ts, close, close + 1.0, close - 1.0, close, 10))
        store.upsert_bars(conn, SYMBOL, TF, rows)
        state = paper.pick(conn, SYMBOL, TF,
                           now=int(START.timestamp()) + 3600)
        assert state["cost_version"] == ledger.cost_model_version()
        assert state["horizon"] == paper.HORIZON
        assert state["n_bars"] == 2400
        # The pick sees the whole archive, so every bar in it is in-sample.
        # Booking starts after the newest bar it could see.
        assert state["last_booked_ts"] == int(
            (START + timedelta(hours=2399)).timestamp())
        for side in ("LONG", "SHORT"):
            info = state["picks"][side]
            assert info["base_rate_n"] > 0
            if info["rule"]:
                # Whatever it picked must be reproducible from the bar itself.
                desc = info["descriptor"]
                assert desc["kind"] in ("hour", "weekday", "flag", "sign")
    finally:
        conn.close()
        os.remove(path)


def test_needs_refit_on_missing_stale_or_recosted_state():
    now = int(START.timestamp())
    assert paper.needs_refit(None, now) is True
    fresh = _state(refit_ts=now, cost_version=ledger.cost_model_version())
    assert paper.needs_refit(fresh, now) is False
    assert paper.needs_refit(fresh, now + 25 * 3600) is True
    recosted = _state(refit_ts=now, cost_version="deadbeefdead")
    assert paper.needs_refit(recosted, now) is True


# -- booking ---------------------------------------------------------------

def test_open_fills_books_both_sides_and_is_idempotent():
    conn, path = _db()
    try:
        _seed(conn, 60)
        state = _state()
        opened = paper.open_fills(state, conn)
        # 59 decision bars (the newest bar's fill has not printed) x 2 sides.
        assert opened == 118, opened
        assert _count(conn, paper.RUNG_BASE) == 118
        assert _count(conn, paper.RUNG_TIMING) == 0
        again = paper.open_fills(state, conn)
        assert again == 0, again
        assert state["last_booked_ts"] == int(
            (START + timedelta(hours=58)).timestamp())
    finally:
        conn.close()
        os.remove(path)


def test_open_fills_skips_the_newest_bar_and_then_extends():
    conn, path = _db()
    try:
        _seed(conn, 40)
        state = _state()
        paper.open_fills(state, conn)
        newest = int((START + timedelta(hours=39)).timestamp())
        assert state["last_booked_ts"] == newest - 3600
        rows = conn.execute(
            "SELECT MAX(bar_ts) AS m FROM paper_fills").fetchone()
        assert rows["m"] == newest - 3600
        _seed(conn, 46, start=START)   # same 40 bars, plus six more
        opened = paper.open_fills(state, conn)
        assert opened == 12, opened    # bars 40..44 x two sides
        assert state["last_booked_ts"] == int(
            (START + timedelta(hours=44)).timestamp())
    finally:
        conn.close()
        os.remove(path)


def test_timing_rung_only_books_bars_inside_the_picked_population():
    conn, path = _db()
    try:
        _seed(conn, 48)
        picks = _state()["picks"]
        picks["LONG"] = _hour_desc(3)
        state = _state(picks=picks)
        paper.open_fills(state, conn)
        rows = conn.execute(
            "SELECT bar_ts FROM paper_fills WHERE rung = ?",
            (paper.RUNG_TIMING,)).fetchall()
        assert len(rows) == 2, [r["bar_ts"] for r in rows]   # 03:00 on 2 days
        for row in rows:
            hour = datetime.fromtimestamp(row["bar_ts"],
                                          timezone.utc).hour
            assert hour == 3
        # SHORT has no descriptor, so only its base_rate rows exist.
        assert _count(conn, paper.RUNG_BASE) == 94
    finally:
        conn.close()
        os.remove(path)


def test_resolve_fills_prices_the_round_trip_inside_the_net():
    conn, path = _db()
    try:
        # Rising 1 USD/bar: the barriers are ATR-scaled, so the exit is a
        # touch or the time barrier, but either way the arithmetic below has
        # to hold exactly.
        _seed(conn, 40, drift=1.0)
        state = _state()
        paper.open_fills(state, conn)
        resolved = paper.resolve_fills(state, conn)
        assert resolved > 0, resolved
        for side, sign in (("LONG", 1.0), ("SHORT", -1.0)):
            row = conn.execute(
                "SELECT * FROM paper_fills WHERE side = ? AND reason IN "
                "('tp','sl','time') ORDER BY bar_ts ASC LIMIT 1",
                (side,)).fetchone()
            assert row is not None, side
            # The stored net is the stored fill pair, to the cent: entry and
            # exit are both quoted through the spread, so the costs are inside
            # the label rather than subtracted later (§8).
            assert abs(row["net_usd"] -
                       sign * (row["exit_px"] - row["entry_px"])) < 1e-9, \
                (side, row["net_usd"])
            assert row["cost_version"] == ledger.cost_model_version()
        pending = _count(conn, reason=paper.PENDING)
        assert pending > 0, "a horizon still printing must stay pending"
    finally:
        conn.close()
        os.remove(path)


def test_resolve_waits_for_the_horizon_then_labels():
    conn, path = _db()
    try:
        _seed(conn, 20)
        state = _state(horizon=2)
        paper.open_fills(state, conn)
        paper.resolve_fills(state, conn)
        assert _count(conn, reason=paper.PENDING) > 0,             "a horizon that has not printed must stay pending"
        _seed(conn, 30)
        assert paper.resolve_fills(state, conn) > 0
        assert _count(conn, reason=paper.PENDING) == 0
    finally:
        conn.close()
        os.remove(path)


def test_alert_rung_reads_the_csv_the_desk_already_writes():
    conn, path = _db()
    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _seed(conn, 40)
        rows = [
            (START + timedelta(hours=5), "GC=F", "BREAK_UP"),
            (START + timedelta(hours=6), "GC=F", "BREAK_DOWN"),
            (START + timedelta(hours=7), "GC=F", "NOPE"),          # unknown
            (START + timedelta(days=3), "GC=F", "BREAK_UP"),       # no bar
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            fh.write(",".join(config.ALERT_HEADER) + "\n")
            for when, pair, direction in rows:
                fh.write(f"{when:%Y-%m-%d %H:%M:%S},{pair},{direction},"
                         "4210.20,4166.40,438.0,4217.90\n")
        booked = paper.open_alert_fills(_state(), conn, csv_path=csv_path)
        assert booked == 2, booked
        sides = {r["side"] for r in conn.execute(
            "SELECT side FROM paper_fills WHERE rung = ?",
            (paper.RUNG_ALERT,))}
        assert sides == {"LONG", "SHORT"}, sides
        paper.open_alert_fills(_state(), conn, csv_path=csv_path)
        assert _count(conn, paper.RUNG_ALERT) == 2, "re-run must not duplicate"
    finally:
        conn.close()
        os.remove(path)
        os.remove(csv_path)


def test_alert_rung_ignores_breaks_that_predate_the_forward_window():
    """The alert CSV is history; a backfill of it is not forward evidence."""
    conn, path = _db()
    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _seed(conn, 40)
        h5 = int((START + timedelta(hours=5)).timestamp())
        h30 = int((START + timedelta(hours=30)).timestamp())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            fh.write(",".join(config.ALERT_HEADER) + "\n")
            for when in (h5, h30):
                stamp = datetime.fromtimestamp(when, timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S")
                fh.write(f"{stamp},GC=F,BREAK_UP,4210.20,4166.40,"
                         "438.0,4217.90\n")
        # A state fitted at bar 25 books only the break that came after it.
        state = _state(as_of_bar_ts=int((START + timedelta(hours=25))
                                        .timestamp()))
        assert paper.open_alert_fills(state, conn, csv_path=csv_path) == 1
        booked = conn.execute(
            "SELECT bar_ts FROM paper_fills WHERE rung = ?",
            (paper.RUNG_ALERT,)).fetchone()
        assert booked["bar_ts"] == h30, booked
    finally:
        conn.close()
        os.remove(path)
        os.remove(csv_path)


# -- reading it back ------------------------------------------------------

def test_cells_counts_exclusions_separately():
    conn, path = _db()
    try:
        current = ledger.cost_model_version()
        base = START.timestamp()
        rows = [
            # side, rung, rule, bar_ts, reason, ambiguous, net, cost_version
            ("LONG", paper.RUNG_BASE, "every bar", 1, "time", 0, 1.0, current),
            ("LONG", paper.RUNG_BASE, "every bar", 2, "tp", 0, -2.0, current),
            ("LONG", paper.RUNG_BASE, "every bar", 3, "sl", 1, -3.0, current),
            ("LONG", paper.RUNG_BASE, "every bar", 4, "pending", 0, None,
             current),
            ("LONG", paper.RUNG_BASE, "every bar", 5, "time", 0, 9.0,
             "000000000000"),
            ("LONG", paper.RUNG_BASE, "every bar", 6, "no_atr", 0, None,
             current),
        ]
        conn.executemany(
            "INSERT INTO paper_fills (symbol, tf, side, rung, rule, bar_ts, "
            "reason, ambiguous, net_usd, cost_version, horizon, k, "
            "refit_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(SYMBOL, TF, r[0], r[1], r[2], int(base + r[3] * 3600), r[4],
              r[5], r[6], r[7], 12, 1.0, int(base)) for r in rows])
        conn.commit()
        cell = next(iter(paper.cells(conn, SYMBOL, TF).values()))
        assert cell["n"] == 2, cell
        assert cell["hits"] == 1, cell
        assert cell["ambiguous"] == 1, cell
        assert cell["stale_cost"] == 1, cell
        assert cell["unlabelled"] == 1, cell
        assert cell["pending"] == 1, cell
    finally:
        conn.close()
        os.remove(path)


def test_cells_keeps_fills_in_bar_order():
    # `expectancy_verdict` splits the sequence positionally into first half /
    # second half by time. Sorting by value would let the biggest winners land
    # in one half and fake the stability check the gate exists to run.
    conn, path = _db()
    try:
        current = ledger.cost_model_version()
        base = START.timestamp()
        nets = [5.0, 4.0, 3.0, 2.0, 1.0]
        conn.executemany(
            "INSERT INTO paper_fills (symbol, tf, side, rung, rule, bar_ts, "
            "reason, ambiguous, net_usd, cost_version, horizon, k, refit_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(SYMBOL, TF, "LONG", paper.RUNG_BASE, "every bar",
              int(base + i * 3600), "time", 0, nets[i], current, 12, 1.0,
              int(base)) for i in range(len(nets))])
        conn.commit()
        cell = next(iter(paper.cells(conn, SYMBOL, TF).values()))
        assert cell["pnls"] == nets, cell["pnls"]
    finally:
        conn.close()
        os.remove(path)


def test_summarise_reports_the_distance_to_the_gate():
    conn, path = _db()
    try:
        current = ledger.cost_model_version()
        base = START.timestamp()
        conn.executemany(
            "INSERT INTO paper_fills (symbol, tf, side, rung, rule, bar_ts, "
            "reason, ambiguous, net_usd, cost_version, horizon, k, refit_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(SYMBOL, TF, "SHORT", paper.RUNG_TIMING, "hour 7",
              int(base + i * 3600), "tp", 0, 1.0, current, 12, 1.0,
              int(base)) for i in range(10)])
        conn.commit()
        rows = paper.summarise(conn, SYMBOL, TF)
        assert len(rows) == 1, rows
        row = rows[0]
        assert row["n"] == 10
        assert row["verdict"] == "INSUFFICIENT SAMPLE", row["verdict"]
        assert row["to_min_trades"] == ledger.MIN_TRADES - 10, row
        assert row["hit_rate"] == 1.0
        lo, hi = row["hit_ci"]
        assert lo > 0.0 and hi > 0.99, (lo, hi)
        text = paper.format_status(None, rows)
        assert "hour 7" in text and "INSUFFICIENT SAMPLE" in text
    finally:
        conn.close()
        os.remove(path)


def test_tick_refits_books_resolves_and_saves_state():
    conn, path = _db()
    state_path = _state_path()
    try:
        # 2100 bars: pick() refuses to freeze a rule on a thinner prefix than
        # the harness trains on, so the end-to-end pass needs a real archive.
        _seed(conn, 2100)
        first = paper.tick(conn, symbol=SYMBOL, tf=TF, csv_path="no/such.csv",
                           path=state_path, now=int(START.timestamp()))
        assert first["refitted"] is True
        # The pick fitted on these 2100 bars, so none of them is forward
        # evidence: the first pass books fills only for bars printed after it.
        assert first["opened"] == 0, first
        assert _count(conn) == 0, first
        assert first["resolved"] == 0, first
        assert first["bars"] == 2100
        assert set(first["rule"]) == {"LONG", "SHORT"}
        saved = json.load(open(state_path, encoding="utf-8"))
        assert saved["last_booked_ts"] == int(
            (START + timedelta(hours=2099)).timestamp())
        assert saved["cost_version"] == ledger.cost_model_version()

        second = paper.tick(conn, symbol=SYMBOL, tf=TF,
                            csv_path="no/such.csv", path=state_path,
                            now=int(START.timestamp()) + 60)
        assert second["refitted"] is False
        assert second["opened"] == 0, second
        assert second["resolved"] == 0, second

        # Ten new bars print. Bars 2100..2108 are decision bars (2109 is the
        # newest, its fill has not printed); with a 12-bar horizon none of
        # them resolves yet.
        _seed(conn, 2110)
        third = paper.tick(conn, symbol=SYMBOL, tf=TF,
                           csv_path="no/such.csv", path=state_path,
                           now=int(START.timestamp()) + 120)
        base = 2 * 9
        assert _count(conn, paper.RUNG_BASE) == base, third
        assert third["opened"] >= base, third
        assert third["resolved"] == 0, third
        assert third["pending"] == _count(conn, reason=paper.PENDING)
        assert third["pending"] > 0, third

        # Twenty more bars finish the horizon, so the pending rows resolve.
        _seed(conn, 2130)
        fourth = paper.tick(conn, symbol=SYMBOL, tf=TF,
                            csv_path="no/such.csv", path=state_path,
                            now=int(START.timestamp()) + 7200)
        assert fourth["refitted"] is False
        assert fourth["resolved"] > 0, fourth
        assert fourth["pending"] == _count(conn, reason=paper.PENDING)
        assert fourth["pending"] > 0, fourth   # newest rows are inside horizon
    finally:
        conn.close()
        os.remove(path)
        os.remove(state_path)


def test_a_stale_state_refits_without_rewrite_forward_history():
    """A daily refit must not turn the training prefix into a forward sample.

    The old rule's rows stay as booked; the new rule's rows start at the newest
    bar. Otherwise a six-month log silently contains the in-sample table the
    placebo test already showed was noise.
    """
    conn, path = _db()
    try:
        _seed(conn, 2100)
        now = int(START.timestamp())
        early = paper.pick(conn, SYMBOL, TF, now=now)
        _seed(conn, 2110)
        before = _count(conn, paper.RUNG_BASE)
        late = paper.pick(conn, SYMBOL, TF, now=now + 25 * 3600)
        assert paper.needs_refit(early, now + 25 * 3600) is True
        assert late["last_booked_ts"] == int(
            (START + timedelta(hours=2109)).timestamp())
        assert paper.open_fills(late, conn) == 0
        assert _count(conn, paper.RUNG_BASE) == before
    finally:
        conn.close()
        os.remove(path)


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
