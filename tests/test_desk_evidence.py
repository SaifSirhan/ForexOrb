"""Standalone regression suite for the GUI evidence panel content.

    python tests/test_desk_evidence.py

Covers the pure layer of the evidence panel only (desk_evidence.py): the
report pointer when no report exists, the grid/placebo/decision lines when
one does, the cost line, and the staleness lines. The Qt wiring in gui.py
is exercised by hand — this file never builds a QApplication.
"""

import json
import os
import re
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import desk_evidence  # noqa: E402


def _fake_report():
    """JSON-shaped minimal report: the values a report.json actually holds
    after serialisation (NaN -> null, tuples -> lists)."""
    return {
        "provenance": {"n_tests": 192},
        "ranked_rows": [
            {"key": "atr14:t3", "side": "LONG", "horizon": 12,
             "primary": True, "clears_bh": False, "clears_floor": False,
             "n": 100, "mean_net_ticks": 1.5, "hit_rate": 0.52,
             "ci_block": [-0.1, 0.2], "qvalue": 0.4},
            {"key": "atr14:t3", "side": "SHORT", "horizon": 12,
             "primary": True, "clears_bh": False, "clears_floor": False,
             "n": 100, "mean_net_ticks": -1.0, "hit_rate": 0.48,
             "ci_block": [-0.3, 0.1], "qvalue": 0.6},
        ],
        "judgement": {
            "naive_clear": 70, "bh_clear": 49, "floor_clear": 16,
            "expected_false_positives": 9.6,
            "placebo": {"verdict": "noise",
                        "why": "spun grids reproduce the survivor count"},
        },
        "ladders": {},
    }


def test_no_report_points_at_the_builder():
    lines = desk_evidence.verdict_lines(None)
    assert len(lines) == 1
    assert "not built" in lines[0]
    assert "python -m harness.report" in lines[0]
    print("[PASS] verdict_lines(None) points at the builder")


def test_verdict_lines_carry_grid_placebo_and_per_side_calls():
    lines = desk_evidence.verdict_lines(_fake_report())
    grid = next(l for l in lines if l.startswith("grid:"))
    assert "m=192" in grid and "naive 70" in grid and "BH 49" in grid
    assert "floor 16" in grid and "9.6 expected" in grid
    plac = next(l for l in lines if l.startswith("placebo:"))
    assert "noise" in plac and "spun grids reproduce" in plac
    sides = [l for l in lines if l.startswith(("LONG:", "SHORT:"))]
    assert len(sides) == 2
    for line in sides:
        assert "do nothing" in line
    print("[PASS] verdict lines name grid, placebo, and both sides")


def test_verdict_lines_survive_a_json_round_trip():
    rep = json.loads(json.dumps(_fake_report()))
    lines = desk_evidence.verdict_lines(rep)
    assert sum(1 for l in lines if l.startswith(("LONG:", "SHORT:"))) == 2
    print("[PASS] verdict lines survive the JSON round trip")


def test_load_report_missing_or_broken_returns_none():
    assert desk_evidence.load_report(
        os.path.join(tempfile.gettempdir(), "no-such-report.json")) is None
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write("{not json")
        path = fh.name
    try:
        assert desk_evidence.load_report(path) is None
    finally:
        os.unlink(path)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(_fake_report(), fh)
        path = fh.name
    try:
        rep = desk_evidence.load_report(path)
        assert rep["judgement"]["bh_clear"] == 49
    finally:
        os.unlink(path)
    print("[PASS] load_report tolerates missing, broken, and good files")


def test_cost_line_names_the_round_trip_and_version():
    line = desk_evidence.cost_line()
    assert "0.71 USD" in line
    assert re.search(r"\b[0-9a-f]{12}\b", line)
    print("[PASS] cost line carries ROUND_TRIP_USD and cost_version")


def test_staleness_lines_cover_unknown_empty_and_fresh():
    assert desk_evidence.staleness_line(None) == "archive: unknown"
    empty = desk_evidence.staleness_line({"state": "EMPTY"})
    assert "EMPTY" in empty and "no bars" in empty
    fresh = desk_evidence.staleness_line({"state": "FRESH",
                                          "age_seconds": 3600})
    assert "FRESH" in fresh and "1.0 h" in fresh
    stale = desk_evidence.staleness_line({"state": "DEGRADED",
                                          "age_seconds": 72 * 3600})
    assert "DEGRADED" in stale and "72.0 h" in stale
    print("[PASS] staleness lines cover unknown, EMPTY, FRESH, DEGRADED")


def test_mode_line_states_alert_only():
    assert "alert-only" in desk_evidence.MODE_LINE
    assert "no execution" in desk_evidence.MODE_LINE
    print("[PASS] mode line states alert-only, no execution")


def main():
    checks = [v for k, v in sorted(globals().items())
              if k.startswith("test_") and callable(v)]
    passed = 0
    for check in checks:
        check()
        passed += 1
    print(f"test_desk_evidence: {passed}/{len(checks)} passed")
    sys.stdout.flush()
    os._exit(1 if passed != len(checks) else 0)


if __name__ == "__main__":
    main()
