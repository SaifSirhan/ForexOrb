"""Evidence panel content: what the measured record currently says.

Pure data, no Qt. The GUI renders the lines this module returns; the
standalone suite tests/test_desk_evidence.py imports it without a
QApplication. The sources are the ones the accepted Stage 6 verdict rests
on: harness.report's ranked grid + placebo judgement (logs/report.json,
built by `python -m harness.report --json logs/report.json`), the archive
staleness check, and the ledger cost the labels already carry.
"""

import json
import os

import ledger
from marketdata import archive

REPORT_JSON = os.path.join("logs", "report.json")
REPORT_CMD = "python -m harness.report --json logs/report.json"

MODE_LINE = ("mode: alert-only — alerts stay the rung 0/1 base-rate "
             "yardstick; no execution wiring is active")


def load_report(path=REPORT_JSON):
    """Parsed report.json, or None when it is missing or unreadable."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def cost_line():
    return (f"cost {ledger.ROUND_TRIP_USD:.2f} USD per round trip "
            f"({ledger.cost_model_version()})")


def staleness_line(stale):
    if stale is None:
        return "archive: unknown"
    state = stale.get("state", "?")
    if state == "EMPTY":
        return "archive: EMPTY — no bars stored"
    age_h = (stale.get("age_seconds") or 0) / 3600.0
    return f"archive: {state} — newest bar {age_h:.1f} h behind anchor"


def verdict_lines(rep):
    if rep is None:
        return [f"report: not built — run {REPORT_CMD} (~1 min)"]
    from harness import report
    prov = rep.get("provenance", {})
    judg = rep.get("judgement", {})
    plac = judg.get("placebo", {})
    out = [f"grid: m={prov.get('n_tests')} primary tests, "
           f"naive {judg.get('naive_clear')}, BH {judg.get('bh_clear')}, "
           f"floor {judg.get('floor_clear')} vs "
           f"{judg.get('expected_false_positives')} expected by chance"]
    out.append(f"placebo: {plac.get('verdict')} — {plac.get('why')}")
    for side, block in report.decision(rep).items():
        out.append(f"{side}: {block['recommendation']} — {block['why']}")
    return out
