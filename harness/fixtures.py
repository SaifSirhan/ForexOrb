"""Pinned copies of the sample the record was measured on.

ARCHITECTURE.md §13 makes the harness prove itself against §3's numbers.
Those numbers were measured over GC=F 1h bars ending 2026-10-08, and the
live archive keeps growing past that date, so "reproduce the record" and
"read the archive" are contradictory instructions. The fix is to freeze the
recorded window: this module reads it out of tests/fixtures/, which
tests/make_fixtures.py writes once from the archive.

Nothing in this module imports the archive or the network.
"""

import gzip
import json
import os

import pandas as pd

FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests", "fixtures",
)
BARS_FILE = os.path.join(FIXTURE_DIR, "gc1h_recorded_window.csv.gz")
PNLS_FILE = os.path.join(FIXTURE_DIR, "ledger_1h_counted_pnls.json")
RECORD_FILE = os.path.join(FIXTURE_DIR, "record.json")

# The window §3 measured, inclusive of both endpoints by calendar date.
RECORDED_WINDOW = ("2024-05-16", "2026-10-08")
SYMBOL = "GC=F"
TF = "1h"

_BUILD_HINT = "run: python tests/make_fixtures.py"


def _load_window(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing fixture {os.path.basename(path)} - {_BUILD_HINT}")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        frame = pd.read_csv(fh)
    frame.index = pd.to_datetime(frame["time"], utc=True)
    frame.index.name = "time"
    return frame[["Open", "High", "Low", "Close"]].sort_index()


def recorded_window():
    """The frozen GC=F 1h bars of §3, as a contract-compliant frame."""
    return _load_window(BARS_FILE)


def recorded_pnls():
    """The 602 counted 1h trade P&Ls, ordered by exit time then id."""
    if not os.path.exists(PNLS_FILE):
        raise FileNotFoundError(
            f"missing fixture {os.path.basename(PNLS_FILE)} - {_BUILD_HINT}")
    with open(PNLS_FILE, encoding="utf-8") as fh:
        return json.load(fh)["pnls"]


def record():
    """The §2/§3 anchor values, transcribed from ARCHITECTURE.md by hand."""
    with open(RECORD_FILE, encoding="utf-8") as fh:
        return json.load(fh)
