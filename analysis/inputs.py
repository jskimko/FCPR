"""The analysis' inputs: the measurements (reference/ or out/) and what the earlier steps derived from them."""

import csv
import functools
import glob
import gzip
import json
import os
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = DERIVED = None


def set_folders(data, derived):
    global DATA, DERIVED
    DATA, DERIVED = data, derived
    for reader in (events, summary, constants):
        reader.cache_clear()


class Missing(Exception):
    """An input that is not there; the message is the command that makes it."""


@functools.cache
def events(exp):
    path = f"{DATA}/{exp}/events.json.gz"
    if not os.path.exists(path):
        raise Missing(f"experiment {exp}")
    with gzip.open(path, "rt") as f:
        return json.load(f)


@functools.cache
def summary(exp):
    """{name: (value, lo, hi)}; lo and hi are nan without an interval."""
    path = f"{DERIVED}/summaries/{exp}/summary.csv"
    if not os.path.exists(path):
        raise Missing(f"experiment {exp}")
    with open(path) as f:
        return {
            r["name"]: (float(r["value"]), float(r["lo"] or "nan"), float(r["hi"] or "nan")) for r in csv.DictReader(f)
        }


@functools.cache
def constants():
    return json.loads(Path(f"{DERIVED}/model/constants.json").read_text())


def invalid_reason(run):
    """Why a run is marked INVALID, or None for a valid run."""
    path = Path(run) / "INVALID"
    return path.read_text().strip() if path.exists() else None


def valid_runs(exp):
    return [r for r in sorted(glob.glob(f"{DATA}/{exp}/*/")) if invalid_reason(r) is None]
