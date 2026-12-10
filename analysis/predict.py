#!/usr/bin/env python3
"""Predict every arm's level, and every difference in contrasts.txt, of the model-test experiments and MatMul. An arm's
level is the median of its predicted dispatches, one per configuration.

  predict.py <data> <derived>   writes <derived>/model/predictions/<group>-<name>.csv
"""

import collections
import csv
import os
import statistics
import sys
from pathlib import Path

import inputs
import model
import summarize

PREDICTED = ("model-test/micro", "model-test/payload", "model-test/ladder", "model-test/llama", "matmul/columns")


def dispatch_rows(build, names):
    """The number of core rows the dispatch's entries reach."""
    return len({r for n in names for r in build["_rows"][n][1]})


def config_numbers(build):
    """The build's configurations (1..NUM), or [None] for a build with one, unnumbered configuration."""
    return sorted({int(n.split("_")[1]) for n in build["_order"] if n.startswith("config_")}) or [None]


def arm_dispatches(doc, label, variant=None):
    """[(timed, [entry events], rows)] of the arm's dispatches over one cycle, of one variant if given. One-time
    dispatches (Llama's overlay install) are left out."""
    arm = doc["arms"][label]
    build = doc["builds"][arm["build"]]
    dispatches = [d for d in arm["dispatch"] if not d.get("once")]
    if variant is None:
        timed_variants = {d.get("variant") for d in dispatches if d["timed"]}
        if len(timed_variants) > 1:
            raise ValueError(f"{label}: name one of its variants {sorted(timed_variants, key=str)}")
    else:
        dispatches = [d for d in dispatches if d.get("variant") == variant]
    out = []
    for i in config_numbers(build):
        for d in dispatches:
            names = [e.replace("<i>", str(i)) for e in d["entries"]]
            entries = [build[n] for n in names]
            if d.get("events") == "first":  # a composed entry that runs only its first event
                entries = [entries[0][:1]]
            out.append((d["timed"], entries, dispatch_rows(build, names)))
    return out


def level(doc, label, k, w, variant=None):
    return statistics.median(
        model.dispatch_time(entries, k, w, rows)
        for timed, entries, rows in arm_dispatches(doc, label, variant)
        if timed
    )


def levels(exp, k):
    """{label: predicted level} of every arm of the experiment."""
    doc = inputs.events(exp)
    return {label: level(doc, label, k, width(exp, label)) for label in doc["arms"]}


def differences(exp):
    """(name, a, b) for every difference a - b of two keys in the experiment's contrasts.txt."""
    return [
        (name, spec[0][1], spec[1][1])
        for kind, name, spec in summarize.read_contrasts(f"{inputs.ROOT}/experiments/{exp}/contrasts.txt")
        if kind == "contrast" and [w for w, _ in spec] == [1.0, -1.0]
    ]


def width(exp, label):
    """The arm's partition width: PARTITION, or the whole array."""
    for line in Path(f"{inputs.ROOT}/experiments/{exp}/arms.txt").read_text().splitlines():
        tokens = line.split()
        if tokens and tokens[0] == label:
            settings = dict(x.split("=", 1) for x in tokens[2:] if "=" in x)
            return int(settings.get("PARTITION", "0")) or model.ARRAY_COLUMNS
    raise KeyError(label)


def arm_terms(exp, doc, label, k):
    """The model's dispatch time of an arm split by term (model.TERMS), each term's mean over the arm's timed
    dispatches."""
    w = width(exp, label)
    dispatches = [(entries, rows) for timed, entries, rows in arm_dispatches(doc, label) if timed]
    total = collections.Counter()
    for entries, rows in dispatches:
        total.update(model.dispatch_terms(entries, k, w, rows)[1])
    return {t: total[t] / len(dispatches) for t in model.TERMS}


def reconfig_terms(exp, label, run_label, k):
    """The predicted reconfiguration time of an arm (its dispatch minus its run-only arm's) split by term."""
    doc = inputs.events(exp)
    arm, run_only = arm_terms(exp, doc, label, k), arm_terms(exp, doc, run_label, k)
    return {t: arm[t] - run_only[t] for t in model.TERMS}


def differences_of(exp, arm_levels):
    """{name: predicted a - b} of the experiment's differences whose two arms have levels."""
    return {n: arm_levels[a] - arm_levels[b] for n, a, b in differences(exp) if a in arm_levels and b in arm_levels}


def main():
    data, derived = sys.argv[1:]
    inputs.set_folders(data, derived)
    os.makedirs(f"{derived}/model/predictions", exist_ok=True)
    for exp in PREDICTED:
        arm_levels = levels(exp, inputs.constants())
        rows = [("level", label, v) for label, v in arm_levels.items()]
        rows += [("difference", name, v) for name, v in differences_of(exp, arm_levels).items()]
        with open(f"{derived}/model/predictions/{exp.replace('/', '-')}.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["kind", "name", "model_us"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
