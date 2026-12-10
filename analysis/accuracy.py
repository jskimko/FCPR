#!/usr/bin/env python3
"""The model's predictions against every measured reconfiguration time (R_ rows) of the model-test experiments and
MatMul. results.py reports the error statistics, path ordering, Llama's saving and the ablations from here.

  accuracy.py <data> <derived>   writes <derived>/model/accuracy.csv
"""

import collections
import csv
import itertools
import statistics
import sys

import inputs
import predict

LLAMA = "model-test/llama"
EXPERIMENTS = tuple(e for e in predict.PREDICTED if e != LLAMA)
UNORDERED = ("model-test/ladder",)  # scored for error, not ordering
PATHS = ("rte", "cte", "cte-t", "cpr", "cpr-m1")
VARIANTS = ("cpr-g", "cpr-m1", "cpr-m2", "cpr-m4", "cpr-m5", "cpr-m6", "cpr-m7", "cpr-m8")
ABLATED = ("cmd", "dist", "R", "stream", "full_array", "delta")  # constants set to 0, one at a time

Scored = collections.namedtuple("Scored", "experiment name measured lo hi predicted")


def path_and_config(name):
    """(path, configuration suffix) of an R_ name: R_cpr-m1_rows4_C8 -> (cpr-m1, _rows4_C8)."""
    label = name.split("_", 1)[1]
    path, _, rest = label.partition("_")
    return path, "_" + rest if rest else ""


def separated(a, b):
    """Whether two intervals (value, lo, hi) do not overlap. False if either interval is missing (nan)."""
    return a[2] < b[1] or b[2] < a[1]


def predicted(exp, k=None):
    """{difference name: predicted us}, with the fitted constants unless k is given."""
    return predict.differences_of(exp, predict.levels(exp, k or inputs.constants()))


def scored(k=None):
    """[Scored] over every R_ contrast."""
    out = []
    for exp in EXPERIMENTS:
        p = predicted(exp, k)
        out += [
            Scored(exp, n, m, lo, hi, p[n])
            for n, (m, lo, hi) in inputs.summary(exp).items()
            if n.startswith("R_") and n in p
        ]
    return out


def ordering(rows, members):
    """(pairs ordered as measured, [misses]) over pairs of members in one configuration with separated intervals."""
    by_config = {}
    for r in rows:
        path, config = path_and_config(r.name)
        if path in members and r.experiment not in UNORDERED:
            by_config.setdefault((r.experiment, config), {})[path] = r
    ordered, misses = 0, []
    for key, paths in by_config.items():
        for a, b in itertools.combinations(sorted(paths), 2):
            x, y = paths[a], paths[b]
            if not separated((x.measured, x.lo, x.hi), (y.measured, y.lo, y.hi)):
                continue
            if (x.measured < y.measured) == (x.predicted < y.predicted):
                ordered += 1
            else:
                misses.append((key, a, x.measured, x.predicted, b, y.measured, y.predicted))
    return ordered, misses


def llama(k=None):
    """(predicted, measured) saving per token of CPR-M1 against CTE."""
    name = "saving_cpr-m1"
    return predicted(LLAMA, k)[name], inputs.summary(LLAMA)[name][0]


def error_stats(rows):
    def relative(r):
        return abs(r.predicted - r.measured) / r.measured

    worst = max(rows, key=relative)
    return {
        "n": len(rows),
        "mean": statistics.mean(relative(r) for r in rows),
        "median": statistics.median(relative(r) for r in rows),
        "mae": statistics.mean(abs(r.predicted - r.measured) for r in rows),
        "bias": statistics.mean((r.predicted - r.measured) / r.measured for r in rows),
        "within10": sum(relative(r) <= 0.10 for r in rows) / len(rows),
        "E": relative(worst),
        "E_at": f"{worst.experiment}:{worst.name}",
    }


def zeroed(v):
    """v with every constant set to 0, nested tables included (dist[kind][part])."""
    return {x: zeroed(y) for x, y in v.items()} if isinstance(v, dict) else 0.0


def ablations():
    """{constant: the MAPE with the constant set to 0}."""
    fitted = inputs.constants()
    return {name: error_stats(scored({**fitted, name: zeroed(fitted[name])}))["mean"] for name in ABLATED}


def main():
    data, derived = sys.argv[1:]
    inputs.set_folders(data, derived)
    with open(f"{derived}/model/accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["experiment", "name", "measured_us", "lo", "hi", "model_us", "rel_error"])
        for r in scored():
            writer.writerow(
                [
                    r.experiment,
                    r.name,
                    r.measured,
                    r.lo,
                    r.hi,
                    r.predicted,
                    (r.predicted - r.measured) / r.measured,
                ]
            )


if __name__ == "__main__":
    main()
