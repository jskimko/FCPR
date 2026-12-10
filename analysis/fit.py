#!/usr/bin/env python3
"""Fit the model's constants to the microbenchmarks, one least-squares fit per constant, in the order of STEPS.

fit.py <data> <derived>   writes <derived>/model/constants.json
"""

import json
import os
import re
import statistics
import sys
from pathlib import Path

import inputs
import model
import predict
import summarize

COMMAND_KINDS = ("W", "MW", "BW", "PATCH")
WIDTHS = range(1, model.ARRAY_COLUMNS + 1)
CORE_ROW_COUNTS = range(1, model.CORE_ROWS + 1)
DELTA_ROWS = (1, 2)  # core rows where almost no dispatch pays the whole-array cost
MULTICAST_MODES = ("cpr-g", "cpr-m1", "cpr-m8")
TILE_DISTANCE_COMMANDS = 1024  # commands to one tile in each tile-distance arm
EMPTY_IMAGE_NOPS = 3  # the empty image's records: three NOPs
LOAD_ROUNDS = 5  # rounds of alternating load and record fits
MICROBENCHMARKS = (
    "tile-distance",
    "cp-commands",
    "phase-wait",
    "round-trip",
    "stream",
    "image-load",
    "reset",
    "entry",
    "whole-array",
    "overlay-load",
)


def measured_levels(name):
    """{name: value} of a microbenchmark's summary."""
    return {n: v for n, (v, _, _) in inputs.summary(f"microbench/{name}").items()}


def bench_events(name):
    return inputs.events(f"microbench/{name}")


def per_dispatch(doc, label, count):
    """The mean over the arm's timed dispatches of count(event) summed over each dispatch's events."""
    return statistics.mean(
        sum(count(event) for events in entries for event in events)
        for timed, entries, _ in predict.arm_dispatches(doc, label)
        if timed
    )


def commands_of(kind):
    return lambda event: event[2].get(kind, 0) if event[0] == "H" else 0


def block_words(event):
    return event[1].get("BW", 0) if event[0] == "H" else 0


def least_squares(rows, ys):
    """Least squares through the origin, by Gauss-Jordan on the normal equations."""
    n = len(rows[0])
    a = [
        [sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * y for r, y in zip(rows, ys, strict=True))]
        for i in range(n)
    ]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[pivot] = a[pivot], a[i]
        for r in range(n):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i], strict=True)]
    return [a[i][n] / a[i][i] for i in range(n)]


def image_records(image, record_class):
    """The records of one class in a load image ({record id: (records, words)})."""
    return sum(n for rid, (n, _) in image.items() if model.RECORD_CLASS[rid] == record_class)


def image_words(image):
    return sum(words for _, words in image.values())


def first_image(doc, label):
    """The records of the first image the arm's config_1 entry loads."""
    entry = doc["builds"][doc["arms"][label]["build"]]["config_1"]
    return next(event[2] for event in entry if event[0] == "L")


def contrast_points(name, prefix):
    """{slope name: [(x, label)]} for the experiment's slope lines whose name starts with prefix."""
    path = f"{inputs.ROOT}/experiments/microbench/{name}/contrasts.txt"
    return {
        slope: points
        for kind, slope, points in summarize.read_contrasts(path)
        if kind == "slope" and slope.startswith(prefix)
    }


def model_slope(doc, points, k, w):
    return statistics.linear_regression(
        [x for x, _ in points], [predict.level(doc, lab, k, w) for _, lab in points]
    ).slope


def measured_slope(points, measured):
    return statistics.linear_regression([x for x, _ in points], [measured[lab] for _, lab in points]).slope


def fit_slopes(k, key, doc, measured, cases):
    """Set k[key] to the least-squares fit of the model's slopes to the measured ones over cases [(points, width)];
    each slope is linear in k[key]."""
    want = [measured_slope(points, measured) for points, _ in cases]
    k[key] = 0.0
    at_zero = [model_slope(doc, points, k, w) for points, w in cases]
    k[key] = 1.0
    per_unit = [model_slope(doc, points, k, w) - a for (points, w), a in zip(cases, at_zero, strict=True)]
    k[key] = sum(u * (m - a) for u, a, m in zip(per_unit, at_zero, want, strict=True)) / sum(u * u for u in per_unit)


def zero_constants():
    return {
        "cmd": {kind: 0.0 for kind in COMMAND_KINDS},
        "cword": 0.0,
        "R": 0.0,
        "wait": 0.0,
        "stream": 0.0,
        "load": {str(w): 0.0 for w in WIDTHS},
        "lrec": dict.fromkeys(sorted(set(model.RECORD_CLASS.values())), 0.0),
        "lword": 0.0,
        "full_array": {str(r): 0.0 for r in CORE_ROW_COUNTS},
        "delta": 0.0,
        "entry": 0.0,
        "dist": {kind: {"col": 0.0, "row": 0.0, "x": 0.0} for kind in model.DIST_KINDS},
    }


def distance(measured):
    """dist[kind] from tile-distance's corners (N commands to one tile at (7, 2), (0, 5), (7, 5) against (0, 2)): col
    per column, row per row above row 2, x the bilinear interaction (7 columns x 3 rows), us per command."""
    columns, rows = model.ARRAY_COLUMNS - 1, model.CORE_ROWS - 1
    return {
        kind: {
            "col": measured[f"col_r2_{kind.lower()}"] / (columns * TILE_DISTANCE_COMMANDS),
            "row": measured[f"row_c0_{kind.lower()}"] / (rows * TILE_DISTANCE_COMMANDS),
            "x": measured[f"inter_{kind.lower()}"] / (columns * rows * TILE_DISTANCE_COMMANDS),
        }
        for kind in model.DIST_KINDS
    }


def step_distance(k, docs, measured):
    """dist, from tile-distance. The later steps' predictions include it."""
    k["dist"] = distance(measured["tile-distance"])


def step_commands(k, docs, measured):
    """cmd[kind] and cword, fitted to level differences against command counts and block-write words (each m5_ arm
    minus m5_base, and the ta_ payload pairs)."""
    doc, cp_levels = docs["cp-commands"], measured["cp-commands"]

    def row(a, b):
        return [
            per_dispatch(doc, a, commands_of(kind)) - per_dispatch(doc, b, commands_of(kind)) for kind in COMMAND_KINDS
        ] + [per_dispatch(doc, a, block_words) - per_dispatch(doc, b, block_words)]

    pairs = [(lab, "m5_base") for lab in doc["arms"] if lab.startswith("m5_") and lab not in ("m5_base", "m5_nop")]
    pairs += [(f"ta_c{c}_P16048_base", f"ta_c{c}_P1024_base") for c in (1, 8)]
    coef = least_squares([row(a, b) for a, b in pairs], [cp_levels[a] - cp_levels[b] for a, b in pairs])
    k["cmd"] = dict(zip(COMMAND_KINDS, coef[:-1], strict=True))
    k["cword"] = coef[-1]


def step_phase(k, docs, measured):
    """R from round-trip's per-phase slopes (one column, so no wait), then wait from phase-wait's at widths 2-8."""
    points = contrast_points("round-trip", "phase8_")
    cases = [(points[f"phase8_r{r}"], model.ARRAY_COLUMNS) for r in (1, 4)]
    fit_slopes(k, "R", docs["round-trip"], measured["round-trip"], cases)
    points = contrast_points("phase-wait", "phase_w")
    cases = [(points[f"phase_w{w}"], w) for w in WIDTHS[1:]]
    fit_slopes(k, "wait", docs["phase-wait"], measured["phase-wait"], cases)


def step_stream(k, docs, measured):
    """stream from the per-word slopes of the unicast arms at widths 1-8."""
    points = contrast_points("stream", "word_u_")
    fit_slopes(k, "stream", docs["stream"], measured["stream"], [(points[f"word_u_w{w}"], w) for w in WIDTHS])


def step_loads(k, docs, measured):
    """load[w] from image-load's repeated empty-image loads, minus the empty image's records; lrec and lword fitted to
    the tc_ arms and overlay-load's loads against their records and words. The two depend on each other through the
    empty image's records, so they alternate for LOAD_ROUNDS rounds."""
    image_load, image_load_levels, reset_levels = docs["image-load"], measured["image-load"], measured["reset"]
    overlay, overlay_levels = docs["overlay-load"], measured["overlay-load"]
    load_points = contrast_points("image-load", "later_load_w")
    record_arms = [lab for lab in image_load["arms"] if re.match(r"tc_w\d_", lab)]
    classes = sorted(set(model.RECORD_CLASS.values()))
    rows = [
        [per_dispatch(image_load, lab, lambda e, c=c: image_records(e[2], c) if e[0] == "L" else 0) for c in classes]
        + [per_dispatch(image_load, lab, lambda e: image_words(e[2]) if e[0] == "L" else 0)]
        for lab in record_arms
    ]
    overlay_ys = []
    for w in (1, 8):  # the overlay image's records and words above the empty image's (the load base cancels)
        image, empty = first_image(overlay, f"ovl_w{w}"), first_image(overlay, f"ebase_w{w}")
        rows.append(
            [image_records(image, c) - image_records(empty, c) for c in classes]
            + [image_words(image) - image_words(empty)]
        )
        overlay_ys.append(overlay_levels[f"overlay_minus_empty_w{w}"])
    for _ in range(LOAD_ROUNDS):
        for w in WIDTHS:
            slope = measured_slope(load_points[f"later_load_w{w}"], image_load_levels)
            k["load"][str(w)] = slope - EMPTY_IMAGE_NOPS * k["lrec"]["nop"]
        no_records = dict(k, lrec={c: 0.0 for c in classes}, lword=0.0)
        ys = []
        for lab in record_arms:
            w = predict.width("microbench/image-load", lab)
            ys.append(
                image_load_levels[lab] - reset_levels[f"nop_w{w}"] - predict.level(image_load, lab, no_records, w)
            )
        coef = least_squares(rows, ys + overlay_ys)
        k["lrec"], k["lword"] = dict(zip(classes, coef[:-1], strict=True)), coef[-1]


def step_whole_array(k, docs, measured):
    """delta and full_array[rows] from whole-array at 8 columns: the measured (full - parts) minus the model's, averaged
    over the multicast modes. delta is the excess at DELTA_ROWS; full_array[rows] is the excess minus delta."""
    doc, whole_array_levels = docs["whole-array"], measured["whole-array"]
    no_whole_array = dict(k, full_array={str(r): 0.0 for r in CORE_ROW_COUNTS}, delta=0.0)

    def excess(arm):
        """(core rows, the arm's excess)"""
        build = doc["builds"][doc["arms"][arm]["build"]]
        configs = predict.config_numbers(build)
        rows = {predict.dispatch_rows(build, [f"config_{i}"]) for i in configs}
        if len(rows) != 1:
            raise ValueError(f"{arm}: configurations reach different core rows {rows}")
        r = rows.pop()
        measured_excess = whole_array_levels[f"{arm}:full"] - whole_array_levels[f"{arm}:parts"]
        return r, measured_excess - statistics.median(
            model.dispatch_time([build[f"config_{i}"]], no_whole_array, model.ARRAY_COLUMNS, r)
            - model.dispatch_time([build[f"config_{i}_data"]], no_whole_array, model.ARRAY_COLUMNS)
            for i in configs
        )

    excess_by_rows = {}  # before delta is taken out
    for n in CORE_ROW_COUNTS:
        per_mode = [
            excess(f"{mode}_rows{n + model.FIRST_CORE_ROW}_w8") for mode in MULTICAST_MODES
        ]  # labels count shim and memory rows
        if any(r != n for r, _ in per_mode):
            raise ValueError(f"the {n}-row arms reach other core rows: {per_mode}")
        excess_by_rows[n] = [x for _, x in per_mode]
    k["delta"] = statistics.mean(x for n in DELTA_ROWS for x in excess_by_rows[n])
    for n in CORE_ROW_COUNTS:
        k["full_array"][str(n)] = statistics.mean(excess_by_rows[n]) - k["delta"]


def step_entries(k, docs, measured):
    """entry: the slope of entry's levels against the dispatch's entries."""
    k["entry"] = measured_slope(contrast_points("entry", "per_entry")["per_entry"], measured["entry"])


# step_stream before step_phase: the phase probes stream a few words
STEPS = (step_distance, step_commands, step_stream, step_phase, step_loads, step_whole_array, step_entries)


def main():
    data, derived = sys.argv[1:]
    inputs.set_folders(data, derived)
    docs = {name: bench_events(name) for name in MICROBENCHMARKS}
    measured = {name: measured_levels(name) for name in MICROBENCHMARKS}
    k = zero_constants()
    for step in STEPS:
        step(k, docs, measured)
    os.makedirs(f"{derived}/model", exist_ok=True)
    Path(f"{derived}/model/constants.json").write_text(json.dumps(k, indent=1) + "\n")


if __name__ == "__main__":
    main()
