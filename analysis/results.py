#!/usr/bin/env python3
"""Every result that is not in a figure, one per line: `topic | quantity | value | unit`.

Units: tau is CTE's median dispatch on micro/full-array, Llama times are relative to CTE's dispatch per token, and
kappa_R is one CP register write. A line whose input is missing says which command makes it.

  results.py <data> <derived>   writes <derived>/results.txt
"""

import collections
import csv
import functools
import glob
import os
import re
import statistics
import sys

import accuracy
import fit
import inputs
import model
import predict
import summarize

# the paddings reported, in KB per core (micro/payload also has 48)
PADS_KB = (0, 2, 4, 8, 16, 32, 62)
RULE_SLOTS = 4224  # the array's packet rule slots
MICRO_DESIGN, MATMUL_DESIGN = "18-reconfig-scaling/", "17-whole-array-matmul/"  # build-name prefixes in events.json
LADDER_STEPS = ("T", "R", "C", "P", "G", "M1")  # micro/ladder's steps after CPR
STEPS = (*(f"cpr-{s.lower()}" for s in LADDER_STEPS[:4]), *accuracy.VARIANTS)  # CPR-T to CPR-P, then the variants
LINES = []


def put(topic, quantity, compute, unit=""):
    """Add one line. A missing input or a ValueError in compute becomes the line's value."""
    try:
        result = compute()
    except inputs.Missing as e:
        result = f"missing: {e}"
    except ValueError as e:  # includes statistics.StatisticsError
        result = f"not computable: {e}"
    LINES.append(f"{topic} | {quantity} | {result} | {'' if isinstance(result, str) else unit}".rstrip())


def value(exp, name):
    """The median of one row of an experiment's summary."""
    return inputs.summary(exp)[name][0]


def tau():
    return value("micro/full-array", "cte")


def llama_token():
    return value("llama/paths", "cte")


def kappa_r():
    return inputs.constants()["cmd"]["W"]


def payload(name, kb):
    """A row at one padding from micro/payload or, between its grid points, micro/payload-fine."""
    key = f"{name}_pad{kb}KB"
    return inputs.summary("micro/payload").get(key) or inputs.summary("micro/payload-fine").get(key)


def payload_rows(name):
    """[(padding in KB, summary row)] of a row over every padding of micro/payload and micro/payload-fine."""
    kbs = sorted(
        {
            int(m[1])
            for exp in ("micro/payload", "micro/payload-fine")
            for n in inputs.summary(exp)
            if (m := re.fullmatch(rf"{re.escape(name)}_pad(\d+)KB", n))
        }
    )
    return [(kb, payload(name, kb)) for kb in kbs]


def payload_points(name):
    return [(kb, row[0]) for kb, row in payload_rows(name)]


def run_only_gaps():
    """{design: [gaps]}, each the absolute difference between two paths' run-only dispatches of one configuration."""
    micro = [
        value(exp, n)
        for exp in ("micro/full-array", "micro/columns")
        for n in inputs.summary(exp)
        if n.startswith("runcheck_cpr")
    ]
    cpr_m1 = dict(payload_points("cpr-m1-run-only"))
    micro += [cte - cpr_m1[kb] for kb, cte in payload_points("cte-run-only") if kb in cpr_m1]
    matmul = [value("matmul/columns", n) for n in inputs.summary("matmul/columns") if n.startswith("runcheck_cpr")]
    return {"Micro": [abs(g) for g in micro], "MatMul": [abs(g) for g in matmul]}


def resolution(design=None):
    """The resolution of reconfiguration times (us): the largest run-only gap, of one design or of all."""
    gaps = run_only_gaps()
    return max(x for d in ([design] if design else gaps) for x in gaps[d])


def compile_time(exp, arm):
    """The median compile time of an arm's clean builds."""
    path = f"{inputs.DATA}/{exp}/compile_times.csv"
    times = []
    if os.path.exists(path):
        with open(path) as f:
            times = [
                float(r["compile_s"])
                for r in csv.DictReader(f)
                if r["arm"] == arm and r["ok"] == "1" and r["compile_s"]
            ]
    if not times:
        raise inputs.Missing(f"experiment {exp} --clean")
    return statistics.median(times)


def overlay_install():
    """The median of CPR-M1's one-time overlay installs on Llama."""
    us = []
    for run in inputs.valid_runs("llama/paths"):
        with summarize.open_raw(run) as f:
            us += [float(r["us"]) for r in csv.DictReader(f) if r["label"] == "cpr-m1" and r["stream"] == "install"]
    if not us:
        raise inputs.Missing("experiment llama/paths")
    return statistics.median(us)


def token_layout():
    """(reconfigurations per layer, layers, reconfigurations after them) of CPR-M1's Llama token: a layer is the
    shortest run of designs that the token repeats from its start."""
    entries = next(d["entries"] for d in inputs.events("llama/paths")["arms"]["cpr-m1"]["dispatch"] if d["timed"])
    design = [e.rsplit("_", 1)[0] for e in entries]
    per_layer = next(n for n in range(1, len(design)) if design[:n] == design[n : 2 * n])
    layers = 1
    while design[layers * per_layer : (layers + 1) * per_layer] == design[:per_layer]:
        layers += 1
    return per_layer, layers, len(design) - per_layer * layers


def llama_designs():
    """{design: the most input channels one shim tile gives its data} in IRON's CTE build (events' `_shim_inputs`)."""
    return inputs.events("llama/paths")["builds"]["llama/cte"]["_shim_inputs"]


@functools.cache
def dispatch_samples(exp):
    """{key: every timed dispatch's time (us)} of an experiment, as summarize.py reads them."""
    per_key = summarize.read_runs(inputs.valid_runs(exp))[0]
    return {key: [us for times in by_invocation.values() for us in times] for key, by_invocation in per_key.items()}


def level_cut(times):
    """The time that best splits dispatch times into two levels (two-means), over the fastest 95%."""
    v = sorted(times)[: int(0.95 * len(times))]
    if len(v) < 2:
        raise ValueError(f"{len(v)} dispatch times: no two levels")
    n, total, squares = len(v), sum(v), sum(x * x for x in v)
    best, below, below_squares = None, 0.0, 0.0
    for i in range(1, n):
        below += v[i - 1]
        below_squares += v[i - 1] ** 2
        above, above_squares = total - below, squares - below_squares
        cost = below_squares - below**2 / i + above_squares - above**2 / (n - i)
        if best is None or cost < best[0]:
            best = (cost, (v[i - 1] + v[i]) / 2)
    return best[1]


WHOLE_ARRAY_ROWS = tuple(n + model.FIRST_CORE_ROW for n in fit.CORE_ROW_COUNTS)  # as the labels count rows
LEVEL_ARMS = {  # CPR-M1 on 8 columns at 4, 5 and 6 rows
    4: ("micro/rows", "cpr-m1_rows4_C8"),
    5: ("micro/rows", "cpr-m1_rows5_C8"),
    6: ("micro/columns", "cpr-m1_C8"),
}


def higher_share(times, cut):
    return 100 * sum(t >= cut for t in times) / len(times)


def level_gap(times, cut):
    """The median of the higher level minus that of the lower."""
    return statistics.median(t for t in times if t >= cut) - statistics.median(t for t in times if t < cut)


def levels_section():
    """Full dispatches over 8 columns fall on two levels: each arm's share at the higher level, and the gap between
    the levels where both are common."""

    def whole_array(path, rows):
        return dispatch_samples("microbench/whole-array")[f"{path}_rows{rows}_w8:full"]

    @functools.cache
    def whole_array_cut():
        return level_cut([t for p in fit.MULTICAST_MODES for r in WHOLE_ARRAY_ROWS for t in whole_array(p, r)])

    @functools.cache
    def arms_cut():
        return level_cut([t for exp, key in LEVEL_ARMS.values() for t in dispatch_samples(exp)[key]])

    for path in fit.MULTICAST_MODES:
        for rows in WHOLE_ARRAY_ROWS:
            put(
                "levels",
                f"whole-array, {path.upper()} at {rows} rows: dispatches at the higher level",
                lambda p=path, r=rows: higher_share(whole_array(p, r), whole_array_cut()),
                "%",
            )
        for rows in (5, 6):
            put(
                "levels",
                f"whole-array, {path.upper()} at {rows} rows: the higher level above the lower",
                lambda p=path, r=rows: level_gap(whole_array(p, r), whole_array_cut()) / kappa_r(),
                "kappa_R",
            )
    for rows, (exp, key) in LEVEL_ARMS.items():
        put(
            "levels",
            f"CPR-M1 at 8 columns, {rows} rows: dispatches at the higher level",
            lambda e=exp, k=key: higher_share(dispatch_samples(e)[k], arms_cut()),
            "%",
        )
        if rows > 4:
            put(
                "levels",
                f"CPR-M1 at 8 columns, {rows} rows: the higher level above the lower",
                lambda e=exp, k=key: level_gap(dispatch_samples(e)[k], arms_cut()) / kappa_r(),
                "kappa_R",
            )


def setup():
    for design in ("Micro", "MatMul"):
        put("setup", f"run-only resolution, {design}", lambda d=design: resolution(d) / tau(), "tau")

    def slower_run_only():
        names = [
            n
            for exp in ("micro/full-array", "micro/columns", "matmul/columns")
            for n, r in inputs.summary(exp).items()
            if n.startswith("runcheck_cpr") and r[1] > 0
        ]
        return ", ".join(names) or "on no design"

    put("setup", "our build's run-only dispatch measurably slower than the CP path's", slower_run_only)
    put("setup", "tau", lambda: tau() / kappa_r(), "kappa_R")
    for design, exp, cpr, cte, baseline in (
        ("Micro", "micro/full-array", "cpr-m1", "cte", None),
        ("MatMul", "matmul/columns", "cpr-m1_C8", "cte_C8", None),
        ("Llama decode", "llama/paths", "cpr-m1", "cte", "cpr"),
    ):
        put(
            "setup",
            f"compile time, ours / CTE, {design}",
            lambda e=exp, a=cpr, c=cte: compile_time(e, a) / compile_time(e, c),
            "x",
        )
        if baseline:
            put(
                "setup",
                f"compile time, baseline CPR / CTE, {design}",
                lambda e=exp, a=baseline, c=cte: compile_time(e, a) / compile_time(e, c),
                "x",
            )


def paths():
    for p in ("CTE", "RTE"):
        put(
            "paths",
            f"CPR-M1 dispatch speedup over {p}",
            lambda p=p: value("micro/full-array", f"speedup_{p.lower()}_cpr-m1"),
            "x",
        )
    for p in ("CTE", "RTE"):
        put(
            "paths",
            f"CPR-M1 reconfiguration speedup over {p}",
            lambda p=p: value("micro/full-array", f"speedup-R_{p.lower()}_cpr-m1"),
            "x",
        )
    put("paths", "CPR-M1 reconfiguration time", lambda: value("micro/full-array", "R_cpr-m1") / tau(), "tau")
    put("paths", "CTE-T dispatch speedup over CTE", lambda: value("micro/full-array", "speedup_cte_cte-t"), "x")
    put(
        "paths",
        "CPR-M1 dispatch speedup over CTE-T",
        lambda: value("micro/full-array", "cte-t") / value("micro/full-array", "cpr-m1"),
        "x",
    )
    for p in ("rte", "cte", "cpr", "cpr-m1"):
        for c in (1, 8):
            put(
                "paths",
                f"{p.upper()} dispatch at {c} column{'s' if c > 1 else ''}, against CTE's at 8",
                lambda p=p, c=c: value("micro/columns", f"{p}_C{c}") / value("micro/columns", "cte_C8"),
                "x",
            )
    put(
        "paths",
        "seven added columns lengthen CPR-M1's reconfiguration by",
        lambda: value("micro/columns", "growth_cpr-m1") / tau(),
        "tau",
    )
    put(
        "paths",
        "... against what they add to CTE's",
        lambda: value("micro/columns", "growth_cpr-m1") / value("micro/columns", "growth_cte"),
        "x",
    )

    def not_faster():
        out = []
        for tag, exp in (
            ("full-array", "micro/full-array"),
            ("columns", "micro/columns"),
            ("rows", "micro/rows"),
            ("matmul", "matmul/columns"),
        ):
            d = inputs.summary(exp)
            for n in d:
                if n.startswith("R_cpr-m1"):
                    cfg = n[len("R_cpr-m1") :]
                    out += [
                        f"{tag}{cfg} vs {p}"
                        for p in ("rte", "cte", "cte-t")
                        if f"R_{p}{cfg}" in d and not d[n][2] < d[f"R_{p}{cfg}"][1]
                    ]
        return ", ".join(out) or "none"

    put("paths", "configurations where CPR-M1 does not outperform a CP path", not_faster)
    put("paths", "Llama: CPR-M1 token speedup over CTE", lambda: value("llama/paths", "speedup_cte_cpr-m1"), "x")
    for p in ("rte", "cpr", "cpr-m1"):
        put(
            "paths",
            f"Llama: {p.upper()} dispatch per token, against CTE's",
            lambda p=p: value("llama/paths", p) / llama_token(),
            "x",
        )
    put(
        "paths",
        "Llama: CTE dispatch per token in CPR's run, against CTE's",
        lambda: 100 * abs(value("llama/paths", "cte-with-cpr") / llama_token() - 1),
        "%",
    )
    for p in ("cte", "cpr-m1"):
        put(
            "paths",
            f"Llama: reconfiguration's share of a token, {p.upper()}",
            lambda p=p: 100 * value("llama/split", f"share_{p}"),
            "%",
        )
    put(
        "paths",
        "Llama: data movement CTE's build adds against CPR-M1's, share of a CTE token",
        lambda: 100 * value("llama/split", "data_cte_minus_cpr-m1") / value("llama/split", "cte"),
        "%",
    )
    put(
        "paths",
        "Llama: CPR-M1 reconfiguration speedup over CTE",
        lambda: value("llama/split", "speedup-R_cte_cpr-m1"),
        "x",
    )
    put(
        "paths",
        "Llama: the overlay's one-time install, share of CPR-M1's saving per token",
        lambda: 100 * overlay_install() / value("llama/paths", "saving_cpr-m1"),
        "%",
    )
    put(
        "paths",
        "Llama: reconfigurations per decode token",
        lambda: next(
            len(d["entries"]) for d in inputs.events("llama/paths")["arms"]["cpr-m1"]["dispatch"] if d["timed"]
        ),
        "dispatch entries",
    )
    for what, i, unit in (
        ("reconfigurations per layer", 0, "dispatch entries"),
        ("layers", 1, "layers"),
        ("reconfigurations after the layers", 2, "dispatch entries"),
    ):
        put("paths", f"Llama: {what}", lambda i=i: token_layout()[i], unit)
    put("paths", "Llama: designs in a decode step", lambda: len(llama_designs()), "designs")
    put(
        "paths",
        "Llama: designs whose data takes both input channels of a shim tile",
        lambda: sum(n == 2 for n in llama_designs().values()),
        "designs",
    )
    for tag, exp, cfg in (
        ("Micro full array", "micro/full-array", ""),
        ("MatMul at 8 columns", "matmul/columns", "_C8"),
    ):
        put(
            "paths",
            f"CPR-M8 against CPR-M1, {tag}",
            lambda e=exp, c=cfg: (
                "separated"
                if accuracy.separated(inputs.summary(e)[f"cpr-m1{c}"], inputs.summary(e)[f"cpr-m8{c}"])
                else "tie"
            ),
        )
    put(
        "paths",
        "Llama: CPR-M8 dispatch per token against CPR-M1's",
        lambda: 100 * (value("llama/paths", "cpr-m8") / value("llama/paths", "cpr-m1") - 1),
        "%",
    )


MODEL_ARMS = (  # (label, experiment, arm, its run-only arm): the ladder's steps, then the CP paths
    ("CPR", "micro/ladder", "cpr", "cte-run-only"),
    *((f"CPR-{s}", "micro/ladder", f"cpr-{s.lower()}", "cpr-m1-run-only") for s in LADDER_STEPS),
    ("RTE", "micro/full-array", "rte", "cte-run-only"),
    ("CTE", "micro/full-array", "cte", "cte-run-only"),
    ("CTE-T", "micro/full-array", "cte-t", "cte-run-only"),
)


@functools.cache
def model_terms():
    """{label: {term: predicted reconfiguration time}} of MODEL_ARMS."""
    return {label: predict.reconfig_terms(exp, arm, run, inputs.constants()) for label, exp, arm, run in MODEL_ARMS}


def term_share(label, term):
    terms = model_terms()[label]
    return 100 * terms[term] / sum(terms.values())


def reset_cost():
    """L_W at the full array's width: one reset."""
    return inputs.constants()["load"][str(model.ARRAY_COLUMNS)]


def ablation():
    for s in LADDER_STEPS:
        put(
            "ablation",
            f"step {s}'s share of CPR's dispatch",
            lambda s=s: 100 * value("micro/ladder", f"step_cpr-{s.lower()}") / value("micro/ladder", "cpr"),
            "%",
        )
    for label in ("CPR", "CPR-T", "CPR-R", "CPR-C"):
        put(
            "ablation",
            f"round trips' share of {label}'s reconfiguration (model)",
            lambda label=label: term_share(label, "round_trip"),
            "%",
        )
    for label in ("CPR-P", "CPR-G", "CPR-M1"):
        put(
            "ablation",
            f"CP commands' share of {label}'s reconfiguration (model)",
            lambda label=label: term_share(label, "cmd"),
            "%",
        )
        put(
            "ablation",
            f"whole-array cost's share of {label}'s reconfiguration (model)",
            lambda label=label: term_share(label, "phi"),
            "%",
        )
    put(
        "ablation",
        "the overlay's reload, share of CPR's reconfiguration (model)",
        lambda: 100 * (model_terms()["CPR"]["load"] - reset_cost()) / sum(model_terms()["CPR"].values()),
        "%",
    )
    put(
        "ablation",
        "CTE-T's added CP commands, share of the two resets (model)",
        lambda: 100 * (model_terms()["CTE-T"]["cmd"] - model_terms()["CTE"]["cmd"]) / (2 * reset_cost()),
        "%",
    )
    put(
        "ablation",
        "CTE-T's added CP commands, share of the two resets (measured times, model's reset)",
        lambda: (
            100
            * (2 * reset_cost() - (value("micro/full-array", "R_cte") - value("micro/full-array", "R_cte-t")))
            / (2 * reset_cost())
        ),
        "%",
    )


def entry_counts(entry):
    """(totals, control words per column) of one entry's events."""
    totals, column_words = collections.Counter(), collections.Counter()
    for event in entry:
        if event[0] == "H":
            totals["cmd"] += sum(event[2].values())
            totals["block writes"] += event[2].get("BW", 0)
            totals["hwords"] += sum(event[1].values())
        elif event[0] == "P" and event[2] == 1:
            totals["bds"] += event[3]
            totals["chains"] += 1
            totals["cwords"] += event[4]
            column_words[event[1]] += event[4]
        elif event[0] == "S":
            totals["syncs"] += 1
            totals["cmd"] += 1
        elif event[0] == "L":
            totals["records"] += sum(n for n, _words in event[2].values())
            totals["iwords"] += sum(words for _n, words in event[2].values())
    totals["phases"] = sum(1 for _, control in model.phases(entry) if control)
    return totals, column_words


def config_counts(exp, build, run, config="config_1", data="config_1_data"):
    """Counts of one configuration entry minus its run-only build's data entry, and the busiest column's words."""
    doc = inputs.events(exp)
    totals, column_words = entry_counts(doc["builds"][build][config])
    run_totals, run_column_words = entry_counts(doc["builds"][run][data])
    totals.subtract(run_totals)
    column_words.subtract(run_column_words)
    return totals, max(column_words.values(), default=0)


# CPR's counts subtract cpr-m1-run-only like the other CPR paths; its time R_cpr, and MODEL_ARMS, use cte-run-only.
COUNTED = [  # (label, experiment, build, its run-only build); the time is the experiment's R_<build>
    ("RTE", "micro/full-array", "rte", "cte-run-only"),
    ("CTE", "micro/full-array", "cte", "cte-run-only"),
    ("CTE-T", "micro/full-array", "cte-t", "cte-run-only"),
    ("CPR", "micro/ladder", "cpr", "cpr-m1-run-only"),
    ("CPR-T", "micro/ladder", "cpr-t", "cpr-m1-run-only"),
    ("CPR-R", "micro/ladder", "cpr-r", "cpr-m1-run-only"),
    ("CPR-C", "micro/ladder", "cpr-c", "cpr-m1-run-only"),
    ("CPR-P", "micro/ladder", "cpr-p", "cpr-m1-run-only"),
    ("CPR-G", "micro/ladder", "cpr-g", "cpr-m1-run-only"),
    ("CPR-M1", "micro/ladder", "cpr-m1", "cpr-m1-run-only"),
    ("CPR-M2", "micro/payload", "cpr-m2_pad0KB", "cpr-m1-run-only"),
    ("CPR-M4", "micro/payload", "cpr-m4_pad0KB", "cpr-m1-run-only"),
    ("CPR-M8", "micro/ladder", "cpr-m8", "cpr-m1-run-only"),
]


@functools.cache
def micro_counts(exp, build, run):
    """Counts of one reconfiguration of Micro's full array, without padding: a configuration entry minus the run-only
    build's data entry. Bytes are control words in band, else CP write words, else (RTE) image words."""
    distinct = set()
    for i in predict.config_numbers(inputs.events(exp)["builds"][MICRO_DESIGN + build]):
        totals, busiest = config_counts(
            exp, MICRO_DESIGN + build, MICRO_DESIGN + run, f"config_{i}", f"config_{i}_data"
        )
        words = totals["cwords"] if totals["chains"] else (totals["hwords"] or totals["iwords"])
        distinct.add(
            (totals["bds"], totals["syncs"], totals["phases"], 4 * words, busiest, totals["cmd"], totals["records"])
        )
    if len(distinct) != 1:
        raise ValueError(f"{build}: counts differ over the configurations: {distinct}")
    bds, syncs, phases, nbytes, busiest, cmd, records = distinct.pop()
    return {
        "transfers": bds,
        "awaits": syncs,
        "phases": phases,
        "bytes": nbytes,
        "busiest column": busiest,
        "CP commands": cmd,
        "image records": records,
    }


def table_counts():
    units = {
        "transfers": "BDs",
        "awaits": "syncs",
        "phases": "phases",
        "bytes": "B",
        "busiest column": "words",
        "CP commands": "commands",
    }
    for label, exp, build, run in COUNTED:
        for field, unit in units.items():
            put("counts", f"{label} {field}", lambda e=exp, b=build, r=run, f=field: micro_counts(e, b, r)[f], unit)
        put(
            "counts",
            f"{label} reconfiguration time, against CTE's",
            lambda e=exp, b=build: value(e, f"R_{b}") / value("micro/full-array", "R_cte"),
            "x",
        )
    for c in (1, 8):
        put(
            "counts",
            f"CPR-M1 CP commands, Micro at {c} column{'s' if c > 1 else ''} (micro/columns)",
            lambda c=c: config_counts(
                "micro/columns",
                f"{MICRO_DESIGN}cpr-m1{'' if c == 8 else f'_C{c}'}",
                f"{MICRO_DESIGN}cpr-m1-run-only{'' if c == 8 else f'_C{c}'}",
            )[0]["cmd"],
            "commands",
        )
    put(
        "counts",
        "RTE image records",
        lambda: micro_counts("micro/full-array", "rte", "cte-run-only")["image records"],
        "records",
    )


def crossover(a, b):
    """The padding (KB) where R_a falls below R_b, linear between measured points."""
    pa, pb = dict(payload_points(f"R_{a}")), dict(payload_points(f"R_{b}"))
    prev = None
    for kb in sorted(set(pa) & set(pb)):
        diff = pa[kb] - pb[kb]
        if prev and prev[1] > 0 >= diff:
            return prev[0] + (kb - prev[0]) * prev[1] / (prev[1] - diff)
        prev = (kb, diff)
    raise ValueError(f"R_{a} never falls below R_{b}")


def slope_per_kb(name, from_kb):
    points = [(kb, value("micro/payload", f"{name}_pad{kb}KB")) for kb in PADS_KB if kb >= from_kb]
    return statistics.linear_regression(*zip(*points, strict=True))[0]


def predicted_level(exp, arm, k):
    return predict.level(inputs.events(exp), arm, k, predict.width(exp, arm))


def stream_past_round_trip(exp, arm, run):
    """The model's streaming time beyond the round trips: the prediction minus the prediction without stream cost."""
    k = inputs.constants()
    no_stream = dict(k, stream=0.0)
    return (predicted_level(exp, arm, k) - predicted_level(exp, run, k)) - (
        predicted_level(exp, arm, no_stream) - predicted_level(exp, run, no_stream)
    )


def matmul_counts(arm):
    """Counts of MatMul's configuration at 8 columns, as config_counts."""
    return config_counts(
        "matmul/columns",
        f"{MATMUL_DESIGN}{arm}_C8",
        f"{MATMUL_DESIGN}cpr-g-run-only_C8",
        "sequence",
        "sequence_data",
    )[0]


@functools.cache
def span_saving_terms():
    """{term: the model's saving of the span (CPR-M8) against CPR-G} on MatMul at 8 columns."""
    cpr_g = predict.reconfig_terms("matmul/columns", "cpr-g_C8", "cpr-g-run-only_C8", inputs.constants())
    span = predict.reconfig_terms("matmul/columns", "cpr-m8_C8", "cpr-g-run-only_C8", inputs.constants())
    return {t: cpr_g[t] - span[t] for t in cpr_g}


def payload_section():
    for p in ("cte", "cte-t"):
        put("payload", f"CPR's reconfiguration overtakes {p.upper()}'s at", lambda p=p: crossover("cpr", p), "KB")
    put(
        "payload",
        "CPR's cost per padding KB against CTE's",
        # basic CPR's time grows linearly only from 16 KB (4,096 words) on
        lambda: slope_per_kb("R_cpr", 16) / slope_per_kb("R_cte", 0),
        "x",
    )
    put(
        "payload",
        "CTE-T's cost per padding KB against CTE's",
        lambda: slope_per_kb("R_cte-t", 0) / slope_per_kb("R_cte", 0),
        "x",
    )
    for kb in PADS_KB[1:]:
        put(
            "payload",
            f"CPR-M1's reconfiguration at {kb} KB against no padding",
            lambda kb=kb: (
                100 * (value("micro/payload", f"R_cpr-m1_pad{kb}KB") / value("micro/payload", "R_cpr-m1_pad0KB") - 1)
            ),
            "%",
        )
    put(
        "payload",
        "CPR-M1 against CTE at 62 KB",
        lambda: value("micro/payload", "R_cte_pad62KB") / value("micro/payload", "R_cpr-m1_pad62KB"),
        "x",
    )
    put(
        "payload",
        "column multicast shortens CPR-G at 62 KB by",
        lambda: 100 * (1 - value("micro/payload", "R_cpr-m1_pad62KB") / value("micro/payload", "R_cpr-g_pad62KB")),
        "%",
    )
    for c in (2, 4, 6, 8):
        for what, arm in (("CPR-M1", "cpr-m1"), ("span", f"cpr-m{c}")):
            put(
                "payload",
                f"MatMul: {what}'s saving against CPR-G at C{c}",
                lambda c=c, a=arm: (
                    100 * (1 - value("matmul/columns", f"R_{a}_C{c}") / value("matmul/columns", f"R_cpr-g_C{c}"))
                ),
                "%",
            )
    for what, arm in (("span", "cpr-m8"), ("CPR-G", "cpr-g")):
        put(
            "payload",
            f"MatMul at 8 columns, {what}'s reconfiguration",
            lambda a=arm: value("matmul/columns", f"R_{a}_C8") / tau(),
            "tau",
        )
    put(
        "payload",
        "MatMul at 2 columns, span against CPR-G",
        lambda: (
            "separated"
            if accuracy.separated(
                inputs.summary("matmul/columns")["cpr-g_C2"], inputs.summary("matmul/columns")["cpr-m2_C2"]
            )
            else "tie"
        ),
    )
    for what, arm in (("CPR-G", "cpr-g"), ("span", "cpr-m8")):
        put("payload", f"MatMul at 8 columns, {what}: CP commands", lambda a=arm: matmul_counts(a)["cmd"], "commands")
        put(
            "payload",
            f"MatMul at 8 columns, {what}: block-write commands",
            lambda a=arm: matmul_counts(a)["block writes"],
            "commands",
        )
    put(
        "payload",
        "MatMul at 8 columns, span cuts the control bytes by",
        lambda: 100 * (1 - matmul_counts("cpr-m8")["cwords"] / matmul_counts("cpr-g")["cwords"]),
        "%",
    )
    put(
        "payload",
        "MatMul at 8 columns, span's saving against CPR-G (model)",
        lambda: sum(span_saving_terms().values()),
        "us",
    )
    for term, what in (("cmd", "CP commands"), ("round_trip", "round trips"), ("stream", "streaming")):
        put(
            "payload",
            f"MatMul at 8 columns, span's saving against CPR-G (model): {what}",
            lambda t=term: span_saving_terms()[t],
            "us",
        )
    for what, arm in (("CPR-M1", "cpr-m1"), ("span", "cpr-m8")):
        put(
            "payload",
            f"Micro full array, {what} cuts the control bytes against CPR-G by",
            lambda a=arm: (
                100
                * (
                    1
                    - micro_counts("micro/full-array", a, "cpr-m1-run-only")["bytes"]
                    / micro_counts("micro/full-array", "cpr-g", "cpr-m1-run-only")["bytes"]
                )
            ),
            "%",
        )
    for kb in PADS_KB[1:]:
        put(
            "payload",
            f"CPR-M1's busiest column at {kb} KB",
            lambda kb=kb: config_counts(
                "micro/payload", f"{MICRO_DESIGN}cpr-m1_pad{kb}KB", f"{MICRO_DESIGN}cpr-m1-run-only_pad{kb}KB"
            )[1],
            "words",
        )
    put(
        "payload",
        "a full-array phase streams about",
        lambda: value("microbench/phase-wait", "phase_w8") / inputs.constants()["stream"],
        "words",
    )
    put(
        "payload",
        "Llama's busiest column",
        lambda: max(
            max(entry_counts(entry)[1].values(), default=0)
            for op, entry in inputs.events("llama/paths")["builds"]["llama/cpr-g"].items()
            if not op.startswith("_")
        ),
        "words",
    )
    put(
        "payload",
        "the longest stream past its round trip",
        lambda: (
            max(
                stream_past_round_trip(exp, arm, run)
                for exp, arm, run in (
                    ("micro/full-array", "cpr-m1", "cpr-m1-run-only"),
                    *(("matmul/columns", f"{a}_C8", "cpr-g-run-only_C8") for a in ("cpr-g", "cpr-m1", "cpr-m8")),
                )
            )
            / tau()
        ),
        "tau",
    )


@functools.cache
def overlay():
    """The most rule slots in any build's overlay (events' `_overlay`)."""
    slots = [
        b["_overlay"]["slots"]
        for path in glob.glob(f"{inputs.DATA}/*/*/events.json.gz")
        for b in inputs.events(os.path.relpath(os.path.dirname(path), inputs.DATA))["builds"].values()
        if b.get("_overlay")
    ]
    if not slots:
        raise inputs.Missing("experiment all")
    return max(slots)


accuracy_rows = functools.cache(accuracy.scored)
ablations = functools.cache(accuracy.ablations)


@functools.cache
def ordering(members):
    return accuracy.ordering(accuracy_rows(), members)


def accuracy_summary():
    return accuracy.error_stats(accuracy_rows())


def measured_times():
    return [r.measured for r in accuracy_rows()]


def error(row):
    """A row's predicted minus measured time."""
    return row.predicted - row.measured


@functools.cache
def outside_tolerance():
    """The rows outside 10% and outside the resolution."""
    return [r for r in accuracy_rows() if abs(error(r)) / r.measured > 0.10 and abs(error(r)) > resolution()]


FAMILIES = {  # the paths of model-error statements, by family
    "RTE": ("rte",),
    "CTE": ("cte",),
    "CTE-T": ("cte-t",),
    "CPR": ("cpr",),
    "CPR-T to CPR-M8": STEPS,
}


def check_families(paths):
    unknown = set(paths) - {p for family in FAMILIES.values() for p in family}
    if unknown:
        raise ValueError(f"paths in no family: {sorted(unknown)}")


def rows_of(paths):
    rows = accuracy_rows()
    check_families(accuracy.path_and_config(r.name)[0] for r in rows)
    return [r for r in rows if accuracy.path_and_config(r.name)[0] in paths]


def signed(row):
    return error(row) / row.measured


def dispatch(row):
    """The dispatch time of a row's arm (its name without the R_)."""
    return value(row.experiment, row.name.removeprefix("R_"))


def matmul_row(path, c):
    return next(r for r in accuracy_rows() if r.experiment == "matmul/columns" and r.name == f"R_{path}_C{c}")


def outside_patterns():
    """Rows outside 10% and outside the resolution, other than CTE-T's, CPR-C's and MatMul's in-band paths at 4 to 7
    columns."""

    def matmul_middle(r):
        path, config = accuracy.path_and_config(r.name)
        return r.experiment == "matmul/columns" and path.startswith("cpr-") and config in ("_C4", "_C5", "_C6", "_C7")

    return [
        r
        for r in accuracy_rows()
        if accuracy.path_and_config(r.name)[0] not in ("cte-t", "cpr-c")
        and not matmul_middle(r)
        and r not in outside_tolerance()
    ]


ABLATED_TERMS = {
    "cmd": "the command costs",
    "dist": "the cost by tile",
    "R": "the round trip",
    "stream": "streaming",
    "full_array": "the whole-array cost",
    "delta": "the in-band cost",
}


def model_section():
    put("model", "reconfiguration times tested", lambda: accuracy_summary()["n"], "times")
    put("model", "MAPE", lambda: 100 * accuracy_summary()["mean"], "%")
    put("model", "median absolute percentage error", lambda: 100 * accuracy_summary()["median"], "%")
    put("model", "MAE", lambda: accuracy_summary()["mae"], "us")
    put("model", "MAE, in tau", lambda: accuracy_summary()["mae"] / tau(), "tau")
    put("model", "bias", lambda: 100 * accuracy_summary()["bias"], "%")
    put("model", "within 10%", lambda: 100 * accuracy_summary()["within10"], "%")
    put("model", "largest relative error", lambda: 100 * accuracy_summary()["E"], "%")
    put("model", "largest relative error at", lambda: accuracy_summary()["E_at"])
    for kind, members in (("path", accuracy.PATHS), ("variant", accuracy.VARIANTS)):
        put("model", f"{kind} ordering: pairs ordered as measured", lambda m=members: ordering(m)[0], "pairs")
        put(
            "model",
            f"{kind} ordering: separated pairs",
            lambda m=members: ordering(m)[0] + len(ordering(m)[1]),
            "pairs",
        )
        try:
            misses = ordering(members)[1]
        except inputs.Missing:
            continue  # the lines above name what is missing
        for (exp, cfg), a, ma, pa, b, mb, pb in misses:
            for arm, source, v in (
                (a, "measured", ma),
                (a, "predicted", pa),
                (b, "measured", mb),
                (b, "predicted", pb),
            ):
                put("model", f"{kind} ordering miss, {exp}{cfg}: {arm.upper()} {source}", lambda v=v: v, "us")
    put("model", "Llama saving per token, predicted", lambda: accuracy.llama()[0] / 1000, "ms")
    put("model", "Llama saving per token, measured", lambda: accuracy.llama()[1] / 1000, "ms")
    put("model", "Llama saving per token, error", lambda: 100 * (accuracy.llama()[0] / accuracy.llama()[1] - 1), "%")
    for term in accuracy.ABLATED:
        put("model", f"without {ABLATED_TERMS[term]}: MAPE", lambda t=term: 100 * ablations()[t], "%")
    put("model", "shortest reconfiguration time tested", lambda: min(measured_times()) / tau(), "tau")
    put("model", "longest reconfiguration time tested", lambda: max(measured_times()) / tau(), "tau")
    put("model", "outside 10% and outside the resolution", lambda: len(outside_tolerance()), "times")
    put(
        "model",
        "outside 10% and outside the resolution, over-predicted",
        lambda: sum(error(r) > 0 for r in outside_tolerance()),
        "times",
    )
    put(
        "model",
        "outside 10% and outside the resolution, the longest",
        lambda: max(r.measured for r in outside_tolerance()) / tau(),
        "tau",
    )
    for label, paths in FAMILIES.items():
        put(
            "model",
            f"median error, {label}",
            lambda ps=paths: 100 * statistics.median(abs(error(r)) / r.measured for r in rows_of(ps)),
            "%",
        )
        put(
            "model",
            f"outside 10% and outside the resolution, {label}",
            lambda ps=paths: sum(r in outside_tolerance() for r in rows_of(ps)),
            "times",
        )
    put(
        "model",
        "CTE-T outside 10% and outside the resolution: the shortest dispatch",
        lambda: min(dispatch(r) for r in rows_of(("cte-t",)) if r in outside_tolerance()) / tau(),
        "tau",
    )
    put(
        "model",
        "CTE-T: the longest dispatch below that",
        lambda: (
            max(
                dispatch(r)
                for r in rows_of(("cte-t",))
                if dispatch(r) < min(dispatch(x) for x in rows_of(("cte-t",)) if x in outside_tolerance())
            )
            / tau()
        ),
        "tau",
    )
    for c in (4, 5, 6, 7):
        for path in ("cpr-g", "cpr-m1", f"cpr-m{c}"):
            put(
                "model",
                f"MatMul at {c} columns, {path.upper()}: predicted minus measured",
                lambda p=path, c=c: error(matmul_row(p, c)),
                "us",
            )
    put("model", "bias outside the patterns", lambda: 100 * statistics.mean(signed(r) for r in outside_patterns()), "%")
    put("model", "CPR-T to CPR-M8: reconfiguration times", lambda: len(rows_of(STEPS)), "times")
    put(
        "model",
        "CPR-T to CPR-M8: median time",
        lambda: statistics.median(r.measured for r in rows_of(STEPS)) / tau(),
        "tau",
    )
    put(
        "model",
        "CPR-T to CPR-M8: within their design's resolution",
        lambda: sum(
            abs(error(r)) <= resolution("MatMul" if r.experiment == "matmul/columns" else "Micro")
            for r in rows_of(STEPS)
        ),
        "times",
    )


def constants_section():
    # d_k at the farthest core tile, column 7 and row 5: col c + row (r - 2) + x c (r - 2)
    c, r = model.ARRAY_COLUMNS - 1, model.CORE_ROWS - 1
    for sym, f in (
        ("kappa_M", lambda k: k["cmd"]["MW"]),
        ("kappa_B", lambda k: k["cmd"]["BW"]),
        ("kappa_v", lambda k: k["cword"]),
        ("kappa_P", lambda k: k["cmd"]["PATCH"]),
        ("d_k (largest)", lambda k: max(d["col"] * c + d["row"] * r + d["x"] * (c * r) for d in k["dist"].values())),
        ("d_k at column 7, row 2 (largest)", lambda k: max(d["col"] * c for d in k["dist"].values())),
        ("d_k at column 0, row 5 (largest)", lambda k: max(d["row"] * r for d in k["dist"].values())),
        ("kappa_a", lambda k: k["wait"]),
        ("alpha", lambda k: k["R"]),
        ("beta", lambda k: k["stream"]),
        ("lambda_B", lambda k: k["lrec"]["data"]),
        ("lambda_R", lambda k: k["lrec"]["write"]),
        ("lambda_M", lambda k: k["lrec"]["masked"]),
        ("lambda_N", lambda k: k["lrec"]["nop"]),
        ("lambda_v", lambda k: k["lword"]),
        ("epsilon", lambda k: k["entry"]),
        ("delta", lambda k: k["delta"]),
        ("L_W (W = 1..8), smallest", lambda k: min(k["load"].values())),
        ("L_W (W = 1..8), largest", lambda k: max(k["load"].values())),
        ("phi_h, smallest", lambda k: min(k["full_array"].values())),
        ("phi_h, largest", lambda k: max(k["full_array"].values())),
    ):
        put("constants", sym, lambda f=f: f(inputs.constants()) / kappa_r(), "kappa_R")
    put("constants", "a skipped image load", lambda: value("microbench/skip", "later_skip") / kappa_r(), "kappa_R")
    put(
        "constants",
        "a word multicast within one column against unicast, the farthest from 1 at 1-8 columns",
        lambda: max(
            (
                value("microbench/stream", f"word_c_w{w}") / value("microbench/stream", f"word_u_w{w}")
                for w in range(1, model.ARRAY_COLUMNS + 1)
            ),
            key=lambda x: abs(x - 1),
        ),
        "x",
    )
    put(
        "constants",
        "a word multicast across columns against unicast, the most at 2-8 columns",
        lambda: max(
            value("microbench/stream", f"word_s_w{w}") / value("microbench/stream", f"word_u_w{w}")
            for w in range(2, model.ARRAY_COLUMNS + 1)
        ),
        "x",
    )


def main():
    data, derived = sys.argv[1:]
    inputs.set_folders(data, derived)
    setup()
    paths()
    ablation()
    table_counts()
    payload_section()
    put("overlay", "rule slots, the most in any build", overlay, "slots")
    put("overlay", f"rule slots, share of {RULE_SLOTS:,}", lambda: 100 * overlay() / RULE_SLOTS, "%")
    model_section()
    constants_section()
    levels_section()
    with open(f"{derived}/results.txt", "w") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
