#!/usr/bin/env python3
"""Run the experiments and derive the results.

reproduce.py check [--offline]                      setup and tests, then a quick run of micro/full-array on the NPU
reproduce.py experiment <group>/<name>|all [--clean]  build and run
reproduce.py derive [--data reference] [-j J]       out/ (or reference/) -> out/derived/
reproduce.py compare                                out/derived/ vs reference/derived/
reproduce.py correctness [--device] [--hang]        correctness tests
"""

import argparse
import concurrent.futures
import csv
import importlib.util
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
OUT = ROOT / "out"
BUILD = ROOT / "build"
DERIVED = OUT / "derived"
PYTHON = sys.executable
QUICK_CHECK = "micro/full-array"
COMPILE_TIME = ("micro/full-array", "matmul/columns", "llama/paths")  # `all` builds these clean, timing the compiler


def text(cmd):
    return " ".join(str(c) for c in cmd)


def sh(*cmd):
    print("+", text(cmd), flush=True)
    if subprocess.run([str(c) for c in cmd], cwd=ROOT, check=False).returncode:
        sys.exit(f"failed: {text(cmd)}")


def experiments():
    return sorted(str(p.relative_to(ROOT / "experiments")) for p in (ROOT / "experiments").glob("*/*") if p.is_dir())


def runs(data, exp):
    return sorted(p for p in (data / exp).glob("*/") if (p / "raw.csv.gz").exists())


def summarize_cmd(exp, run_dirs, out):
    contrasts = ROOT / "experiments" / exp / "contrasts.txt"
    return [
        PYTHON,
        "analysis/summarize.py",
        *run_dirs,
        "--out",
        out,
        *(["--contrasts", contrasts] if contrasts.exists() else []),
    ]


def sh_parallel(cmds, jobs):
    """sh each command, up to jobs at once; their output is printed in order."""

    def run(cmd):
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True, check=False)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for cmd, r in zip(cmds, pool.map(run, cmds)):
            print("+", text(cmd), flush=True)
            print(r.stdout + r.stderr, end="", flush=True)
            if r.returncode:
                sys.exit(f"failed: {text(cmd)}")


SUMMARY_UNITS = {"level": "µs", "contrast": "µs", "ratio": "x", "slope": "µs per item"}


def read_summary(path):
    """{name (unit): row}; an empty value reads as ''."""
    with open(path) as f:
        return {f"{r['name']} ({SUMMARY_UNITS[r['kind']]})": r for r in csv.DictReader(f)}


def values(reference, out, name):
    """A row's value in reference and in out, '' where it has none."""
    return reference.get(name, {}).get("value", ""), out.get(name, {}).get("value", "")


def number(value):
    try:
        return float(value)
    except ValueError:
        return None


def decimals(*values):
    """Decimals that show the largest value to 4 significant digits, at most 3; none for whole numbers."""
    if all(v == int(v) for v in values):
        return 0
    largest = max(abs(v) for v in values)
    return min(3, max(0, 3 - math.floor(math.log10(largest))))


def print_table(rows, right=True):
    """Print rows of strings in columns: the first left-aligned, the rest right-aligned unless not right."""
    widths = [max(len(c) for c in column) for column in zip(*rows)]
    for row in rows:
        cells = [c.rjust(w) if i and right else c.ljust(w) for i, (c, w) in enumerate(zip(row, widths))]
        print("   ".join(cells).rstrip())


def side_by_side(reference, out):
    """Print reference and out in columns, with the change and the relative change; every number in a column has
    the same decimals. Text values (outcomes) follow in a table of their own."""
    numbers, outcomes = [], [["outcome", "reference", "out"]]
    for name in list(reference) + [n for n in out if n not in reference]:
        r, o = values(reference, out, name)
        if (r and number(r) is None) or (o and number(o) is None):
            outcomes.append([name, r, o])
        else:
            numbers.append((name, number(r), number(o)))
    d = max((decimals(*(v for v in (rv, ov) if v is not None)) for _, rv, ov in numbers if rv or ov), default=0)
    rows = [["name", "reference", "out", "change", "relative"]]
    for name, rv, ov in numbers:
        both = rv is not None and ov is not None
        rows.append(
            [
                name,
                "" if rv is None else f"{rv:.{d}f}",
                "" if ov is None else f"{ov:.{d}f}",
                f"{ov - rv:+.{d}f}" if both else "",
                f"{100 * (ov - rv) / abs(rv):+.1f}%" if both and rv else "",
            ]
        )
    print_table(rows)
    if len(outcomes) > 1:
        print()
        print_table(outcomes, right=False)


def overview(reference, out):
    """{column: count} of the names in reference and out: within 10% (or the same text) or not, a row on one side
    only counting as not, and the median relative change."""
    close = far = 0
    changes = []
    for name in set(reference) | set(out):
        r, o = values(reference, out, name)
        rv, ov = number(r), number(o)
        if rv is not None and ov is not None:
            changes.append(0 if ov == rv else abs(ov - rv) / abs(rv) if rv else math.inf)
            same = changes[-1] <= 0.10
        else:
            same = r == o
        close, far = (close + 1, far) if same else (close, far + 1)
    return {
        "rows": str(close + far),
        "<=10%": str(close),
        ">10%": str(far),
        "median": f"{100 * statistics.median(changes):.1f}%" if changes else "",
    }


def within_noise(reference, out):
    """The rows whose confidence intervals in reference and out overlap, of the rows with one in both."""
    both = [(reference[n], out[n]) for n in reference if n in out and reference[n]["lo"] and out[n]["lo"]]
    overlap = sum(float(r["lo"]) <= float(o["hi"]) and float(o["lo"]) <= float(r["hi"]) for r, o in both)
    return f"{overlap}/{len(both)}"


def experiment(exp, clean):
    if not (ROOT / "experiments" / exp).is_dir():
        sys.exit(f"no experiment {exp}")
    if exp.startswith(("llama/", "model-test/llama")) and not (BUILD / "llama-dummy").exists():
        sys.exit("no Llama weights in build/llama-dummy: run scripts/setup.sh")
    sh(PYTHON, "harness/experiment.py", "build", exp, *(["--clean"] if clean else []))
    sh(PYTHON, "harness/events.py", exp)
    sh(PYTHON, "harness/experiment.py", "run", exp)


def check(offline):
    ok = True

    def need(what, good, hint):
        nonlocal ok
        print(f"  [{'ok' if good else 'MISSING'}] {what}" + ("" if good else f": {hint}"))
        ok &= bool(good)

    need("python 3.12", sys.version_info[:2] == (3, 12), "IRON needs python 3.12")
    setup = "run scripts/setup.sh once, then source scripts/env.sh"
    need("toolchain (aiecc on PATH)", shutil.which("aiecc"), setup)
    need("IRON and torch", all(importlib.util.find_spec(m) for m in ("iron", "torch")), setup)
    need("latex (figure labels)", shutil.which("latex"), "install TeX with libertine and newtxmath (README)")
    if not offline:
        need("XRT (xrt-smi)", shutil.which("xrt-smi"), "install XRT 2.25 (README)")
        need("NPU device node", Path("/dev/accel/accel0").exists(), "the amdxdna driver is not loaded")
        if ok and subprocess.run(["scripts/host-setup.sh", "--check"], cwd=ROOT, check=False).returncode:
            print("  [warn] host state: runs go ahead, but their times may shift (`sudo scripts/host-setup.sh`)")
    if not ok:
        sys.exit("check: fix the items above")
    sh("make", "-C", "harness", "test")
    sh(PYTHON, "analysis/test_model.py")
    sh(PYTHON, "analysis/test_summarize.py")
    sh(PYTHON, "analysis/test_fit.py", REF)
    if not offline:
        experiment(QUICK_CHECK, False)
        with tempfile.TemporaryDirectory() as tmp:
            sh(*summarize_cmd(QUICK_CHECK, runs(OUT, QUICK_CHECK), f"{tmp}/summary.csv"))
            out = read_summary(f"{tmp}/summary.csv")
        print(f"\n{QUICK_CHECK}: out vs reference")
        side_by_side(read_summary(REF / "derived" / "summaries" / QUICK_CHECK / "summary.csv"), out)


def derive(data, jobs):
    missing = [e for e in experiments() if not runs(data, e)]
    missing += [f"{e} (events)" for e in experiments() if not list((data / e).glob("events.json.gz"))]
    if missing:
        hint = "" if data == REF else ": run `reproduce.py experiment <name>`"
        sys.exit(f"derive: nothing in {data.name}/ for {', '.join(missing)}{hint}")
    if DERIVED.exists():
        shutil.rmtree(DERIVED)
    for exp in experiments():
        (DERIVED / "summaries" / exp).mkdir(parents=True)
    sh_parallel(
        [summarize_cmd(e, runs(data, e), DERIVED / "summaries" / e / "summary.csv") for e in experiments()], jobs
    )
    sh(PYTHON, "analysis/fit.py", data, DERIVED)
    sh(PYTHON, "analysis/predict.py", data, DERIVED)
    sh(PYTHON, "analysis/accuracy.py", data, DERIVED)
    sh(PYTHON, "analysis/results.py", data, DERIVED)
    sh(PYTHON, "analysis/figures.py", data, DERIVED)
    print(f"\n{DERIVED.relative_to(ROOT)}/: summaries/, model/, results.txt, figures/")


def read_results(path):
    """{topic | quantity (unit): {"topic": topic, "value": value}}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        topic, quantity, value, unit = (x.strip() for x in line.split("|"))
        out[f"{topic} | {quantity}" + (f" ({unit})" if unit else "")] = {"topic": topic, "value": value}
    return out


def compare():
    if not (DERIVED / "results.txt").exists():
        sys.exit("compare: no out/derived/results.txt: run `reproduce.py derive` first")
    reference, out = read_results(REF / "derived" / "results.txt"), read_results(DERIVED / "results.txt")
    print("results")
    side_by_side(reference, out)
    topics = list(dict.fromkeys(r["topic"] for r in [*reference.values(), *out.values()]))
    columns = ["rows", "<=10%", ">10%", "median"]
    results_overview = [["topic", *columns]]
    for topic in topics:
        counts = overview(*({n: r for n, r in d.items() if r["topic"] == topic} for d in (reference, out)))
        results_overview.append([topic, *(counts[c] for c in columns)])
    experiments_overview = [["experiment", *columns[:3], "within_noise", *columns[3:]]]
    for exp in experiments():
        path = Path("summaries") / exp / "summary.csv"
        ref_exp = read_summary(REF / "derived" / path)
        out_exp = read_summary(DERIVED / path) if (DERIVED / path).exists() else {}
        print(f"\n{exp}")
        side_by_side(ref_exp, out_exp)
        counts = overview(ref_exp, out_exp)
        counts["within_noise"] = within_noise(ref_exp, out_exp)
        experiments_overview.append([exp, *(counts[c] for c in experiments_overview[0][1:])])
    print("\noverview, by results topic and by experiment (README: Results)")
    print_table(results_overview)
    print()
    print_table(experiments_overview)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "experiment", "derive", "compare", "correctness"))
    parser.add_argument("name", nargs="?", help="experiment: <group>/<name>, or all")
    parser.add_argument("--offline", action="store_true", help="check: no device")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="experiment: rebuild from scratch and record compile times; all: also rerun finished experiments",
    )
    parser.add_argument("--data", choices=("reference", "out"), default="out", help="derive: the measurements to use")
    parser.add_argument(
        "-j",
        type=int,
        default=os.cpu_count(),
        help="derive: summarize up to J experiments at once (default: all cores)",
    )
    parser.add_argument("--device", action="store_true", help="correctness: the device tests that end in wrong output")
    parser.add_argument("--hang", action="store_true", help="correctness: the device tests whose dispatch hangs")
    args = parser.parse_args()
    if args.command == "check":
        check(args.offline)
    elif args.command == "experiment":
        if not args.name:
            parser.error("experiment needs <group>/<name> or all")
        if args.name == "all":
            order = [*COMPILE_TIME, *(e for e in experiments() if e not in COMPILE_TIME)]
            for k, exp in enumerate(order, 1):
                print(f"\n[{k}/{len(order)}] {exp}", flush=True)
                finished = any(not (r / "INVALID").exists() for r in runs(OUT, exp))
                if exp in COMPILE_TIME:
                    finished &= (OUT / exp / "compile_times.csv").exists()
                if finished and not args.clean:
                    print("finished earlier, skipped (--clean reruns it)")
                    continue
                experiment(exp, exp in COMPILE_TIME or args.clean)
        else:
            experiment(args.name, args.clean)
    elif args.command == "derive":
        derive(REF if args.data == "reference" else OUT, args.j)
    elif args.command == "compare":
        compare()
    else:
        sh(PYTHON, "correctness/run.py", *(["--device"] if args.device else []), *(["--hang"] if args.hang else []))


if __name__ == "__main__":
    main()
