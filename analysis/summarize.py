#!/usr/bin/env python3
"""Summarize the runs of one experiment: a level per key, and the contrasts between levels.

  summarize.py <run-dir> [...] --out summary.csv [--contrasts F]

Writes summary.csv and summary.json (runs used, runs skipped as INVALID, invocations excluded).

- Samples are timed dispatches (pass >= 0) that completed and passed their output check. No sample is dropped for
  its time. Invocations that break the reset-parity alternation are excluded.
- Keys: an arm's own stream ("run") is its label; any other stream is "<label>:<stream>".
- A level is the median of the per-invocation medians, with the order-statistic interval of Hoefler and Belli (SC'15).
  n = 20 gives the 5th and 16th smallest, coverage 98.8%; n < 8 gives no interval.

contrasts.txt, one per line (a key may name an earlier contrast):
  name a b                  a - b
  name = <expr>             a linear combination, e.g. `R = cte - cte-run-only`
  ratio name a b            a / b
  slope name x1=a x2=b ...  least-squares line through the levels: slope, intercept, largest residual
A combination's interval combines its terms' interval ends (union bound); a ratio needs a denominator interval that
excludes 0.
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

import inputs
from inputs import ROOT

Z = 1.96


def ranks(n):
    """1-based ranks (r, s) of the order-statistic interval of the median of n values, or None when n is too small."""
    r = math.floor((n - Z * math.sqrt(n)) / 2)
    s = math.ceil(1 + (n + Z * math.sqrt(n)) / 2)
    return (r, s) if r >= 1 and s <= n else None


def coverage(n, r, s):
    """P(x_(r) <= true median <= x_(s)) for n samples of a continuous distribution."""
    return sum(math.comb(n, k) for k in range(r, s)) / 2**n


def invocation_key(row):
    return (row["run_id"], row["invocation"])


def parity(rows):
    """Invocations whose configurations (the cfgs column in dispatch order, warm-up included) repeat a configuration
    or a parity between consecutive configurations: {invocation key: first violation}. An invocation that
    applies one configuration only (a NUM = 1 design) is not checked."""
    applied, last_config, bad = {}, {}, {}
    for r in rows:
        if r["cfgs"]:
            applied.setdefault(invocation_key(r), set()).add(r["cfgs"])
    for r in rows:
        key = invocation_key(r)
        if not r["cfgs"] or len(applied.get(key, ())) < 2:
            continue
        c = int(r["cfgs"])
        if key in last_config and key not in bad and c % 2 == last_config[key] % 2:
            bad[key] = f"config {c} after {last_config[key]} (pass {r['pass']}, step {r['step']})"
        last_config[key] = c
    return bad


def key_of(row):
    return row["label"] if row["stream"] == "run" else f"{row['label']}:{row['stream']}"


def open_raw(run_dir):
    return gzip.open(f"{run_dir}/raw.csv.gz", "rt", newline="")


def read_runs(run_dirs):
    """(samples {key: {invocation: [us]}}, counts {key: {...}}, excluded {run/invocation: why})"""
    samples, counts, excluded = {}, {}, {}
    for run_dir in run_dirs:
        with open_raw(run_dir) as f:
            rows = list(csv.DictReader(f))
        bad = parity(rows)
        excluded.update({f"{run_id}/{invocation}": why for (run_id, invocation), why in bad.items()})
        for r in rows:
            if int(r["pass"]) < 0:
                continue
            key = key_of(r)
            c = counts.setdefault(key, {"dispatches": 0, "mismatch": 0, "timeout": 0, "excluded": 0})
            c["dispatches"] += 1
            if invocation_key(r) in bad:
                c["excluded"] += 1
            elif r["completed"] != "1":
                c["timeout"] += 1
            elif r["checked"] == "1" and r["ok"] != "1":
                c["mismatch"] += 1
            else:
                samples.setdefault(key, {}).setdefault(invocation_key(r), []).append(float(r["us"]))
    return samples, counts, excluded


def level(per_invocation):
    """{value, lo, hi, miss, processes} of a key, where processes counts invocations: the median of the
    per-invocation medians and its order-statistic interval (miss = 1 - coverage; lo/hi None without an interval)."""
    medians = sorted(statistics.median(v) for v in per_invocation.values())
    out = {"value": statistics.median(medians), "lo": None, "hi": None, "miss": None, "processes": len(medians)}
    interval = ranks(len(medians))
    if interval:
        r, s = interval
        out.update(lo=medians[r - 1], hi=medians[s - 1], miss=1 - coverage(len(medians), r, s))
    return out


def combine(terms, estimates):
    """A linear combination [(w, key)] of estimates -> {value, lo, hi, miss} (interval by the union bound)."""
    out = {"value": sum(w * estimates[k]["value"] for w, k in terms)}
    if all(estimates[k]["lo"] is not None for _, k in terms):
        out["lo"] = sum(w * estimates[k]["lo" if w > 0 else "hi"] for w, k in terms)
        out["hi"] = sum(w * estimates[k]["hi" if w > 0 else "lo"] for w, k in terms)
        out["miss"] = sum(estimates[k]["miss"] for _, k in terms)
    else:
        out.update(lo=None, hi=None, miss=None)
    return out


def ratio(a, b):
    out = {"value": a["value"] / b["value"] if b["value"] else None, "lo": None, "hi": None, "miss": None}
    if a["lo"] is not None and b["lo"] is not None and (b["lo"] > 0 or b["hi"] < 0):
        q = [x / y for x in (a["lo"], a["hi"]) for y in (b["lo"], b["hi"])]
        out.update(lo=min(q), hi=max(q), miss=a["miss"] + b["miss"])
    return out


def summarize(samples, counts, contrasts):
    rows, estimates = [], {}
    for key in sorted(set(samples) | set(counts)):
        row = {"kind": "level", "name": key, "a": key}
        row.update(counts.get(key, {}))
        if key in samples:
            estimates[key] = level(samples[key])
            row.update(estimates[key])
        rows.append(row)
    for contrast in contrasts:
        rows.append(contrast_row(contrast, estimates))
    return rows


def contrast_row(contrast, estimates):
    kind, name, spec = contrast
    keys = list(spec) if kind == "ratio" else [k for _, k in spec]
    missing = [k for k in keys if k not in estimates]
    if missing:
        raise SystemExit(f"contrast {name}: no samples for {missing} (known keys: {sorted(estimates)[:12]}...)")
    row = {"kind": kind, "name": name}
    if kind == "contrast":
        row["a"] = " ".join(f"{w:+g}*{k}" for w, k in spec)
        estimates[name] = combine(spec, estimates)
        row.update(estimates[name])
    elif kind == "ratio":
        row["a"] = f"{spec[0]} / {spec[1]}"
        estimates[name] = ratio(estimates[spec[0]], estimates[spec[1]])
        row.update(estimates[name])
    else:
        xs, ys = [x for x, _ in spec], [estimates[k]["value"] for _, k in spec]
        slope, intercept = statistics.linear_regression(xs, ys)
        residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys, strict=True)]
        row.update(
            a=" ".join(f"{x:g}={k}" for x, k in spec),
            value=slope,
            intercept=intercept,
            max_residual=max(map(abs, residuals)),
        )
    return row


TERM_PATTERN = re.compile(r"\s*([+-])?\s*(?:(\d+(?:\.\d+)?)\s*\*\s*)?([\w.:#/-]+)")


def parse_terms(text, where):
    terms, pos = [], 0
    while pos < len(text):
        m = TERM_PATTERN.match(text, pos)
        if not m or m.end() == pos or (terms and not m.group(1)):
            raise SystemExit(f"{where}: cannot parse {text[pos:]!r}")
        terms.append((float(m.group(2) or 1) * (-1 if m.group(1) == "-" else 1), m.group(3)))
        pos = m.end()
        while pos < len(text) and text[pos] == " ":
            pos += 1
    return terms


def parse_contrast(tokens, where):
    """A contrasts.txt line (split on whitespace) -> (kind, name, spec)."""
    if tokens[0] == "slope":
        points = []
        for t in tokens[2:]:
            x, sep, k = t.partition("=")
            if not sep:
                raise SystemExit(f"{where}: slope point {t!r} is not x=key")
            points.append((float(x), k))
        if len(points) < 2:
            raise SystemExit(f"{where}: a slope needs >= 2 points")
        return ("slope", tokens[1], points)
    if tokens[0] == "ratio":
        if len(tokens) != 4:
            raise SystemExit(f"{where}: expected `ratio name a b`")
        return ("ratio", tokens[1], (tokens[2], tokens[3]))
    if len(tokens) == 3 and tokens[1] != "=":
        text = f"{tokens[1]} - {tokens[2]}"
    elif len(tokens) >= 3 and tokens[1] == "=":
        text = " ".join(tokens[2:])
    else:
        raise SystemExit(f"{where}: expected `name a b`, `name = <expr>`, `ratio name a b` or `slope name x=key ...`")
    return ("contrast", tokens[0], parse_terms(text, where))


def read_contrasts(path):
    """Every contrast of a contrasts.txt file, in order: [(kind, name, spec)]."""
    contrasts = []
    for line in Path(path).read_text().splitlines():
        tokens = line.split()
        if tokens:
            contrasts.append(parse_contrast(tokens, path))
    return contrasts


COLUMNS = [
    "kind",
    "name",
    "a",
    "processes",
    "dispatches",
    "mismatch",
    "timeout",
    "excluded",
    "value",
    "lo",
    "hi",
    "coverage",
    "intercept",
    "max_residual",
]


def cell(row, column):
    if column == "coverage":
        return "" if row.get("miss") is None else 1 - row["miss"]
    v = row.get(column, "")
    return "" if v is None else v


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--contrasts")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs, skipped = [], []
    for run_dir in args.runs:
        if (reason := inputs.invalid_reason(run_dir)) is not None:
            skipped.append({"run": os.path.relpath(run_dir, ROOT), "reason": reason})
            print(f"skipped invalid run {run_dir}: {reason}", file=sys.stderr)
        else:
            runs.append(run_dir)
    if not runs:
        raise SystemExit("every run is marked INVALID")
    contrasts = read_contrasts(args.contrasts) if args.contrasts else []
    samples, counts, excluded = read_runs(runs)
    rows = summarize(samples, counts, contrasts)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([cell(row, column) for column in COLUMNS])
    Path(os.path.splitext(args.out)[0] + ".json").write_text(
        json.dumps(
            {
                "runs": [os.path.relpath(d, ROOT) for d in runs],
                "excluded_runs": skipped,
                "excluded_invocations": excluded,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
