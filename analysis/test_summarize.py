"""Offline tests of summarize.py: levels, differences, ratios and slopes with their order-statistic intervals, and
the runs and invocations it excludes."""

import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import summarize

RAW_HEADER = ["run_id", "invocation", "label", "pass", "step", "stream", "us", "completed", "checked", "ok", "cfgs"]


def write_run(path, rows):
    os.makedirs(path)
    with gzip.open(f"{path}/raw.csv.gz", "wt", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(RAW_HEADER)
        w.writerows(rows)


def summarize_lines(run, lines):
    samples, counts, excluded = summarize.read_runs([run])
    contrasts = [summarize.parse_contrast(line.split(), "t") for line in lines]
    return {r["name"]: r for r in summarize.summarize(samples, counts, contrasts)}, excluded


class SummarizeTest(unittest.TestCase):
    def rows(self, n_rep=20, plant_parity=False, run_id="r1", shift=0):
        """Two arms, one invocation each per rep, 10 dispatches each. a: full (100 + rep, +150 on the first three, which
        leaves each invocation's median unchanged) and nop (60 + rep); b: run 80 + rep, plus a mismatch and a warm-up row."""
        out = []
        for rep in range(1, n_rep + 1):
            for label, inv in (("a", 2 * rep - 1), ("b", 2 * rep)):
                for i in range(10):
                    cfg = 1 + i % 2
                    if plant_parity and label == "b" and rep == 3 and i == 5:
                        cfg = 1  # repeats the previous configuration's parity
                    if label == "a":
                        streams = (("full", 100 + rep + (150 if i < 3 else 0), str(cfg)), ("nop", 60 + rep, ""))
                    else:
                        streams = (("run", 80 + rep, str(cfg)),)
                    for stream, us, cfgs in streams:
                        out.append([run_id, inv, label, 0, i, stream, us + shift, 1, 1, 1, cfgs])
                if label == "b":
                    out.append([run_id, inv, label, 0, 99, "run", 5, 1, 1, 0, ""])
                    out.append([run_id, inv, label, -2, 0, "run", 999, 1, 1, 1, ""])
        return out

    def test_invalid_run_skipped(self):
        """A run with an INVALID file is skipped: its samples never reach a level."""
        with tempfile.TemporaryDirectory() as tmp:
            write_run(f"{tmp}/good", self.rows())
            write_run(f"{tmp}/bad", self.rows(shift=1000))
            Path(f"{tmp}/bad/INVALID").write_text("TDR on cpr-run-only\n")
            out = f"{tmp}/summary.csv"
            r = subprocess.run(
                [sys.executable, summarize.__file__, f"{tmp}/good", f"{tmp}/bad", "--out", out],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("skipped invalid run", r.stderr)
            levels = {x["name"]: x for x in csv.DictReader(Path(out).read_text().splitlines())}
            self.assertEqual(levels["b"]["processes"], "20")
            self.assertLess(float(levels["b"]["value"]), 200)
            self.assertEqual(
                json.loads(Path(f"{tmp}/summary.json").read_text())["excluded_runs"][0]["reason"], "TDR on cpr-run-only"
            )

    def test_order_statistic_ranks(self):
        self.assertEqual(summarize.ranks(20), (5, 16))
        self.assertAlmostEqual(summarize.coverage(20, 5, 16), 0.9882, places=4)
        self.assertIsNone(summarize.ranks(6))

    def test_levels_differences_ratios_slopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(f"{tmp}/r", self.rows())
            rows, excluded = summarize_lines(
                f"{tmp}/r",
                [
                    "d a:full b",  # 20 - each invocation's median is 100 + rep vs 80 + rep
                    "r = a:full - a:nop - b",  # 110.5 - 70.5 - 90.5
                    "ratio q a:full b",
                    "ratio qr d r",  # both intervals exclude 0
                    "z = b - b",  # interval [85 - 96, 96 - 85] straddles 0
                    "ratio qz d z",  # so the ratio has no interval
                    "slope sl 0=b 4=a:full",
                ],
            )
            self.assertEqual(excluded, {})
            levels = rows["a:full"]
            self.assertEqual(levels["processes"], 20)
            self.assertAlmostEqual(levels["value"], 110.5)  # median of 101..120
            self.assertEqual((levels["lo"], levels["hi"]), (105, 116))  # the 5th and 16th smallest
            self.assertEqual(rows["b"]["mismatch"], 20)
            self.assertAlmostEqual(rows["b"]["value"], 90.5)
            d = rows["d"]
            self.assertAlmostEqual(d["value"], 20.0)
            self.assertEqual((d["lo"], d["hi"]), (105 - 96, 116 - 85))
            self.assertAlmostEqual(d["miss"], 2 * (1 - summarize.coverage(20, 5, 16)))
            self.assertAlmostEqual(rows["r"]["value"], -50.5)
            self.assertEqual((rows["r"]["lo"], rows["r"]["hi"]), (105 - 76 - 96, 116 - 65 - 85))
            self.assertAlmostEqual(rows["q"]["value"], 110.5 / 90.5)
            self.assertEqual((rows["q"]["lo"], rows["q"]["hi"]), (105 / 96, 116 / 85))
            self.assertEqual((rows["qr"]["lo"], rows["qr"]["hi"]), (31 / -34, 9 / -67))
            self.assertEqual((rows["qz"]["value"], rows["qz"]["lo"]), (None, None))
            self.assertAlmostEqual(rows["sl"]["value"], 5.0)
            self.assertAlmostEqual(rows["sl"]["intercept"], 90.5)

    def test_runs_pooled(self):
        """Two runs' invocations pool into one level: a:full's invocation medians are 101-120 and 111-130."""
        with tempfile.TemporaryDirectory() as tmp:
            write_run(f"{tmp}/r1", self.rows())
            write_run(f"{tmp}/r2", self.rows(run_id="r2", shift=10))
            rows = {r["name"]: r for r in summarize.summarize(*summarize.read_runs([f"{tmp}/r1", f"{tmp}/r2"])[:2], [])}
            self.assertEqual((rows["a:full"]["processes"], rows["a:full"]["value"]), (40, 115.5))

    def test_parity_violation_excludes_its_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(f"{tmp}/r", self.rows(plant_parity=True))
            rows, excluded = summarize_lines(f"{tmp}/r", [])
            self.assertEqual(list(excluded), ["r1/6"])
            self.assertEqual(rows["b"]["processes"], 19)
            self.assertEqual(rows["b"]["excluded"], 11)


if __name__ == "__main__":
    unittest.main()
