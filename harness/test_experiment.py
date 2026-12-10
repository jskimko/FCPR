"""Offline tests of experiment.py. A fake runner stands in for make, the hosts and xrt-smi, and plants the failures a
run must catch."""

import csv
import datetime
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment


def at(second):
    """A run's start time; run ids have one-second resolution, so a second run in one test needs its own."""
    return datetime.datetime(2026, 1, 1, 0, 0, second, tzinfo=datetime.timezone.utc)


class Fake:
    """Runner: `make all` reports a stale build for the labels in `stale`; `make -n run` gives the design's run line;
    a host writes a per-dispatch file (with a timeout or a mismatch on request); xrt-smi reports `power_mode` and
    validate PASSED."""

    def __init__(self, power_mode="Performance", stale=(), timeout=(), mismatch=(), dirty=False):
        self.power_mode, self.stale, self.timeout, self.mismatch = power_mode, set(stale), set(timeout), set(mismatch)
        self.dirty = dirty
        self.hosts = []
        self.llama_stale = set()

    @staticmethod
    def llama_elfs(cwd):
        return [f"{cwd}/build_elf/m/fused_op.elf"]

    def __call__(self, cmd, cwd=None, env=None, stdout=None, stderr=None, capture_output=False, text=False):
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "make":
            label = next(c for c in cmd if c.startswith("BUILDDIR=")).rsplit("/", 1)[1]
            if cmd[-1] == "all":
                r.stdout = 'echo "==>  aiecc overlay"\n' if label in self.stale else ""
            elif cmd[-1] == "run":
                r.stdout = 'echo "==>  run"\ncd b && ./test.exe 8 --cols 2 --tag "_t"\n'
        elif cmd[0] == "git":
            r.stdout = "abc123\n" if "rev-parse" in cmd else (" M x\n" if self.dirty else "")
        elif cmd[0] == "xrt-smi":
            stdout.write(
                f"Power Mode : {self.power_mode}\n  Version : 2.25.0\n" if "examine" in cmd else "Validation PASSED\n"
            )
        elif "--build-only" in cmd:  # IRON's build: rebuilds what `llama_stale` names
            if os.path.basename(cwd) in self.llama_stale:
                for e in self.llama_elfs(cwd):
                    os.utime(e)
        else:  # a host invocation, under `taskset -c <cpu>`
            self.hosts.append((cwd, cmd, env))
            if "--raw" not in cmd:  # the Llama reference run
                return r
            label = os.path.basename(cwd)
            raw = cmd[cmd.index("--raw") + 1]
            timed_out, mismatched = label in self.timeout, label in self.mismatch
            with open(raw, "w") as f:
                f.write("pass,step,stream,us,completed,checked,ok,cfgs\n")
                for step in range(1, 5):
                    done = not (timed_out and step == 2)
                    f.write(f"0,{step},run,{100 + step},{int(done)},1,{int(not (mismatched and step == 3))},{step}\n")
                    if not done:
                        break
            stdout.write(
                f"RESULT dispatches=4 timeouts={int(timed_out)} mismatches={int(mismatched)} complete=1 error=0\n"
            )
            r.returncode = 1 if (timed_out or mismatched) else 0
        return r


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        for k, v in {
            "REPO": root,
            "BUILD": f"{root}/build",
            "OUT": f"{root}/out",
            "DESIGNS": f"{root}/designs",
            "INSTALLED_AIE_OPT": f"{root}/aie-opt",
        }.items():
            setattr(experiment, k, v)
        Path(experiment.INSTALLED_AIE_OPT).touch()
        time.sleep(0.01)
        os.makedirs(f"{root}/build/harness")
        Path(f"{root}/build/harness/micro.exe").write_text("host")
        self.exp = f"{root}/experiments/g/e"
        os.makedirs(self.exp)
        self.conf("cpu = 5")
        Path(f"{self.exp}/arms.txt").write_text(
            "cte 18-reconfig-scaling COLS=2 METHOD=fused_bw path=CTE k=1\n"
            "cpr 18-reconfig-scaling COLS=2 METHOD=ctrlpkt path=CPR k=1\n"
        )
        for label in ("cte", "cpr"):
            d = f"{root}/build/designs/18-reconfig-scaling/{label}"
            os.makedirs(d)
            Path(f"{d}/overlay_8_t.elf").touch()

    def tearDown(self):
        self.tmp.cleanup()

    def conf(self, extra):
        Path(f"{self.exp}/experiment.conf").write_text(f"reps = 3\nseed = 5\n{extra}\n")

    def run_one(self, fake, now=None):
        rc = experiment.run(self.exp, runner=fake, now=now)
        res = f"{experiment.OUT}/g/e"
        run_dir = f"{res}/{max(os.listdir(res))}"
        return rc, run_dir, json.loads(Path(f"{run_dir}/manifest.json").read_text())

    def test_complete_run(self):
        fake = Fake()
        rc, d, manifest = self.run_one(fake)
        self.assertEqual(
            (rc, manifest["status"], manifest["power_mode"], manifest["versions"]["xrt"]),
            (0, "done", "performance", "2.25.0"),
        )
        self.assertTrue(manifest["validate_post"])
        self.assertFalse(os.path.exists(f"{d}/INVALID"))
        with gzip.open(f"{d}/raw.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3 * 2 * 4)
        self.assertEqual(
            list(rows[0]), experiment.RAW_COLS + ["pass", "step", "stream", "us", "completed", "checked", "ok", "cfgs"]
        )
        self.assertEqual(os.listdir(f"{d}/logs").count("raw.part.csv"), 0)
        _, cmd, _ = fake.hosts[0]
        self.assertEqual(cmd[4:9], ["8", "--cols", "2", "--tag", "_t"])  # the design's run arguments
        # arm order is shuffled per repetition, reproducibly from the seed
        orders = [[os.path.basename(c) for c, _, _ in fake.hosts[i : i + 2]] for i in (0, 2, 4)]
        self.assertGreater(len({tuple(o) for o in orders}), 1)
        fake2 = Fake()
        self.run_one(fake2, now=at(1))
        self.assertEqual(
            [os.path.basename(c) for c, _, _ in fake2.hosts], [os.path.basename(c) for c, _, _ in fake.hosts]
        )

    def test_finished_run_replaces_earlier_runs(self):
        self.run_one(Fake(), now=at(1))
        _, d, _ = self.run_one(Fake(), now=at(2))
        self.assertEqual(os.listdir(f"{experiment.OUT}/g/e"), [os.path.basename(d)])

    def test_mismatch_stops(self):
        rc, d, _ = self.run_one(Fake(mismatch={"cte"}))
        self.assertEqual(rc, 1)
        self.assertIn("stopped at rep=1 cte", Path(f"{d}/INVALID").read_text())
        with gzip.open(f"{d}/raw.csv.gz", "rt") as f:
            bad = [r for r in csv.DictReader(f) if r["ok"] == "0"]
        self.assertEqual((len(bad), {r["label"] for r in bad}), (1, {"cte"}))

    def test_timeout_stops(self):
        rc, d, manifest = self.run_one(Fake(timeout={"cpr"}))
        self.assertEqual(rc, 1)
        self.assertIn("stopped at rep=1 cpr", manifest["status"])
        self.assertIn("stopped at rep=1 cpr", Path(f"{d}/INVALID").read_text())
        self.assertNotIn("validate_post", manifest)

    def test_stale_build_refused(self):
        with self.assertRaises(SystemExit) as e:
            experiment.run(self.exp, runner=Fake(stale={"cpr"}))
        self.assertIn("cpr: build not current", str(e.exception))

    def test_elf_older_than_install_refused(self):
        time.sleep(0.01)
        os.utime(experiment.INSTALLED_AIE_OPT)
        with self.assertRaises(SystemExit) as e:
            experiment.run(self.exp, runner=Fake())
        self.assertIn("build not current", str(e.exception))

    def test_interrupted_run_stays_invalid(self):
        class Interrupted(Fake):
            def __call__(self, cmd, **kwargs):
                if "--raw" in cmd:
                    raise KeyboardInterrupt
                return super().__call__(cmd, **kwargs)

        with self.assertRaises(KeyboardInterrupt):
            experiment.run(self.exp, runner=Interrupted())
        (run_id,) = os.listdir(f"{experiment.OUT}/g/e")
        self.assertEqual(Path(f"{experiment.OUT}/g/e/{run_id}/INVALID").read_text(), "interrupted\n")

    def test_dirty_tree_recorded(self):
        rc, _, manifest = self.run_one(Fake(dirty=True))
        self.assertEqual(rc, 0)
        self.assertTrue(manifest["git"]["repo"]["dirty"])

    def test_cpu_pin(self):
        self.conf("cpu = 2")
        fake = Fake()
        _, _, manifest = self.run_one(fake)
        self.assertEqual({tuple(c[:3]) for _, c, _ in fake.hosts}, {("taskset", "-c", "2")})
        self.assertEqual(manifest["conf"]["cpu"], "2")
        self.conf("")
        with self.assertRaises(SystemExit):
            experiment.run(self.exp, runner=Fake())
        self.conf("cpu = 0-7")
        with self.assertRaises(SystemExit):
            experiment.run(self.exp, runner=Fake())

    def llama_arms(self, text):
        Path(f"{self.exp}/arms.txt").write_text(text)
        for label in ("cte", "cpr-g"):
            d = f"{experiment.BUILD}/designs/llama/{label}"
            os.makedirs(f"{d}/build_elf/m", exist_ok=True)
            time.sleep(0.01)
            Path(Fake.llama_elfs(d)[0]).touch()

    def test_llama_arm(self):
        """Llama runs record IRON's static path's logits once, check every invocation against them and delete them;
        an arm's environment reaches its host; a build IRON had to redo is refused as stale."""
        self.llama_arms(
            "cte llama METHOD=none PROMPT_LEN=8 NUM_TOKENS=2 WARMUP=1 path=CTE\n"
            "cpr-g llama METHOD=ctrlpkt_parallel PROMPT_LEN=8 NUM_TOKENS=2 WARMUP=1 PARTS=1 path=CPR-G "
            "env=IRON_CTRLPKT_INIT_ONCE=1,X=--y\n"
        )
        fake = Fake()
        rc, _, _ = self.run_one(fake)
        self.assertEqual(rc, 0)
        cwd, ref, _ = fake.hosts[0]
        self.assertEqual((os.path.basename(cwd), ref[3:5]), ("cte", [sys.executable, experiment.LLAMA_HOST]))
        logits = ref[ref.index("--logits") + 1]
        self.assertTrue(all(c[c.index("--reference") + 1] == logits for _, c, _ in fake.hosts[1:]))
        self.assertFalse(os.path.exists(logits))
        cmd, env = next((c, e) for cwd, c, e in fake.hosts[1:] if cwd.endswith("/cpr-g"))
        self.assertEqual(cmd[cmd.index("--method") + 1], "ctrlpkt_parallel")
        self.assertIn("--parts", cmd)
        self.assertEqual((env["IRON_CTRLPKT_INIT_ONCE"], env["X"]), ("1", "--y"))
        fake = Fake()
        fake.llama_stale = {"cpr-g"}
        with self.assertRaises(SystemExit) as e:
            experiment.run(self.exp, runner=fake)
        self.assertIn("build not current", str(e.exception))
        self.llama_arms("cpr-g llama METHOD=ctrlpkt_parallel PROMPT_LEN=8 NUM_TOKENS=2 WARMUP=1 path=CPR-G\n")
        with self.assertRaises(SystemExit) as e:
            experiment.run(self.exp, runner=Fake())
        self.assertIn("METHOD=none", str(e.exception))

    def test_clean_build_records_compile_time(self):
        """A clean build writes compile_times.csv (compile_s: the reconfigured program's aiecc invocation, not
        fused_scratch.elf nor Llama's prefill); a build that is not clean leaves it alone."""
        Path(f"{self.exp}/arms.txt").write_text(
            "cte 18-reconfig-scaling COLS=2 METHOD=fused_bw\nl llama METHOD=m PROMPT_LEN=8 NUM_TOKENS=2 WARMUP=1\n"
        )

        def runner(cmd, env=None, **k):
            if cmd[:2] != ["make", "-C"]:
                self.assertEqual(
                    (env["PATH"].split(":")[0], env["AIECC_PATH"]), (experiment.TIMER, f"{experiment.TIMER}/aiecc")
                )
            if cmd[-1] == "all" or "--build-only" in cmd:
                runs = (
                    (("prefill/build_elf_p", 10, 12), ("x/build_elf/decode.mlir", 20, 23.5))
                    if "--build-only" in cmd
                    else (("--full-elf-name=fused_scratch.elf", 10, 15), ("--full-elf-name=overlay.elf", 15, 19.25))
                )
                with open(env["AIECC_TIMING_LOG"], "a") as f:
                    f.writelines(f"{t0} {t1} 0 /b :: {a}\n" for a, t0, t1 in runs)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        self.assertEqual(experiment.build(self.exp, runner=runner, clean=True), 0)
        self.assertEqual(experiment.build(self.exp, runner=runner), 0)
        rows = list(csv.DictReader(Path(f"{experiment.OUT}/g/e/compile_times.csv").read_text().splitlines()))
        self.assertEqual(
            [(r["arm"], r["ok"], r["compile_s"], r["aiecc_n"]) for r in rows],
            [("cte", "1", "4.250", "2"), ("l", "1", "3.500", "2")],
        )
        d = f"{experiment.BUILD}/designs/18-reconfig-scaling/cte"
        self.assertTrue(os.path.exists(f"{d}/aiecc_times.txt") and not os.path.exists(f"{d}/aiecc_times.txt.new"))


if __name__ == "__main__":
    unittest.main()
