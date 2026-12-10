#!/usr/bin/env python3
"""Build and run one experiment, experiments/<group>/<name>/.

  experiment.py build <group>/<name> [--clean]   build every arm; --clean starts over and writes compile_times.csv,
                                                 and an arm whose ELFs are older than the mlir-aie install starts over
  experiment.py run <group>/<name>               out/<group>/<name>/<run-id>/: raw.csv.gz, manifest.json, logs/

experiment.conf:
  reps = <n>    each repetition runs every arm once, in shuffled order
  seed = <n>    seeds the arm order and each invocation's configuration order
  cpu = <n>     the CPU the hosts are pinned to

arms.txt, one line per arm: `<label> <design> [key=value ...]`
- <design>: a directory under submodules/mlir-aie/programming_examples/reconfiguration, or `llama`
- UPPERCASE keys: make variables (llama needs METHOD, PROMPT_LEN, NUM_TOKENS and WARMUP)
- build=<name>: build into <name> instead of <label>, so arms can share a build
- compose=o/e: also build composed entries (compose.py) and run on them
- variants=a+b: the host's variants
- env=K=V,K=V: environment for the arm's build and runs
- anything else (path, k, cols, ...) only labels the arm

A run stops at the first wrong output, timeout or error and is marked INVALID. A finished run replaces the
experiment's earlier runs. Llama runs check every invocation against IRON's static-path logits.
"""

import argparse
import csv
import datetime
import glob
import gzip
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGNS = f"{REPO}/submodules/mlir-aie/programming_examples/reconfiguration"
TOOLS = f"{DESIGNS}/19-ctrl-multicast-bench/tools"  # mlir-aie's decoders: txn_decode, cdo_decode, sync_model
HARNESS = f"{REPO}/harness"
BUILD = f"{REPO}/build"
OUT = f"{REPO}/out"
INSTALLED_AIE_OPT = shutil.which("aie-opt")
HOSTS = {"18-reconfig-scaling": "micro", "17-whole-array-matmul": "matmul", "llama": "llama"}
LLAMA_HOST = f"{HARNESS}/hosts/llama.py"
LLAMA_VARS = ("METHOD", "PROMPT_LEN", "NUM_TOKENS", "WARMUP")
TIMER = f"{HARNESS}/compile-timer"
CONF_KEYS = {"reps", "seed", "cpu"}
SYSCPU = "/sys/devices/system/cpu"
RAW_COLS = ["run_id", "invocation", "label"]
RESULT = re.compile(r"RESULT dispatches=(\d+) timeouts=(\d+) mismatches=(\d+) complete=(\d) error=(\d)")

# 17-whole-array-matmul's kernel rule joins $(srcdir)/$(BUILDDIR), so it needs BUILDDIR relative to the design.
RELATIVE_BUILDDIR = {"17-whole-array-matmul"}

# 17-whole-array-matmul stamps its aiecc flags, so every build and up-to-date check must pass the same -j.
AIECC_JOBS = "4"


def cpu_policy():
    """{cpufreq file: {value: CPU list}} over every CPU."""
    cpus = sorted(int(p.name[3:]) for p in Path(SYSCPU).glob("cpu[0-9]*"))
    policy = {}
    for name in (
        "scaling_governor",
        "energy_performance_preference",
        "scaling_driver",
        "scaling_min_freq",
        "scaling_max_freq",
    ):
        cpus_by_value = {}
        for cpu in cpus:
            try:
                value = Path(f"{SYSCPU}/cpu{cpu}/cpufreq/{name}").read_text().strip()
            except OSError:
                continue
            cpus_by_value.setdefault(value, []).append(str(cpu))
        policy[name] = {value: ",".join(c) for value, c in cpus_by_value.items()}
    return policy


def read_conf(exp):
    conf = {}
    for line in Path(f"{exp}/experiment.conf").read_text().splitlines():
        if not line.strip():
            continue
        key, sep, value = (s.strip() for s in line.partition("="))
        if not sep or key not in CONF_KEYS:
            raise SystemExit(f"{exp}/experiment.conf: bad line {line!r} (keys: {sorted(CONF_KEYS)})")
        conf[key] = value
    missing = CONF_KEYS - set(conf)
    if missing:
        raise SystemExit(f"{exp}/experiment.conf: missing {', '.join(sorted(missing))}")
    if not conf["cpu"].isdigit():
        raise SystemExit(f"{exp}/experiment.conf: cpu {conf['cpu']!r} is not one CPU number")
    return conf


def read_arms(exp):
    arms = []
    for line in Path(f"{exp}/arms.txt").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 2:
            raise SystemExit(f"{exp}/arms.txt: {line!r}: want <label> <design> [key=value ...]")
        label, design, *pairs = fields
        if design not in HOSTS:
            raise SystemExit(f"{exp}/arms.txt: {label}: no host for design {design} (known: {sorted(HOSTS)})")
        make_vars, attrs = [], {}
        for pair in pairs:
            key, sep, value = pair.partition("=")
            if not sep:
                raise SystemExit(f"{exp}/arms.txt: {label}: {pair!r} is not key=value")
            if key.isupper():
                make_vars.append(pair)
            else:
                attrs[key] = value
        if design == "llama":
            missing = [v for v in LLAMA_VARS if not any(p.startswith(f"{v}=") for p in make_vars)]
            if missing:
                raise SystemExit(f"{exp}/arms.txt: {label}: llama arms need {', '.join(missing)}")
        if any(a["label"] == label for a in arms):
            raise SystemExit(f"{exp}/arms.txt: duplicate label {label}")
        arms.append(
            {
                "label": label,
                "design": design,
                "make": make_vars,
                "vars": dict(v.split("=", 1) for v in make_vars),
                "attrs": attrs,
                "env": dict(kv.split("=", 1) for kv in filter(None, attrs.get("env", "").split(","))),
                "builddir": f"{BUILD}/designs/{design}/{attrs.get('build', label)}",
            }
        )
    if not arms:
        raise SystemExit(f"{exp}/arms.txt: no arms")
    return arms


def builddir_arg(arm):
    design_dir = f"{DESIGNS}/{arm['design']}"
    return (
        os.path.relpath(os.path.realpath(arm["builddir"]), os.path.realpath(design_dir))
        if arm["design"] in RELATIVE_BUILDDIR
        else arm["builddir"]
    )


def make_cmd(arm, target):
    return ["make", f"BUILDDIR={builddir_arg(arm)}", f"AIECC_JOBS={AIECC_JOBS}", *arm["make"], target]


def make(arm, target, runner, dry=False):
    cmd = make_cmd(arm, target)
    if dry:
        cmd.insert(1, "-n")
    return runner(cmd, cwd=f"{DESIGNS}/{arm['design']}", env=build_env(arm), capture_output=True, text=True)


def host_opts(arm):
    """Host options from the arm's attributes. The host takes the last --tag."""
    out = []
    if "compose" in arm["attrs"]:
        tag = arm["args"][arm["args"].index("--tag") + 1]
        out += ["--tag", tag + "_kc"]
    if "variants" in arm["attrs"]:
        out += ["--variants", arm["attrs"]["variants"].replace("+", ",")]
    return out


def host_cmd(design):
    return [sys.executable, LLAMA_HOST] if design == "llama" else [f"{BUILD}/harness/{HOSTS[design]}.exe"]


def arm_env(arm):
    return dict(os.environ, **arm["env"])


def build_env(arm):
    """arm_env with aiecc timed. Up-to-date checks need it too: IRON's build cache hashes the aiecc it finds."""
    return dict(
        arm_env(arm),
        PATH=f"{TIMER}:{os.environ.get('PATH', '')}",
        AIECC_PATH=f"{TIMER}/aiecc",
        AIECC_REAL=f"{os.path.dirname(INSTALLED_AIE_OPT)}/aiecc",
        AIECC_TIMING_LOG=f"{arm['builddir']}/aiecc_times.txt.new",
    )


def newer_than_install(files):
    return bool(files) and min(os.path.getmtime(f) for f in files) >= os.path.getmtime(INSTALLED_AIE_OPT)


def elfs(arm):
    """The ELFs in the arm's build directory: Llama's under build*/, the other designs' at the top."""
    if arm["design"] == "llama":
        return glob.glob(f"{arm['builddir']}/build*/**/*.elf", recursive=True)
    if not os.path.isdir(arm["builddir"]):
        return []
    return [f"{arm['builddir']}/{f}" for f in os.listdir(arm["builddir"]) if f.endswith(".elf")]


def compile_s(arm, lines):
    """The wall time of the aiecc call that builds the reconfigured program: Llama's in build_elf/, otherwise the one
    not building fused_scratch.elf."""
    matches = [
        line for line in lines if ("build_elf/" in line if arm["design"] == "llama" else "fused_scratch" not in line)
    ]
    if len(matches) != 1 or matches[0].split()[2] != "0":
        return ""
    t0, t1 = map(float, matches[0].split()[:2])
    return f"{t1 - t0:.3f}"


def build_row(arm, rc):
    """The build's compile_times.csv row, or None if it compiled nothing."""
    new = Path(f"{arm['builddir']}/aiecc_times.txt.new")
    lines = new.read_text().splitlines() if new.exists() else []
    if not lines:
        new.unlink(missing_ok=True)
        return None
    os.replace(new, f"{arm['builddir']}/aiecc_times.txt")
    t = datetime.datetime.fromtimestamp(float(lines[0].split()[0]), datetime.timezone.utc)
    ok = rc == 0 and all(line.split()[2] == "0" for line in lines)
    return [t.isoformat(timespec="seconds"), arm["label"], int(ok), compile_s(arm, lines), len(lines)]


def llama_settings(arm):
    make_vars = arm["vars"]
    return {
        "method": make_vars["METHOD"],
        "prompt": make_vars["PROMPT_LEN"],
        "tokens": make_vars["NUM_TOKENS"],
        "warmup": make_vars["WARMUP"],
        "parts": make_vars.get("PARTS") == "1",
    }


def llama_host_args(arm):
    settings = llama_settings(arm)
    return [
        f"{BUILD}/llama-dummy/model.safetensors",
        f"{BUILD}/llama-dummy/tokenizer.model",
        "--method",
        settings["method"],
        "--prompt-len",
        settings["prompt"],
        "--num-tokens",
        settings["tokens"],
    ] + (["--parts"] if settings["parts"] else [])


def llama_build(arm, runner):
    return runner(
        host_cmd("llama") + llama_host_args(arm) + ["--build-only"],
        cwd=arm["builddir"],
        env=build_env(arm),
        capture_output=True,
        text=True,
    )


def llama_run_args(arm, runner):
    """The Llama host's arguments, or None if the build is stale."""

    def artifacts():
        return {
            f: os.path.getmtime(f)
            for f in glob.glob(f"{arm['builddir']}/build*/**/*", recursive=True)
            if f.endswith((".elf", ".xclbin", ".bin"))
        }

    before = artifacts()
    if llama_build(arm, runner).returncode or artifacts() != before:
        return None
    if not newer_than_install(elfs(arm)):
        return None
    return llama_host_args(arm) + ["--warmup", llama_settings(arm)["warmup"]]


def compose_current(arm):
    """A passing compose.json with the arm's kinds, newer than the mlir-aie install and every ELF make built."""
    stamp_path = f"{arm['builddir']}/compose.json"
    if not os.path.exists(stamp_path):
        return False
    stamp = json.loads(Path(stamp_path).read_text())
    stamp_time = os.path.getmtime(stamp_path)
    built = [e for e in elfs(arm) if "_kc" not in e]
    return (
        stamp.get("gate") == "PASS"
        and stamp.get("kinds") == arm["attrs"]["compose"].split("/")
        and stamp_time > os.path.getmtime(INSTALLED_AIE_OPT)
        and all(stamp_time > os.path.getmtime(e) for e in built)
    )


def build(exp, runner=subprocess.run, clean=False):
    r = runner(["make", "-C", HARNESS, "hosts"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"host build failed:\n{r.stdout}{r.stderr}")
    arms = read_arms(exp)
    arm_per_builddir = {}  # one make per build directory
    for arm in arms:
        arm_per_builddir.setdefault(arm["builddir"], arm)
    rows, failed = [], False
    builds = list(arm_per_builddir.values())
    for i, arm in enumerate(builds, 1):
        # make does not track the mlir-aie install: ELFs older than it start over too
        if clean or not newer_than_install(elfs(arm)):
            shutil.rmtree(arm["builddir"], ignore_errors=True)
        os.makedirs(arm["builddir"], exist_ok=True)
        # a stale timing log from an earlier up-to-date check
        Path(f"{arm['builddir']}/aiecc_times.txt.new").unlink(missing_ok=True)
        log = f"{arm['builddir']}/build.log"
        r = llama_build(arm, runner) if arm["design"] == "llama" else make(arm, "all", runner)
        Path(log).write_text(r.stdout + r.stderr)
        rows.append(build_row(arm, r.returncode))
        failed |= r.returncode != 0
        print(f"build={i}/{len(builds)} {arm['label']}: {'ok' if r.returncode == 0 else 'FAILED'} ({log})", flush=True)
    if clean:
        out = f"{OUT}/{os.path.relpath(exp, f'{REPO}/experiments')}/compile_times.csv"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["time", "arm", "ok", "compile_s", "aiecc_n"])
            w.writerows(r for r in rows if r)
    if failed:
        return 1
    composed_dirs = set()
    for arm in arms:
        if "compose" in arm["attrs"] and arm["builddir"] not in composed_dirs:
            composed_dirs.add(arm["builddir"])
            if compose_current(arm):
                continue
            num = arm["vars"]["NUM"]
            r = runner(
                [
                    sys.executable,
                    f"{HARNESS}/compose.py",
                    "build",
                    arm["builddir"],
                    "--kinds",
                    arm["attrs"]["compose"].replace("/", ","),
                    "--num",
                    num,
                    "--design-dir",
                    f"{DESIGNS}/{arm['design']}",
                    "--",
                    *make_cmd(arm, "all"),
                ],
                env=arm_env(arm),
                capture_output=True,
                text=True,
            )
            print((r.stdout + r.stderr).strip())
            if r.returncode:
                return 1
    return 0


def design_run_args(arm, runner):
    """The design's run arguments (from `make -n run`), or None if the build is stale. The designs print `==>` for
    each target they rebuild."""
    rebuild = make(arm, "all", runner)
    if rebuild.returncode or "==>" in rebuild.stdout:
        return None
    if not newer_than_install(elfs(arm)):
        return None
    run_recipe = make(arm, "run", runner, dry=True).stdout
    line = next(
        (line for line in run_recipe.splitlines() if "./test.exe" in line and not line.startswith("echo")), None
    )
    return None if line is None else shlex.split(line.split("./test.exe", 1)[1])


def git_state(path, runner):
    head = runner(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = runner(
        ["git", "-C", path, "status", "--porcelain", "--", ".", ":(exclude)out"], capture_output=True, text=True
    ).stdout.strip()
    return {"commit": head, "dirty": bool(dirty)}


def run_to_file(cmd, path, runner):
    """Run a device command with its output in a file, never a pipe, and return the output."""
    with open(path, "w") as f:
        runner(cmd, stdout=f, stderr=subprocess.STDOUT)
    return Path(path).read_text(errors="replace")


def parse_examine(text):
    """The power mode and the XRT, driver and firmware versions from `xrt-smi examine`."""
    power = re.search(r"Power Mode\s*:\s*(\S+)", text)
    versions = dict(
        re.findall(r"^\s*(Version|amdxdna Version|NPU Firmware Version)\s*:\s*(.+?)\s*$", text, re.MULTILINE)
    )
    return (
        power.group(1).lower() if power else None,
        {
            "xrt": versions.get("Version"),
            "driver": versions.get("amdxdna Version"),
            "firmware": versions.get("NPU Firmware Version"),
        },
    )


def gzip_raw(run_dir):
    if os.path.exists(f"{run_dir}/raw.csv"):
        with open(f"{run_dir}/raw.csv", "rb") as f, gzip.open(f"{run_dir}/raw.csv.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        os.remove(f"{run_dir}/raw.csv")


def run(exp, runner=subprocess.run, now=None):
    conf, arms = read_conf(exp), read_arms(exp)
    exp_name = os.path.relpath(exp, f"{REPO}/experiments")
    now = now or datetime.datetime.now(datetime.timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    out = f"{OUT}/{exp_name}/{run_id}"
    logs = f"{out}/logs"

    for arm in arms:
        if not os.path.exists(host_cmd(arm["design"])[-1]):
            raise SystemExit(f"no host {host_cmd(arm['design'])[-1]}: build the experiment first")
        arm["args"] = llama_run_args(arm, runner) if arm["design"] == "llama" else design_run_args(arm, runner)
        if arm["args"] is None:
            raise SystemExit(f"{arm['label']}: build not current: build the experiment first")
        if "compose" in arm["attrs"] and not compose_current(arm):
            raise SystemExit(f"{arm['label']}: composed ELF not built or not current: build the experiment first")
    llama_arms = [a for a in arms if a["design"] == "llama"]
    static_arm = next((a for a in llama_arms if llama_settings(a)["method"] == "none"), None)
    if llama_arms and static_arm is None:
        raise SystemExit("a Llama experiment needs an arm on IRON's static path (METHOD=none) for the output check")

    os.makedirs(logs)
    # stays if the run is interrupted
    Path(f"{out}/INVALID").write_text("interrupted\n")
    manifest = {
        "experiment": exp_name,
        "run_id": run_id,
        "started": now.isoformat(),
        "conf": conf,
        "arms": [{k: a[k] for k in ("label", "design", "make", "attrs", "args")} for a in arms],
        "git": {
            "repo": git_state(REPO, runner),
            "mlir-aie": git_state(f"{REPO}/submodules/mlir-aie", runner),
            "IRON": git_state(f"{REPO}/submodules/IRON", runner),
        },
        "uname": os.uname().release,
        "cpu_policy": cpu_policy(),
        "status": "running",
    }
    reference = f"{logs}/iron_logits.npy"

    def save():
        Path(f"{out}/manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    def stop(status):
        manifest["status"] = status
        save()
        gzip_raw(out)
        Path(f"{out}/INVALID").write_text(status + "\n")
        print(status, file=sys.stderr)
        return 1

    manifest["power_mode"], manifest["versions"] = parse_examine(
        run_to_file(["xrt-smi", "examine", "-r", "all"], f"{logs}/examine_pre.txt", runner)
    )
    save()
    if "PASSED" not in run_to_file(["xrt-smi", "validate", "--run", "gemm"], f"{logs}/validate_pre.txt", runner):
        return stop("stopped: xrt-smi validate failed")

    try:
        pin = ["taskset", "-c", conf["cpu"]]
        if llama_arms:
            with open(f"{logs}/iron_reference.log", "w") as f:
                rc = runner(
                    pin + host_cmd("llama") + static_arm["args"] + ["--logits", reference],
                    cwd=static_arm["builddir"],
                    env=arm_env(static_arm),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                ).returncode
            if rc:
                return stop(f"stopped: IRON's static path failed ({logs}/iron_reference.log)")

        raw = f"{out}/raw.csv"
        host_raw = f"{logs}/raw.part.csv"
        status = "done"
        reps, seed = int(conf["reps"]), int(conf["seed"])
        schedule = []
        for rep in range(1, reps + 1):
            order = list(arms)
            random.Random(seed * 1000 + rep).shuffle(order)  # a distinct seed per repetition
            schedule += [(rep, arm) for arm in order]
        for invocation, (rep, arm) in enumerate(schedule, 1):
            label = arm["label"]
            log = f"{logs}/{label}_rep{rep}.log"
            cmd = (
                pin
                + host_cmd(arm["design"])
                + arm["args"]
                + host_opts(arm)
                + ["--order-seed", str(seed * 100000 + invocation), "--raw", host_raw]  # one per invocation
            )
            if arm["design"] == "llama":
                cmd += ["--reference", reference]
            with open(log, "w") as f:
                rc = runner(cmd, cwd=arm["builddir"], env=arm_env(arm), stdout=f, stderr=subprocess.STDOUT).returncode
            result = RESULT.search(Path(log).read_text(errors="replace"))
            if os.path.exists(host_raw):
                with open(host_raw) as f:
                    rows = list(csv.reader(f))
                os.remove(host_raw)
                first_write = not os.path.exists(raw)
                with open(raw, "a", newline="") as f:
                    w = csv.writer(f, lineterminator="\n")
                    if first_write:
                        w.writerow(RAW_COLS + rows[0])
                    w.writerows([run_id, invocation, label] + r for r in rows[1:])
            print(
                f"rep={rep}/{reps} inv={invocation}/{len(schedule)} {label} rc={rc} "
                + (result.group(0) if result else "RESULT missing"),
                flush=True,
            )
            if rc or result is None:
                status = f"stopped at rep={rep} {label}: wrong output, timeout, error or no result ({log})"
                break
    finally:
        Path(reference).unlink(missing_ok=True)
    manifest["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run_to_file(["xrt-smi", "examine", "-r", "all"], f"{logs}/examine_post.txt", runner)
    if status != "done":
        return stop(status)
    manifest["validate_post"] = "PASSED" in run_to_file(
        ["xrt-smi", "validate", "--run", "gemm"], f"{logs}/validate_post.txt", runner
    )
    manifest["status"] = status
    save()
    gzip_raw(out)
    os.remove(f"{out}/INVALID")
    for d in glob.glob(f"{OUT}/{exp_name}/*/"):
        if os.path.normpath(d) != out:
            shutil.rmtree(d)
    print(f"{status}: {out}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build", "run"])
    parser.add_argument("experiment", help="<group>/<name> under experiments/")
    parser.add_argument("--clean", action="store_true", help="build: remove the build directories first")
    args = parser.parse_args()
    if INSTALLED_AIE_OPT is None:
        raise SystemExit("aie-opt is not on PATH: source scripts/env.sh")
    exp = f"{REPO}/experiments/{args.experiment}"
    if not os.path.isdir(exp):
        raise SystemExit(f"no experiment {args.experiment}")
    if args.action == "build":
        return build(exp, clean=args.clean)
    return run(exp)


if __name__ == "__main__":
    raise SystemExit(main())
