#!/usr/bin/env python3
"""Correctness tests (correctness/README.md). Logs go to build/correctness/.

correctness/run.py [--device] [--hang]
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"


def sh(cmd, out=None, check=True):
    """Run a command, echoed; its output to the file `out` when given."""
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if out is None:
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, check=False)
    else:
        with open(out, "w") as f:
            r = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)
    if check and r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.returncode


# mlir-aie lit tests: one per probe option (each drops one step, and the test checks it is gone), and the core-start
# check
PROBE_TESTS = [
    f"test/Passes/expand-load-pdi/{t}.mlir"
    for t in (
        "self_clear_no_circuit_teardown_probe",
        "self_clear_no_dma_reset_probe",
        "self_clear_unfolded_maskwrite_probe",
        "shim_mux_unfolded_maskwrite_probe",
    )
] + [
    f"test/dialect/AIEX/{t}.mlir"
    for t in (
        "ctrlpkt_core_start_check",
        "ctrl_pkt_to_dma_probe_merge_routing_ids",
        "ctrl_pkt_to_dma_probe_merge_tiles",
        "expand_load_pdi_probe_no_port_teardown",
    )
]
MERGE_ORDER = {  # correctness/base-merge/<input>: (drain-merge remark expected, the lowered phase's order)
    "push-only": (False, ["start 0", "start 1", "await", "await"]),
    "push-and-control": (True, ["start 0", "await", "start 1", "await"]),
}

DEVICE_TESTS = [  # (the step the probe omits, example, make variables, the probe, whether its dispatch hangs)
    ("circuit teardown", "09-circuit-reconfig", ["NUM=8"], "PROBE_NOCIRCUIT=1", False),
    ("DMA channel reset", "11-memtile-dma-reconfig", ["NUM=8", "OVERPRODUCE=8"], "PROBE_NODMARESET=1", False),
    ("port and rule-slot teardown", "04-switch-reconfig", ["NUM=4"], "PROBE_NOPORT=1", True),
]


def run_example(example, variables, log):
    """Build one example from clean, run it once, and return its verdict line (PASS!, or FAIL! with the failures)."""
    path = ROOT / "submodules/mlir-aie/programming_examples/reconfiguration" / example
    sh(["make", "-C", path, "clean"])
    sh(["make", "-C", path, "run", *variables], out=log, check=False)
    verdict = re.search(r"^(PASS|FAIL)!.*$", Path(log).read_text(), re.MULTILINE)
    return verdict.group(0) if verdict else "no verdict (build or run failed)"


def correctness(device_tests, hang_tests):
    mlir_aie = ROOT / "submodules" / "mlir-aie"
    logs = BUILD / "correctness"
    logs.mkdir(parents=True, exist_ok=True)
    results = []
    rc = sh([mlir_aie / "ironenv" / "bin" / "lit", "-sv", *(mlir_aie / "build" / t for t in PROBE_TESTS)], check=False)
    results.append(("compiler probes and core-start check", rc == 0))
    for name, (expects_merge, expected) in MERGE_ORDER.items():
        r = subprocess.run(
            [
                "aie-opt",
                "-aie-ctrl-packet-to-dma=parallel-shims=true",
                ROOT / "correctness" / "base-merge" / f"{name}.mlir",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        text = r.stdout + r.stderr
        merged = "remark: drain-merge" in text
        order = [
            f"start {chain}" if chain else "await"
            for chain, _ in re.findall(r"dma_start_bd_chain_for @ctrlpkt_bd_chain_(\d)|(dma_await_task)", text)
        ]
        ok = r.returncode == 0 and merged == expects_merge and order == expected
        results.append((f"base merge, {name}: {' '.join(order)}{' (remark)' if merged else ''}", ok))
    matmul = mlir_aie / "programming_examples" / "reconfiguration" / "17-whole-array-matmul"
    for target in ("wall", "wall-auto"):
        build = logs / target
        build.mkdir(parents=True, exist_ok=True)
        # the example wants BUILDDIR relative to itself
        rc = sh(["make", "-C", matmul, target, f"BUILDDIR={os.path.relpath(build, matmul)}"], check=False)
        results.append((f"shim-MM2S wall, {target}", rc == 0))
    for what, example, variables, probe, hangs in DEVICE_TESTS:
        if not (hang_tests if hangs else device_tests):
            continue
        name = f"{example[:2]}-{probe.split('=')[0].lower()}-{'-'.join(variables).lower()}"
        base = run_example(example, variables, logs / f"{name}-base.log")
        probed = run_example(example, variables + [probe], logs / f"{name}-probe.log")
        if hangs:
            sh(["xrt-smi", "validate"], out=logs / f"{name}-validate.log", check=False)
        results.append(
            (
                f"{what}, example {example[:2]} {' '.join(variables)}: without the probe {base}, with it {probed}",
                base == "PASS!" and probed.startswith("FAIL!"),
            )
        )
    print("\ncorrectness")
    for what, ok in results:
        print(f"  [{'pass' if ok else 'FAIL'}] {what}")
    return all(ok for _, ok in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", action="store_true", help="the device tests that end in wrong output")
    parser.add_argument("--hang", action="store_true", help="the device tests whose dispatch hangs")
    args = parser.parse_args()
    return 0 if correctness(args.device, args.hang) else 1


if __name__ == "__main__":
    sys.exit(main())
