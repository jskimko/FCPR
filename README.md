# FCPR: Reset-Free, Parallel In-Band Reconfiguration of an AI Engine Array

> [!NOTE]
> FCPR is integrated into upstream MLIR-AIE ([Xilinx/mlir-aie#3928](https://github.com/Xilinx/mlir-aie/issues/3928)).
> To use FCPR in your own designs, use MLIR-AIE.

FCPR reconfigures the AI Engine array of an AMD XDNA 2 NPU with control packets, without resetting the array:
- each design tears down what it set up
- every column is configured in parallel, through its own shim

This repo has the experiments, host harness and analysis that compare FCPR with the other reconfiguration paths, and
the reference measurements (`reference/`).

## Requirements
- AMD XDNA 2 NPU with the `amdxdna` driver and XRT
- Python 3.12, CMake, Ninja, a C++ compiler
- TeX with `libertine` and `newtxmath`, for the figure labels
- Disk: about 10 GB for the toolchain and 35 GB for `build/`

Tested on an AMD Ryzen AI MAX+ 395, Linux 7.0, amdxdna 2.25.0_20260922, XRT 2.25.0 and NPU firmware 1.1.2.65.

## Setup
From the repo root:
```sh
./scripts/setup.sh           # once, about 5 min on 32 cores
source scripts/env.sh        # in every new shell
sudo scripts/host-setup.sh   # optional, for reproduction, once per boot
```
- `setup.sh` fetches the submodules, builds mlir-aie, installs IRON and writes a Llama 3.2 1B with random weights to
  `build/llama-dummy/`.
- `host-setup.sh` sets performance mode and moves the NPU's interrupts to CPU 5, where the experiments run. Times vary
  more without it. `--check` only checks.

### Without a device
Skip the steps above. Deriving results from `reference/` needs only:
```sh
pip install -r requirements.txt
```

## Quick check
```sh
python3 reproduce.py check    # about 16 min
```
Checks the setup and runs the tests, then runs `micro/full-array` on the NPU and shows it next to `reference/`.
`--offline` skips the NPU.

## Running the experiments
```sh
python3 reproduce.py experiment all [--clean]    # build and run; about 11 h
python3 reproduce.py derive                      # out/ -> out/derived/
python3 reproduce.py compare                     # out/derived/ vs reference/derived/
```
- `experiment <group>/<name>` runs one experiment. A new run replaces the old one.
- Keep the machine idle while experiments run.
- A run stops at the first wrong output, timeout or error, and is marked INVALID. Llama checks every token's logits
  against IRON. A few microbenchmark arms (`image-load`, `reset`, `skip`) have no output to check.
- `derive --data reference` derives from `reference/` instead. `compare` then shows no change.
- `derive -j N` summarizes up to N experiments at once. The default is all cores; `-j 1` runs one at a time.

<details><summary><b>Time per experiment (click to expand)</b></summary>

| # | Experiment | Minutes |
|---|---|---|
| 1 | `micro/full-array` | 16 |
| 2 | `matmul/columns` | 9 |
| 3 | `llama/paths` | 65 |
| 4 | `llama/split` | 26 |
| 5 | `micro/columns` | 35 |
| 6 | `micro/ladder` | 4 |
| 7 | `micro/payload` | 107 |
| 8 | `micro/payload-fine` | 72 |
| 9 | `micro/rows` | 36 |
| 10 | `microbench/cp-commands` | 18 |
| 11 | `microbench/entry` | <1 |
| 12 | `microbench/image-load` | 49 |
| 13 | `microbench/overlay-load` | 6 |
| 14 | `microbench/phase-wait` | 10 |
| 15 | `microbench/reset` | <1 |
| 16 | `microbench/round-trip` | 2 |
| 17 | `microbench/skip` | 4 |
| 18 | `microbench/stream` | 70 |
| 19 | `microbench/tile-distance` | 3 |
| 20 | `microbench/whole-array` | 10 |
| 21 | `model-test/ladder` | 12 |
| 22 | `model-test/llama` | 31 |
| 23 | `model-test/micro` | 44 |
| 24 | `model-test/payload` | 48 |

</details>

## Results
`derive` writes `out/derived/`:
- `results.txt`: `topic | quantity | value | unit`
- `figures/`: named after the paper's figures
- `summaries/`: measured levels and differences, per experiment
- `model/`: the model's constants and predictions

Most values are normalized, so they carry over between machines: `tau` is the median `cte` dispatch on
`micro/full-array`, `kappa_R` is one register write by the command processor.

`compare` shows each value next to `reference/`'s, with the change and the relative change. A slope is µs per item
of what its name counts. The output ends with an overview by results topic and by experiment:
- `<=10%`: the rows within 10% of `reference/`, and the text results (such as `tie`) that are the same
- `>10%`: the other rows, including rows only in `reference/` or only in `out/`
- `within_noise`: the rows whose confidence intervals in `out/` and `reference/` overlap
- `median`: the median relative change

Some results are small or vary between runs, so a rerun moves them by more than 10%:
- `model`: the model's errors and misses
- `payload`: overheads and savings of a few % or µs
- `levels`: the shares of dispatches at the rarer of two levels
- `ablation`: the shares of the steps of CPR's dispatch; the slower steps' times vary by up to 16% between runs
- `setup`: the run-only resolution, the largest of several run-to-run gaps
- `matmul/columns`: MatMul's own run time varies by several µs between runs

Counts close to those of a rerun on the tested machine, below, are as expected.

<details><summary><b>Overview of a rerun on the tested machine (click to expand)</b></summary>

```
topic       rows   <=10%   >10%   median
setup          8       6      2     0.3%
paths         37      34      3     0.3%
ablation      19      15      4     2.3%
counts        94      93      1     0.0%
payload       43      31     12     0.3%
overlay        2       2      0     0.0%
model         63      35     28     6.2%
constants     24      21      3     1.4%
levels        23      15      8     4.3%

experiment                 rows   <=10%   >10%   within_noise   median
llama/paths                  19      19      0          19/19     0.2%
llama/split                  21      19      2          21/21     0.5%
matmul/columns              191     166     25         95/191     2.3%
micro/columns               246     227     19        237/239     0.3%
micro/full-array             48      46      2          48/48     0.3%
micro/ladder                 29      22      7          29/29     1.0%
micro/payload               192     190      2        188/192     0.2%
micro/payload-fine          112     112      0        112/112     0.1%
micro/rows                  256     253      3        251/256     0.2%
microbench/cp-commands      120     118      2        101/101     0.5%
microbench/entry              9       8      1            8/8     0.4%
microbench/image-load       120     120      0          93/96     0.1%
microbench/overlay-load      14      14      0          14/14     0.8%
microbench/phase-wait       160     160      0        152/152     0.3%
microbench/reset             24      24      0          24/24     0.2%
microbench/round-trip        40      40      0          38/38     0.5%
microbench/skip               7       7      0            5/6     0.3%
microbench/stream           299     299      0        273/276     0.3%
microbench/tile-distance     51      50      1          50/51     0.2%
microbench/whole-array       93      93      0          93/93     0.7%
model-test/ladder            29      27      2          26/29     0.5%
model-test/llama             17      17      0          17/17     0.1%
model-test/micro            294     291      3        294/294     0.2%
model-test/payload           72      72      0          72/72     0.2%
```

</details>

## Correctness tests
`python3 reproduce.py correctness`; see `correctness/README.md`.

## Layout
```
reproduce.py     entry point
scripts/         setup.sh, env.sh, host-setup.sh
experiments/     one folder per experiment: experiment.conf, arms.txt, contrasts.txt
harness/         the host harness every path runs through, the run driver, the event counter
analysis/        summaries, the model, results and figures
correctness/     the correctness tests
reference/       reference measurements and what derive makes from them
submodules/      mlir-aie and IRON, pinned; the designs are built from them unmodified
```

## License
Apache-2.0 (`LICENSE`). The submodules carry their own licenses.
