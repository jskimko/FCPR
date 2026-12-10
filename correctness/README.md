# correctness/

Correctness tests, separate from the timed experiments.

```sh
python3 reproduce.py correctness             # offline, seconds
python3 reproduce.py correctness --device    # plus the NPU tests that end in wrong output
python3 reproduce.py correctness --hang      # plus the NPU test whose dispatch hangs
```

## Offline
- Compiler probes: mlir-aie's lit tests for the `--ctrlpkt-probe-*` options. Each probe drops one step, and its output
  must lack exactly that step.
- Core-start check: mlir-aie's lit test `ctrlpkt_core_start_check`. It must accept the gated designs and refuse the
  others.
- Base merge: `aie-opt -aie-ctrl-packet-to-dma="parallel-shims=true"` on `base-merge/*.mlir`.
  - push-only: both chains start, then both are awaited
  - push-and-control: a drain-merge remark; the first chain is awaited before the second starts
- Shim-MM2S wall: `make wall` and `make wall-auto` in mlir-aie's `17-whole-array-matmul`. Without auto-packetize the
  build is refused; with it the design routes.

## Device
Each test builds one of mlir-aie's reconfiguration examples with and without a probe that skips one teardown step. Without the
probe the output check must pass; with it, it must fail. Logs go to `build/correctness/`.

| Test | Example, settings | Probe | With the probe |
|---|---|---|---|
| Circuit teardown | `09-circuit-reconfig`, `NUM=8` | `PROBE_NOCIRCUIT=1` | wrong output (42 mismatches) |
| DMA channel reset | `11-memtile-dma-reconfig`, `NUM=8 OVERPRODUCE=8` | `PROBE_NODMARESET=1` | wrong output |
| Port and rule-slot teardown (`--hang`) | `04-switch-reconfig`, `NUM=4` | `PROBE_NOPORT=1` | a hung dispatch, then `xrt-smi validate` |

`OVERPRODUCE=8` leaves data in the reused channel.
