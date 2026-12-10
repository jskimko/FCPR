#!/usr/bin/env python3
"""Host for Llama 3.2 1B decode through IRON: prefill the prompt, then one timed dispatch per decode token. Runs in the
arm's build directory, where IRON compiles and caches its builds.

  llama.py <weights> <tokenizer> [--method M] [--prompt-len 1024] [--num-tokens 40] [--warmup 1] [--parts]
           [--raw F] [--logits F] [--reference F] [--build-only]

- --method: IRON's reconfig_method; `none` is IRON's static path.
- --num-tokens includes the token from prefill, so there are num-tokens - 1 decode dispatches.
- --logits saves each token's logits; --reference checks them bit for bit.
- IRON_CTRLPKT_INIT_ONCE=1 installs the control overlay once, before the first decode, timed as stream `install`.
- --parts also times one token part by part (_cfg, _data, _clr) and an empty `nop`, and writes four pass-0 rows:
  `data` and `cfgclr` (part sums minus the nop floor), `data_raw` and `floor`.
"""

import argparse
import csv
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

APP = f"{REPO}/submodules/IRON/iron/applications/llama_3.2_1b"
COLUMNS = ["pass", "step", "stream", "us", "completed", "checked", "ok", "cfgs"]
INSTALL_PASS = -1  # the overlay install's row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("tokenizer")
    parser.add_argument("--method", default="none")
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--num-tokens", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--raw")
    parser.add_argument("--logits")
    parser.add_argument("--reference")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--order-seed", help="ignored: a token sequence has one order")
    args = parser.parse_args()
    method = None if args.method == "none" else args.method

    sys.path[:0] = [APP, f"{REPO}/submodules/IRON"]
    # events.py needs these intermediates. IRON rebuilds when the aiecc options change, so every run passes them too.
    flags = "--get=npu_materialized.mlir,input_physical.mlir" + (" --data-only-entries" if args.parts else "")
    os.environ["AIECC_EXTRA_FLAGS"] = f"{os.environ.get('AIECC_EXTRA_FLAGS', '')} {flags}".strip()
    if args.parts:
        os.environ["IRON_RECONFIG_PARTS"] = "1"
    if args.build_only:  # compile every operator without opening the device
        from unittest import mock

        from iron.common import base, sequence

        base.AIEOperatorBase.get_callable = lambda self, *x, **k: mock.MagicMock()
        sequence.OperatorSequence.get_callable = lambda self, *x, **k: mock.MagicMock()
    import llama_inference_harness
    import llama_npu
    import numpy as np
    import torch

    prompt = llama_inference_harness.get_prompt(args.prompt_len)
    config, state = llama_inference_harness.init(args.weights, args.tokenizer, prompt=prompt)
    llama_npu.aie_ops = llama_npu.AIELlamaOperators(config, llama_npu.max_seq_len, reconfig_method=method)
    if args.build_only:
        print(f"built: method {args.method} in {os.getcwd()}")
        return 0
    llama_npu.aie_buffers = llama_npu.AIELlamaBuffers(config, llama_npu.max_seq_len, llama_npu.aie_ops)

    rows = []
    fused = llama_npu.aie_ops.decode.fused
    logits = []
    decode = llama_npu.llama_forward_pass_decode

    def decode_keeping_logits(config, state):
        if not logits:  # the one-time overlay install
            install_s = fused.install_overlay() if hasattr(fused, "install_overlay") else None
            if install_s is not None:
                rows.append([INSTALL_PASS, 0, "install", install_s * 1e6, 1, 0, 1, ""])
        out, state = decode(config, state)
        logits.append(out.detach().reshape(-1).clone())
        return out, state

    llama_npu.llama_forward_pass_decode = decode_keeping_logits
    llama_inference_harness.generate(
        config, state, llama_npu.llama_forward_pass, use_kv_cache=True, num_tokens=args.num_tokens
    )

    got = torch.stack(logits).float().numpy() if logits else np.empty(0)
    if args.logits:
        np.save(args.logits, got)
    ref = np.load(args.reference) if args.reference else None
    times = list(llama_npu.decode_dispatch_us)
    mismatches = 0
    for j, us in enumerate(times):
        ok = 1
        if ref is not None:
            ok = int(j < len(ref) and np.array_equal(got[j], ref[j]))
            mismatches += 1 - ok
        pass_no = j - args.warmup if j >= args.warmup else -2 - j
        rows.append([pass_no, j + 1, "run", us, 1, int(ref is not None), ok, "1"])
    if args.parts:  # time_parts' two tokens add no `run` row
        step = len(times) + 1
        llama_npu.time_parts(config, state)
        whole = [name for name, _us in fused.last_parts if name.endswith(":whole")]
        if whole:
            raise SystemExit(f"--parts: {len(whole)} entries left unsplit, the first {whole[0]}")
        floor = statistics.median(us for name, us in fused.last_parts if name == "nop")
        data = [us for name, us in fused.last_parts if name.endswith("_data")]
        cfgclr = [us for name, us in fused.last_parts if name.endswith(("_cfg", "_clr"))]
        for stream, us in (
            ("data", sum(data) - floor * len(data)),
            ("cfgclr", sum(cfgclr) - floor * len(cfgclr)),
            ("data_raw", sum(data)),
            ("floor", floor),
        ):
            rows.append([0, step, stream, us, 1, 1, 1, "1"])
    if args.raw:
        with open(args.raw, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows([r[:3] + [f"{r[3]:.3f}"] + r[4:] for r in rows])
    timed = max(0, len(times) - args.warmup)
    complete = timed == args.num_tokens - 1 - args.warmup
    print(f"RESULT dispatches={timed} timeouts=0 mismatches={mismatches} complete={int(complete)} error=0")
    return 0 if complete and not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
