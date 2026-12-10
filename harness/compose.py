#!/usr/bin/env python3
"""Add composed entries to a microbenchmark build, made from the entries aiecc already emits.

  compose.py build <builddir> --kinds o,e --num 8 --design-dir <dir> -- <the design's make command>

For every configuration i, one entry config_i_<kind> per kind:
  o                  only config_i's first op, its image load
  e                  no ops
  t<N>_<op>_blk_x<C>y<R>
                     config_i_cfg plus N writes to core tile (C, R) right before the closing core enables, each writing
                     the value the configuration leaves there. op: w = write32, mw = maskwrite32 (both to
                     STREAM_SWITCH_MASTER_CONFIG_DMA0), bw = the part's first blockwrite to the tile. Needs a
                     --data-only-entries build.

It re-runs the design's last aiecc call with --cut=npu_lowered.mlir and --checkpoint, adds the entries to the
checkpoint, resumes into <name>_kc.elf, and gates the result: each composed entry decodes as intended, and the ELF's
other entries match the plain build byte for byte. compose.json records the kinds, the toolchain and the gate result.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import experiment

sys.path.insert(0, experiment.TOOLS)
import txn_decode

ENTRY_HEADER = re.compile(r"^    aie\.runtime_sequence @(config_\d+(?:_cfg|_data|_clr)?|nop)\((.*)$")
ENTRY_END = re.compile(r"^    \} loc\(")
SSA = re.compile(r"%(?!arg\d+\b)([A-Za-z0-9_$.-]+)")  # names include '-' (e.g. %c-2147483642_i32)
CONST = re.compile(r"^\s*(%[\w$.-]+) = arith\.constant (-?\d+) : i32")
LOAD_PDI = re.compile(r"^\s*aiex\.npu\.load_pdi\b")
GLOBAL = re.compile(r'^\s*memref\.global "private" constant @([\w$.-]+) : memref<(\d+)xi32> = dense<(.*)>')
GET_GLOBAL = re.compile(r"^\s*(%[\w$.-]+) = memref\.get_global @([\w$.-]+)")
ADDED_KIND = re.compile(r"t(\d+)_(w|mw|bw)_blk_x(\d+)y(\d+)")
CORE_CTRL = 0x32000  # core tile CORE_CONTROL, written by the closing core enables
STREAM_SWITCH_DMA0 = 0x3F004  # core tile STREAM_SWITCH_MASTER_CONFIG_DMA0
CORE_ROWS = range(2, 6)  # npu2 core tiles
FULL = 0xFFFFFFFF


def signed32(x):
    return x - (1 << 32) if x >= 1 << 31 else x


def tile_of(addr):
    return txn_decode.tile_of(addr)[:2]


def entry_spans(lines):
    """{name: (header index, end index)} for the host device's config_<n>[_cfg|_data|_clr] and nop entries."""
    out, current = {}, None
    for n, line in enumerate(lines):
        m = ENTRY_HEADER.match(line)
        if m:
            current = (m.group(1), n)
        elif current and ENTRY_END.match(line):
            out[current[0]] = (current[1], n)
            current = None
    return out


def leading_load(body):
    """The body's first op, which must be a load_pdi with no SSA operands (constants before it are dropped)."""
    ops = [line for line in body if line.strip() and not CONST.match(line)]
    if not ops or not LOAD_PDI.match(ops[0]):
        raise SystemExit(f"compose build: the entry's first op is not a load_pdi: {ops[0].strip() if ops else None!r}")
    if SSA.search(ops[0].split(" loc(")[0]):
        raise SystemExit(f"compose build: the load_pdi takes SSA operands: {ops[0].strip()!r}")
    return [ops[0]]


def added_commands(kind, writes):
    """Return (index, commands): the index of the first closing core enable in writes, and the t kind's commands
    [(op, addr, value or words)] to insert there. writes is the part's [(op, addr, value, mask, words)] in order."""
    n, op, col, row = ADDED_KIND.fullmatch(kind).groups()
    n, target = int(n), (int(col), int(row))
    final = {}  # address -> value after the part; None if unknown
    first_bw = {}
    for command, addr, value, mask, words in writes:
        if command == "BW":
            first_bw.setdefault(tile_of(addr), (addr, len(words)))
            for k, word in enumerate(words):
                final[addr + 4 * k] = word & FULL
        elif mask == FULL:
            final[addr] = value & FULL
        else:
            old = final.get(addr)
            final[addr] = None if old is None else (old & ~mask | value & mask) & FULL
    k = len(writes)
    while k and writes[k - 1][0] == "MW" and writes[k - 1][1] & 0xFFFFF == CORE_CTRL:
        k -= 1
    cores = sorted({tile_of(w[1]) for w in writes if tile_of(w[1])[1] in CORE_ROWS})
    if not cores or sorted(tile_of(w[1]) for w in writes[k:]) != cores:
        raise SystemExit(
            f"{kind}: the part does not end with one core enable per core tile "
            f"({len(writes) - k} closing enables, {len(cores)} core tiles)"
        )
    if target not in cores:
        raise SystemExit(f"{kind}: tile {target} is not a core tile the part writes")
    if op == "bw":
        if target not in first_bw or first_bw[target][1] < 4:
            raise SystemExit(f"{kind}: tile {target} has no blockwrite of 4 words or more in the part")
        addr = first_bw[target][0]
    else:
        addr = (target[0] << 25) | (target[1] << 20) | STREAM_SWITCH_DMA0
    values = [final.get(addr + 4 * j) for j in range(4 if op == "bw" else 1)]
    if None in values:
        raise SystemExit(
            f"{kind}: tile {target}: the final value at {addr:#x} is not known "
            "(never written, or a partial mask over an unknown value)"
        )
    return k, [(op.upper(), addr, values if op == "bw" else values[0])] * n


def insert_added_commands(body, kind, global_data, new_globals, global_prefix):
    """The lowered part's MLIR body with a t kind's commands inserted. Blockwrite data goes in new globals
    <global_prefix>_<n>, appended to new_globals."""
    consts = {c.group(1): int(c.group(2)) for line in body if (c := CONST.match(line))}
    global_of = {g.group(1): g.group(2) for line in body if (g := GET_GLOBAL.match(line))}
    writes, at = [], []
    for index, line in enumerate(body):
        if m := re.match(r"^\s*aiex\.npu\.write32\((%[\w$.-]+), (%[\w$.-]+)\)", line):
            writes.append(("W", consts[m.group(1)] & FULL, consts[m.group(2)], FULL, None))
        elif m := re.match(r"^\s*aiex\.npu\.maskwrite32\((%[\w$.-]+), (%[\w$.-]+), (%[\w$.-]+)\)", line):
            writes.append(("MW", consts[m.group(1)] & FULL, consts[m.group(2)], consts[m.group(3)] & FULL, None))
        elif m := re.match(r"^\s*aiex\.npu\.blockwrite\((%[\w$.-]+)\) \{address = (\d+) : ui32\}", line):
            writes.append(("BW", int(m.group(2)), None, None, global_data[global_of[m.group(1)]]))
        else:
            continue
        at.append(index)
    k, commands = added_commands(kind, writes)
    line = body[at[k]]
    indent = line[: len(line) - len(line.lstrip())]
    out, data = [], {}
    for j, (op, addr, value) in enumerate(commands):
        out.append(f"{indent}%tg_a{j} = arith.constant {signed32(addr)} : i32")
        if op == "BW":
            key = tuple(value)
            if key not in data:
                data[key] = f"{global_prefix}_{len(data)}"
                words = ", ".join(str(signed32(x)) for x in value)
                new_globals.append(
                    f'    memref.global "private" constant @{data[key]} : memref<4xi32> = dense<[{words}]>'
                )
            out.append(f"{indent}%tg_g{j} = memref.get_global @{data[key]} : memref<4xi32>")
            out.append(f"{indent}aiex.npu.blockwrite(%tg_g{j}) {{address = {addr} : ui32}} : memref<4xi32>")
            continue
        out.append(f"{indent}%tg_v{j} = arith.constant {signed32(value)} : i32")
        if op == "W":
            out.append(f"{indent}aiex.npu.write32(%tg_a{j}, %tg_v{j}) : i32, i32")
        else:
            out.append(f"{indent}%tg_m{j} = arith.constant -1 : i32")
            out.append(f"{indent}aiex.npu.maskwrite32(%tg_a{j}, %tg_v{j}, %tg_m{j}) : i32, i32, i32")
    return body[: at[k]] + out + body[at[k] :]


def global_words(lines, line_index):
    """{name: [words]} of the i32 memref globals in the aie.device that holds line `line_index` (each device has its
    own globals, and names repeat across devices)."""
    devices = [n for n, line in enumerate(lines) if re.match(r"^\s*aie\.device\(", line)]
    lo = max([n for n in devices if n <= line_index], default=0)
    hi = min([n for n in devices if n > line_index], default=len(lines))
    out = {}
    for line in lines[lo:hi]:
        if m := GLOBAL.match(line):
            dense = m.group(3).split(">")[0].strip()
            out[m.group(1)] = (
                [int(x) & FULL for x in dense.strip("[]").split(",")]
                if dense.startswith("[")
                else [int(dense) & FULL] * int(m.group(2))
            )
    return out


def compose(checkpoint, kinds, num):
    """Append every kind's config_i_<kind> after the last config entry of the checkpoint's lowered module."""
    path = f"{checkpoint}/npu_lowered.mlir/npu_lowered.mlir"
    lines = Path(path).read_text().split("\n")
    entries = entry_spans(lines)
    configs = {f"config_{i}" for i in range(1, num + 1)}
    if {s for s in entries if re.fullmatch(r"config_\d+", s)} != configs:
        raise SystemExit(f"{path}: entries {sorted(entries)} do not hold exactly config_1..config_{num}")
    composed, new_globals, global_data = [], [], None
    for kind in kinds:
        for i in range(1, num + 1):
            entry = f"config_{i}"
            src = entry if kind in ("o", "e") else f"{entry}_cfg"
            if src not in entries:
                raise SystemExit(f"{path}: kind {kind} needs {src} (a --data-only-entries build for t)")
            body = lines[entries[src][0] + 1 : entries[src][1]]
            if kind == "o":
                body = leading_load(body)
            elif kind == "e":
                body = []
            else:
                if global_data is None:
                    global_data = global_words(lines, entries[src][0])
                body = insert_added_commands(body, kind, global_data, new_globals, f"tg_{i}_{kind}")
            composed.append(lines[entries[entry][0]].replace(f"@{entry}(", f"@{entry}_{kind}(", 1))
            composed += body
            composed.append(lines[entries[entry][1]])
    last = max(end for _, end in entries.values())
    Path(path).write_text("\n".join(lines[: last + 1] + new_globals + composed + lines[last + 1 :]))


def final_state(ops):
    """Register values after a decoded op stream (W, MW over a 0 reset, BW word by word)."""
    reg = {}
    for op in ops:
        if op.kind == "W":
            reg[op.addr] = op.value & FULL
        elif op.kind == "MW":
            reg[op.addr] = (reg.get(op.addr, 0) & ~op.mask | op.value & op.mask) & FULL
        elif op.kind == "BW":
            for k, word in enumerate(op.data):
                reg[op.addr + 4 * k] = word & FULL
    return reg


def gate_added_commands(name, kind, composed_ops, cfg_ops):
    """Check a decoded t entry against its _cfg: the same ops plus the added commands, and the same final registers."""
    write_ops = [j for j, op in enumerate(cfg_ops) if op.kind in ("W", "MW", "BW")]
    writes = [
        (op.kind, op.addr, op.value, op.mask if op.kind == "MW" else FULL, list(op.data) if op.kind == "BW" else None)
        for op in (cfg_ops[j] for j in write_ops)
    ]
    k, commands = added_commands(kind, writes)
    at, n = write_ops[k], len(commands)
    if (
        len(composed_ops) != len(cfg_ops) + n
        or composed_ops[:at] != cfg_ops[:at]
        or composed_ops[at + n :] != cfg_ops[at:]
    ):
        return [f"{name}: {len(composed_ops)} ops; not config_i_cfg's {len(cfg_ops)} with {n} inserted at op {at}"]
    fails = []
    for j, (got, (op, addr, value)) in enumerate(zip(composed_ops[at : at + n], commands, strict=True)):
        if op == "BW":
            ok = got.kind == op and got.addr == addr and tuple(got.data) == tuple(value)
        else:
            ok = (
                got.kind == op
                and got.addr == addr
                and got.value & FULL == value
                and (op == "W" or got.mask & FULL == FULL)
            )
        if not ok:
            fails.append(
                f"{name} added op {j}: {got.kind} {got.addr:#x} "
                f"{got.data[:4] if got.kind == 'BW' else (got.value, got.mask)} != {op} {addr:#x} {value}"
            )
            break
    if final_state(composed_ops) != final_state(cfg_ops):
        fails.append(f"{name}: final register state differs from config_i_cfg's")
    return fails


def gate(workdir, kinds, num):
    """Check every decoded composed entry (o: config_i's first op, e: empty, t: gate_added_commands) and that none
    streams control packets. Returns the failures."""

    def decoded(name):
        return txn_decode.decode_file(f"{workdir}/npu_insts_full_elf_main_{name}.bin")

    fails = []
    for kind in kinds:
        for i in range(1, num + 1):
            name = f"config_{i}_{kind}"
            got = decoded(name)
            blob = f"{workdir}/full_elf_main_{name}.ctrlpkt.bin"
            if os.path.exists(blob) and os.path.getsize(blob):
                fails.append(f"{name}: carries control packets")
            if kind == "o":
                first = decoded(f"config_{i}")[:1]
                if not first or first[0].kind != "LOADPDI" or got != first:
                    fails.append(
                        f"{name}: {[o.kind for o in got]} != config_{i}'s leading load {[o.kind for o in first]}"
                    )
            elif kind == "e":
                if got:
                    fails.append(f"{name}: {len(got)} ops, expected none")
            else:
                fails += gate_added_commands(name, kind, got, decoded(f"config_{i}_cfg"))
    return fails


def aiecc_command(make_cmd, cwd):
    """The design's last aiecc invocation (the ELF) from `make -n -B`, as (cwd, argv)."""
    out = subprocess.run(make_cmd + ["-n", "-B"], cwd=cwd, capture_output=True, text=True, check=True).stdout
    lines = [line for line in out.replace("\\\n", " ").splitlines() if re.search(r"(^|&& )aiecc ", line)]
    if not lines:
        raise SystemExit("compose build: no aiecc command in the design's make -n output")
    m = re.match(r"^cd (\S+) && (aiecc .*)$", lines[-1].strip())
    if not m:
        raise SystemExit(f"compose build: unexpected aiecc line {lines[-1]!r}")
    return m.group(1), shlex.split(m.group(2))


def build(builddir, kinds, num, make_cmd, design_dir):
    cwd, argv = aiecc_command(make_cmd, design_dir)
    if os.path.realpath(cwd) != os.path.realpath(builddir):
        raise SystemExit(f"compose build: aiecc runs in {cwd}, expected {builddir}")
    options = dict(a.split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    elf, tmpdir = options["--full-elf-name"], options["--tmpdir"]
    composed_elf, composed_tmpdir = elf.removesuffix(".elf") + "_kc.elf", tmpdir + "_kc"
    checkpoint = f"{builddir}/{tmpdir}_kc.ck"
    plain_workdir, composed_workdir = f"{builddir}/{tmpdir}", f"{builddir}/{composed_tmpdir}"
    has_control_packets = os.path.exists(f"{plain_workdir}/full_elf_main_config_1.ctrlpkt.bin")
    replace = {"--full-elf-name": f"--full-elf-name={composed_elf}", "--tmpdir": f"--tmpdir={composed_tmpdir}"}
    argv = [replace.get(a.split("=", 1)[0], a) for a in argv if a != "--dump-intermediates"]
    for d in (checkpoint, composed_workdir):
        shutil.rmtree(d, ignore_errors=True)
    # control-packet paths serialize their blobs from the expanded module, so cut there too
    edges = ["npu_lowered.mlir"] + (["npu_expanded.mlir"] if has_control_packets else [])
    with open(f"{builddir}/compose.log", "w") as log:
        cut = argv + ["--cut=" + ",".join(edges), f"--checkpoint={checkpoint}"]
        if subprocess.run(cut, cwd=builddir, stdout=log, stderr=subprocess.STDOUT, check=False).returncode:
            raise SystemExit(f"compose build: cut failed ({builddir}/compose.log)")
        for edge in edges:
            if not os.path.exists(f"{checkpoint}/{edge}/{edge}"):
                raise SystemExit(f"compose build: checkpoint lacks {edge}")
        compose(checkpoint, kinds, num)
        resume = ["aiecc", f"--resume={checkpoint}/manifest.json"]
        if subprocess.run(resume, cwd=builddir, stdout=log, stderr=subprocess.STDOUT, check=False).returncode:
            raise SystemExit(f"compose build: resume failed ({builddir}/compose.log)")
    fails = gate(composed_workdir, kinds, num)
    for f in sorted(os.listdir(plain_workdir)):
        if re.fullmatch(r"(npu_insts_full_elf_main_\w+\.bin|full_elf_main_\w+\.ctrlpkt\.bin)", f):
            plain, composed = f"{plain_workdir}/{f}", f"{composed_workdir}/{f}"
            # aiecc leaves empty blobs out
            if Path(plain).read_bytes() != (Path(composed).read_bytes() if os.path.exists(composed) else b""):
                fails.append(f"{f}: composed build differs from the plain build")
    aiecc = shutil.which("aiecc")
    stamp = {
        "kinds": kinds,
        "num": num,
        "elf": composed_elf,
        "control_packets": has_control_packets,
        "aiecc": aiecc,
        "aiecc_sha256": hashlib.sha256(Path(aiecc).read_bytes()).hexdigest(),
        "mlir_aie_commit": subprocess.run(
            ["git", "-C", f"{experiment.REPO}/submodules/mlir-aie", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "gate": "PASS" if not fails else f"FAIL ({len(fails)})",
        "gate_failures": fails[:20],
    }
    Path(f"{builddir}/compose.json").write_text(json.dumps(stamp, indent=1) + "\n")
    print(f"{builddir}: {composed_elf} gate {stamp['gate']}")
    if fails:
        raise SystemExit(1)


def main():
    argv = sys.argv[1:]
    make_cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, make_cmd = argv[:i], argv[i + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build"])
    parser.add_argument("builddir")
    parser.add_argument("--kinds", required=True, help="comma-separated: o, e, t<N>_<op>_blk_x<C>y<R>")
    parser.add_argument("--num", type=int, default=8)
    parser.add_argument("--design-dir", required=True)
    args = parser.parse_args(argv)
    kinds = args.kinds.split(",")
    if bad := [k for k in kinds if k not in ("o", "e") and not ADDED_KIND.fullmatch(k)]:
        raise SystemExit(f"unknown kinds {bad} (o, e, t<N>_<op>_blk_x<C>y<R>)")
    if not make_cmd:
        raise SystemExit("build needs `-- <make command>`")
    build(os.path.abspath(args.builddir), kinds, args.num, make_cmd, args.design_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
