#!/usr/bin/env python3
"""Decode the command-processor (CP) events of every build an experiment uses, for the model.

  events.py <group>/<name>   reads build/designs/, writes out/<group>/<name>/events.json.gz

Each entry is decoded from its aiecc project with mlir-aie's tools (19-ctrl-multicast-bench/tools), in program order:
  ["L", image_sha1, {cdo_record_id: [count, words]}, image_name]               image load
  ["H", {kind: words}, {kind: commands}, {col: {kind: [commands, words, sum of (row - 2)]}}]
                                                                               host writes, by column
  ["P", col, control, nbds, words, row, ncols_reached, npackets, mcast_words]  DMA push
  ["S", col, ncol, row]                                                        sync

events.json.gz: {"builds": {build: {entry: [events], "_order", "_rows", "_overlay", "_shim_inputs"} or {"err"}},
"arms": {label: {"build", "dispatch": [...]}}}
"""

import argparse
import collections
import functools
import glob
import gzip
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

import compose
import experiment

sys.path.insert(0, experiment.TOOLS)
import cdo_decode
import sync_model
import txn_decode

CACHE_SCHEMA = 10
CDO_ADDRESSED = (0x105, 0x107, 0x108)  # DMA write, mask write and write records, which start with an address
CDO_HEADER_WORDS = 5  # a CDO file's header, before its first record
DEVICE = re.compile(r"aie\.device\(\w+\) @(\w+)")
RULE = re.compile(r"aie\.rule\((\d+), (\d+),")
SHIM_INPUT = re.compile(r"aie\.shim_dma_allocation @\w+\((%\w+), MM2S, (\d+)[,)]")
PARTS = ("_cfg", "_data", "_clr")


def kernel_config(prj):
    for name in ("ctrl_pkt_overlay_config.json", "full_elf_config.json"):
        if os.path.exists(f"{prj}/{name}"):
            kernels = json.loads(Path(f"{prj}/{name}").read_text())["xrt-kernels"]
            # IRON's builds list op kernels before main
            return next((k for k in kernels if k.get("name") == "main"), kernels[0])
    raise RuntimeError(f"{prj}: no config json")


def instances(prj):
    entries = kernel_config(prj)["instance"]
    return {i["id"]: i for i in entries}, [i["id"] for i in entries]


@functools.cache
def pdi_stats(prj, pdi_id):
    """(image name, sha1[:12], {record id: [count, payload words]}, rows its records reach) over the image's CDO
    files."""
    pdis = {p["id"]: p["PDI_file"] for p in kernel_config(prj)["PDIs"]}
    name = Path(pdis[pdi_id]).stem
    sha = hashlib.sha1(Path(f"{prj}/{name}.pdi").read_bytes()).hexdigest()[:12]
    files = re.findall(r"file=(\S+)", Path(f"{prj}/bif_{name}.bif").read_text())
    records = collections.defaultdict(lambda: [0, 0])
    rows = set()
    for f in files:
        data = Path(f"{prj}/cdo_{name}/{os.path.basename(f)}").read_bytes()
        words = struct.unpack_from(f"<{len(data) // 4}I", data)
        i = CDO_HEADER_WORDS
        while i < len(words):
            header = words[i]
            record_id, length = header & 0xFFFF, (header >> 16) & 0xFF
            if length == 0xFF:
                i += 1
                length = words[i]
            records[f"{record_id:x}"][0] += 1
            records[f"{record_id:x}"][1] += length
            if record_id in CDO_ADDRESSED:
                if words[i + 1]:
                    raise ValueError(f"{name}: CDO address above 4 GiB")
                rows.add(txn_decode.tile_of(words[i + 2])[1])
            i += 1 + length
    return name, sha, dict(records), frozenset(rows)


_stock_host_events = sync_model.host_events


def host_events(prj, name, ops):
    """sync_model's events plus one HostWrite(kind="PATCH") per DDR address-patch command, at its op index."""
    events = _stock_host_events(prj, name, ops)
    patches = [
        sync_model.HostWrite(*txn_decode.tile_of(op.addr), None, kind="PATCH", at=k)
        for k, op in enumerate(ops)
        if op.kind == "PATCH"
    ]
    return sorted(events + patches, key=lambda x: x.at)  # stable: a push keeps its place after its queue write


# Patch the stock tools: count image loads with pdi_stats, add address patches, and skip the LOAD_PDI device check
# (it expects ctrl_pkt_overlay_config.json first, which out-of-band and IRON builds lack).
sync_model.host_events = host_events
cdo_decode.pdi_records = lambda prj, pdi: []
sync_model.check_pdi_device = lambda *a, **k: None


def packet_words(prj, inst, name):
    """{packet index: its words in the entry's control-packet payload (header included)}, {} without a payload."""
    if "ctrl_packet_file" not in inst[name]:
        return {}
    raw = Path(prj, os.path.basename(inst[name]["ctrl_packet_file"])).read_bytes()
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    offsets = [off for off, _, _, _ in sync_model.packet_list(words)] + [len(words)]
    return {n: offsets[n + 1] - offsets[n] for n in range(len(offsets) - 1)}


def entry_rows(prj, events):
    """The core rows (row >= 2) the entry's writes reach, sorted."""
    rows = set()
    for x in events:
        if isinstance(x, sync_model.HostWrite):
            rows.add(x.row)
        elif isinstance(x, sync_model.Push) and x.control:
            rows |= {w.row for w in x.writes}
        elif isinstance(x, sync_model.LoadPdi):
            rows |= pdi_stats(prj, x.pdi)[3]
    return sorted(r for r in rows if r >= 2)


def host_run(writes):
    """The H event of a run of host writes."""
    words = collections.Counter(x.kind for x in writes)
    commands = {kind: len({x.at for x in writes if x.kind == kind}) for kind in words}
    by_column = {}
    for col in sorted({x.col for x in writes}):
        here = [x for x in writes if x.col == col]
        by_column[str(col)] = {}
        for kind, n in sorted(collections.Counter(x.kind for x in here).items()):
            rows = {x.at: x.row for x in here if x.kind == kind}  # a command's words share its tile
            by_column[str(col)][kind] = [len(rows), n, sum(r - 2 for r in rows.values() if r >= 2)]
    return ["H", dict(words), commands, by_column]


def compact_events(prj, events, packet_sizes):
    out, writes = [], []
    for x in events:
        if isinstance(x, sync_model.HostWrite):
            writes.append(x)
            continue
        if writes:
            out.append(host_run(writes))
            writes = []
        if isinstance(x, sync_model.Push):
            columns_reached = {hop[0] for _pid, hops in x.hops.values() for hop in hops} if x.control else {x.col}
            tiles = collections.defaultdict(set)  # packet -> the tiles its writes reach
            for w in x.writes:
                tiles[w.pkt].add((w.col, w.row))
            mcast_words = sum(packet_sizes[n] for n in x.hops if len(tiles[n]) > 1) if x.control else 0
            out.append(
                [
                    "P",
                    x.col,
                    int(x.control),
                    len(x.bds),
                    sum(b.words for b in x.bds),
                    x.row,
                    len(columns_reached),
                    len(x.hops),
                    mcast_words,
                ]
            )
        elif isinstance(x, sync_model.Sync):
            out.append(["S", x.col, x.ncol, x.row])
        elif isinstance(x, sync_model.LoadPdi):
            name, sha, records, _rows = pdi_stats(prj, x.pdi)
            out.append(["L", sha, records, name])
        else:
            raise TypeError(f"unknown event {x!r}")
    if writes:
        out.append(host_run(writes))
    return out


def overlay_rules(path):
    """(rule slots, ids matched) of a routed program's @ctrl_pkt_overlay device, or None if it has none."""
    rules, inside, found = [], False, False
    for line in Path(path).read_text().splitlines():
        m = DEVICE.search(line)
        if m:
            inside = m[1] == "ctrl_pkt_overlay"
            found |= inside
        elif inside:
            r = RULE.search(line)
            if r:
                rules.append((int(r[1]), int(r[2])))
    ids = {x for mask, ident in rules for x in range(32) if x & mask == ident & mask}
    return (len(rules), ids) if found else None


def shim_inputs(path):
    """{device: the most input (MM2S) channels one of its shim tiles allocates} of a routed program."""
    channels, device = {}, None
    for line in Path(path).read_text().splitlines():
        m = DEVICE.search(line)
        if m:
            device = m[1]
            channels[device] = collections.defaultdict(set)
        elif device and (m := SHIM_INPUT.search(line)):
            channels[device][m[1]].add(m[2])
    return {d: max(map(len, tiles.values()), default=0) for d, tiles in channels.items()}


def build_shim_inputs(builddir):
    out = {}
    for f in glob.glob(f"{builddir}/**/input_physical.mlir", recursive=True):
        for device, n in shim_inputs(f).items():
            out[device] = max(n, out.get(device, 0))
    return out


def build_overlay(builddir):
    found = [o for f in glob.glob(f"{builddir}/**/input_physical.mlir", recursive=True) if (o := overlay_rules(f))]
    if not found:
        return None
    slots, ids = max(found, key=lambda o: o[0])
    return {"slots": slots, "ids": sorted(ids)}


def build_events(builddir):
    """The build's entries and "_" keys, or {"err": ...}. Cached in <builddir>/events.json."""
    cache = f"{builddir}/events.json"
    elfs = glob.glob(f"{builddir}/*.elf") + glob.glob(f"{builddir}/build_elf/**/fused_op.elf", recursive=True)
    if os.path.exists(cache) and elfs and all(os.path.getmtime(cache) > os.path.getmtime(e) for e in elfs):
        cached = json.loads(Path(cache).read_text())
        if cached.get("_schema") == CACHE_SCHEMA:
            return cached
    out = decode_build(builddir)
    if "err" not in out:
        out["_overlay"] = build_overlay(builddir)
        out["_shim_inputs"] = build_shim_inputs(builddir)
        out["_schema"] = CACHE_SCHEMA
        Path(cache).write_text(json.dumps(out, separators=(",", ":")))
    return out


def projects(builddir):
    """The build's aiecc projects; for Llama, the fused decode operator's."""
    prjs = [
        p
        for p in glob.glob(f"{builddir}/*.prj")
        + glob.glob(f"{builddir}/build_elf/**/fused_op_fused.mlir.d", recursive=True)
        if os.path.exists(f"{p}/ctrl_pkt_overlay_config.json") or os.path.exists(f"{p}/full_elf_config.json")
    ]
    # skip scratch projects that made no ELF (naive CPR's fused_union.prj)
    elfs = {Path(e).stem for e in glob.glob(f"{builddir}/*.elf")}
    return [p for p in prjs if Path(p).stem in elfs or p.endswith(".mlir.d")] or prjs


def decode_build(builddir):
    prjs = projects(builddir)
    if len(prjs) != 1:
        return {"err": f"{len(prjs)} candidate projects: {sorted(map(os.path.basename, prjs))}"}
    prj = prjs[0]
    try:
        inst, order = instances(prj)
        names = [n for n in order if n != "init"]
        devices = {}
        out, rows = {}, {}
        for n in names:
            events = sync_model.load_entry(prj, n, inst, devices).events
            out[n] = compact_events(prj, events, packet_words(prj, inst, n))
            r = entry_rows(prj, events)
            rows[n] = [len(r), r]
        out["_order"], out["_rows"] = names, rows
        return out
    except (Exception, SystemExit) as e:  # noqa: BLE001 -- the submodule tools refuse with SystemExit
        return {"err": repr(e)[:300]}


def dispatch_of(arm, order):
    """One invocation's dispatches for configuration <i>: [{"variant", "timed", "entries"}, ...].

    Several entries are one runlist. "events": "first" counts only the entry's first event (a composed o entry).
    "once" runs once before the cycle (Llama's main:init under IRON_CTRLPKT_INIT_ONCE=1)."""
    if arm["design"] == "llama":
        entries = [n for n in order if n not in ("init", "nop") and not n.endswith(PARTS)]
        out = []
        if arm["env"].get("IRON_CTRLPKT_INIT_ONCE") == "1":
            out.append({"variant": "install", "timed": False, "once": True, "entries": ["init"]})
        return out + [{"variant": "token", "timed": True, "entries": entries}]
    # MatMul's in-band builds have one configuration, `sequence`; every other build has config_<i>
    config_entry = "sequence" if any(n == "sequence" or n.startswith("sequence_") for n in order) else "config_<i>"
    make_vars = arm["vars"]
    if "variants" in arm["attrs"]:
        variants = arm["attrs"]["variants"].split("+")
    elif make_vars.get("CFG_ENTRY") == "1":
        variants = ["cfg"]
    elif make_vars.get("EMPTY_ENTRY") == "1":
        variants = ["nop"]
    elif make_vars.get("DATA_ENTRY", make_vars.get("DATA", "0")) == "1":
        variants = ["parts"]
    else:
        variants = ["full"]
    clr = any(n.endswith("_clr") for n in order)  # naive CPR has no teardown part
    out = []
    for v in variants:
        added = compose.ADDED_KIND.fullmatch(v)
        if v == "full":
            out.append({"variant": v, "timed": True, "entries": [config_entry]})
        elif v == "parts":
            out.append({"variant": v, "timed": False, "entries": [config_entry + "_cfg"]})
            out.append({"variant": v, "timed": True, "entries": [config_entry + "_data"]})
        elif v == "cfg":
            out.append({"variant": v, "timed": True, "entries": [config_entry + "_cfg"]})
        elif v == "nop":
            out.append({"variant": v, "timed": True, "entries": ["nop"]})
        elif re.fullmatch(r"l\d+", v):  # l<N>: a runlist of N nop entries
            out.append({"variant": v, "timed": True, "entries": ["nop"] * int(v[1:])})
        elif v == "e":
            out.append({"variant": v, "timed": True, "entries": []})
        elif v == "o":
            out.append({"variant": v, "timed": True, "entries": [config_entry], "events": "first"})
        elif added:
            out.append({"variant": v, "timed": True, "entries": [config_entry + "_cfg"]})
        else:
            raise SystemExit(f"{arm['label']}: events.py does not describe variant {v}")
        if clr and (v in ("parts", "cfg") or added):
            out.append({"variant": v, "timed": False, "entries": [config_entry + "_clr"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="<group>/<name> under experiments/")
    args = parser.parse_args()
    arms = experiment.read_arms(f"{experiment.REPO}/experiments/{args.experiment}")
    builds, out_arms = {}, {}
    for arm in arms:
        build = os.path.relpath(arm["builddir"], f"{experiment.BUILD}/designs")
        if build not in builds:
            builds[build] = build_events(arm["builddir"])
        out_arms[arm["label"]] = {"build": build, "dispatch": dispatch_of(arm, builds[build].get("_order", ()))}
    path = f"{experiment.OUT}/{args.experiment}/events.json.gz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"builds": builds, "arms": out_arms}, f, separators=(",", ":"))
    failed = {k: v["err"] for k, v in builds.items() if "err" in v}
    print(f"{path}: {len(builds)} builds, {len(failed)} not decoded")
    for k, v in failed.items():
        print(f"  {k}: {v}")  # not fatal: derive fails if a result needs these counts


if __name__ == "__main__":
    main()
