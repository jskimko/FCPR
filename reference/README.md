# reference/

Reference measurements, in the same layout as `out/`:
- `<group>/<name>/<run-id>/raw.csv.gz`: one row per dispatch
- `<group>/<name>/<run-id>/manifest.json`: arms, tool commits, host state
- `<group>/<name>/events.json.gz`: compiler event counts of every build
- `<group>/<name>/compile_times.csv`: compile times of 5 clean builds per arm (`micro/full-array`, `matmul/columns`,
  `llama/paths`)
- `derived/`: what `reproduce.py derive --data reference` makes

Notes:
- The timed runs were built with mlir-aie 23921616a; the compile times were measured with the pinned commit, which
  differs only in one compiler pass's speed.
- `matmul/columns` and `llama/paths` split their arms over two runs.
- `microbench/skip` ran unpinned.
- The Llama logits were checked after each run.

Arm labels:
- `rte`, `cte`: the command processor's (CP) runtime and compile-time expansion
- `cte-t`: CTE with teardown
- `cpr`: basic CPR (upstream's `--load-pdi-to-ctrl-pkt`)
- `cpr-t`, `cpr-r`, `cpr-c`, `cpr-p`, `cpr-g`: CPR plus, in order, teardown, reordering, chaining, parallel columns,
  gated awaits
- `cpr-m<w>`: plus multicast over w columns; `cpr-m1` is FCPR
- `<build>-run-only`: the build's data movement alone, between an untimed reconfiguration and teardown
- `<arm>-with-<partner>`: the same build, measured in the partner's invocations
- `<label>:cfg`, `<label>:clr`: the configure and teardown dispatches, each timed alone
- suffixes: `_C<w>` columns, `_rows<h>` array rows reached (shim and memory-tile rows included), `_pad<n>KB` padding
  per core tile

Summary rows (each experiment's `contrasts.txt` defines them):
- `R_<arm>`: reconfiguration time, the arm minus its run-only baseline
- `speedup_<a>_<b>`: dispatch time of a over b
- `speedup-R_<a>_<b>`: reconfiguration time of a over b
