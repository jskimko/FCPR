// Host for mlir-aie's reconfiguration/18-reconfig-scaling; takes the design's
// run arguments. COLS column pipelines; configuration i computes
// out = in + 11*i. Outputs are filled with a sentinel before each dispatch and
// must hold the result (full, parts) or the sentinel (other variants) after.

#include <xrt/experimental/xrt_elf.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>

#include "../harness.h"

namespace {
constexpr int32_t ADD_PER_CONFIG = 11; // gen.py: configuration i adds 11*i
} // namespace

int main(int argc, char **argv) {
  const Config cfg = parse_args(argc, argv);
  const std::vector<Variant> variants = parse_variants(cfg);
  const int cols = cfg.cols, elements = cfg.buffer_elements;
  const size_t bytes = (size_t)elements * sizeof(int32_t);

  // Distinct inputs per column, so a stuck or misrouted column cannot match.
  std::vector<std::vector<int32_t>> a_in(cols, std::vector<int32_t>(elements)),
      expected(cols, std::vector<int32_t>(elements));
  for (int c = 0; c < cols; c++)
    for (int e = 0; e < elements; e++)
      a_in[c][e] = (e % 13) + 1 + c * 100;

  std::optional<xrt::device> device;
  std::vector<xrt::bo> a_bo, out_bo;
  std::vector<int32_t *> a_map, out_map;

  // gen.py's sequence order: [a_0..a_{C-1}] [o_0..o_{C-1}].
  auto bind = [&](xrt::run &run) {
    for (int c = 0; c < cols; c++) {
      run.set_arg(c, a_bo[c]);
      run.set_arg(cols + c, out_bo[c]);
    }
  };
  auto alloc = [&] {
    device.emplace(0);
    for (int c = 0; c < cols; c++) {
      a_bo.emplace_back(xrt::ext::bo{*device, bytes});
      out_bo.emplace_back(xrt::ext::bo{*device, bytes});
      a_map.push_back(a_bo[c].map<int32_t *>());
      out_map.push_back(out_bo[c].map<int32_t *>());
    }
  };
  // Untimed, before each dispatch: inputs, sentinel-filled outputs, expected.
  auto prepare = [&](const Variant &v, int i) {
    for (int c = 0; c < cols; c++) {
      for (int e = 0; e < elements; e++)
        expected[c][e] =
            v.computes() ? a_in[c][e] + ADD_PER_CONFIG * i : SENTINEL;
      std::memcpy(a_map[c], a_in[c].data(), bytes);
      std::fill_n(out_map[c], elements, SENTINEL);
      a_bo[c].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      out_bo[c].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
  };
  auto check = [&](Bench &bench) {
    if (cfg.no_output_check)
      return;
    bench.check([&] {
      for (int c = 0; c < cols; c++)
        out_bo[c].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      for (int c = 0; c < cols; c++)
        for (int e = 0; e < elements; e++)
          if (out_map[c][e] != expected[c][e])
            return false;
      return true;
    });
  };

  std::optional<xrt::elf> overlay;
  std::optional<xrt::hw_context> context;
  std::optional<RunPool> runs;
  // l<K>: one runlist of K main:nop runs, built on first use
  std::map<int, xrt::runlist> runlists;

  return run_engine(
      cfg, variants,
      [&] {
        alloc();
        overlay.emplace(overlay_elf(cfg));
        prime_context(*device, *overlay, bind, cfg.timeout_ms);
        context.emplace(*device, *overlay);
        runs.emplace(*context, bind, cfg.timeout_ms);
        for (const auto &v : variants)
          for (int i = 1; i <= cfg.num; i++)
            runs->load(entries_of(v, config_entry(i)));
        run_init(*context, bind, cfg.timeout_ms);
      },
      [&](Bench &bench, const Variant &v, const Streams &streams, int i) {
        prepare(v, i);
        std::function<DispatchResult()> timed; // empty: the entry's run
        if (v.kind == "l") {
          auto [it, fresh] = runlists.try_emplace(v.runlist_size, *context);
          if (fresh)
            for (int j = 0; j < v.runlist_size; j++)
              it->second.add(xrt::run(runs->kernels.at("main:nop")));
          xrt::runlist &runlist = it->second;
          timed = [&] { return timed_runlist(runlist, cfg.timeout_ms); };
        }
        dispatch_entries(bench, *runs, v, i, entries_of(v, config_entry(i)),
                         streams, timed);
        check(bench);
      });
}
