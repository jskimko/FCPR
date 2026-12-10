// Host for mlir-aie's reconfiguration/17-whole-array-matmul; takes the
// design's run arguments. C = A @ B (i16 in, i32 out), M = K = 64 unless
// .genflags says otherwise, N = max(64, 16 * COLS). The ELF holds
// main:sequence, or main:config_1..NUM in the fused builds (CTE), where NUM = 2
// runs the same design twice so the reset images alternate. C is filled with a
// sentinel before each dispatch and must hold A @ B (full, parts) or the
// sentinel (cfg, nop) after it.

#include <xrt/experimental/xrt_elf.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>

#include <filesystem>

#include "../harness.h"

namespace {
constexpr int MICRO_TILE_N = 16; // gen.py's micro-tile n (M, K: .genflags)
using Input = int16_t;
using Output = int32_t;

// A gen.py flag from .genflags (" --cols C --M M --K K", defaults left out),
// or fallback.
int genflag(const char *name, int fallback) {
  std::ifstream f(".genflags");
  std::string token;
  int value = fallback;
  while (f >> token)
    if (token == name && f >> token)
      value = std::atoi(token.c_str());
  return value;
}
} // namespace

int main(int argc, char **argv) {
  const Config cfg = parse_args(argc, argv);
  const std::vector<Variant> variants = parse_variants(cfg);
  for (const auto &v : variants)
    if (v.kind != "full" && v.kind != "parts" && v.kind != "cfg" &&
        v.kind != "nop") {
      std::cerr << "error: variant " << v.token
                << ": this host runs full, parts, cfg, nop\n";
      return 2;
    }
  if (cfg.cols > 8 || cfg.cols == 3) {
    std::cerr << "error: --cols must be 1, 2, 4, 5, 6, 7 or 8 (got " << cfg.cols
              << ")\n";
    return 2;
  }
  const std::string elf = overlay_elf(cfg);
  if (!std::filesystem::exists(".genflags") || !std::filesystem::exists(elf)) {
    std::cerr << "error: ./.genflags or " << elf << " is missing\n";
    return 2;
  }
  // An interrupted rebuild can leave an older, wider ELF.
  if (std::filesystem::last_write_time(".genflags") >
      std::filesystem::last_write_time(elf)) {
    std::cerr << "error: " << elf << " is older than ./.genflags\n";
    return 2;
  }
  // A host N smaller than the build's would let the design DMA past B and C.
  const int build_cols = genflag("--cols", 2);
  if (build_cols != cfg.cols) {
    std::cerr << "error: --cols " << cfg.cols << " does not match this build "
              << "dir's COLS (" << build_cols << " from ./.genflags)\n";
    return 2;
  }
  const int M = genflag("--M", 64), K = genflag("--K", 64);
  const int N = std::max(64, MICRO_TILE_N * cfg.cols);
  const size_t a_bytes = (size_t)M * K * sizeof(Input);
  const size_t b_bytes = (size_t)K * N * sizeof(Input);
  const size_t c_bytes = (size_t)M * N * sizeof(Output);

  // Non-zero, small-magnitude patterns: a stuck dispatch cannot match.
  std::vector<Input> A(M * K), B(K * N);
  for (int e = 0; e < M * K; e++)
    A[e] = (Input)((e % 7) - 3);
  for (int e = 0; e < K * N; e++)
    B[e] = (Input)((e % 5) - 2);
  std::vector<Output> product(M * N, 0);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      long long acc = 0;
      for (int k = 0; k < K; k++)
        acc += (long long)A[i * K + k] * (long long)B[k * N + j];
      product[i * N + j] = (Output)acc;
    }

  std::optional<xrt::device> device;
  std::optional<xrt::elf> overlay;
  std::optional<xrt::hw_context> context;
  std::optional<xrt::bo> a_bo, b_bo, c_bo;
  Input *a_map = nullptr, *b_map = nullptr;
  Output *c_map = nullptr;
  std::optional<RunPool> runs;
  bool fused = false; // the ELF holds main:config_<i> (set at setup)
  auto bind = [&](xrt::run &run) {
    run.set_arg(0, *a_bo);
    run.set_arg(1, *b_bo);
    run.set_arg(2, *c_bo);
  };

  auto entries = [&](const Variant &v, int i) {
    return entries_of(v, fused ? config_entry(i) : "main:sequence");
  };

  return run_engine(
      cfg, variants,
      [&] {
        device.emplace(0);
        overlay.emplace(elf);
        a_bo.emplace(xrt::ext::bo{*device, a_bytes});
        b_bo.emplace(xrt::ext::bo{*device, b_bytes});
        c_bo.emplace(xrt::ext::bo{*device, c_bytes});
        a_map = a_bo->map<Input *>();
        b_map = b_bo->map<Input *>();
        c_map = c_bo->map<Output *>();
        prime_context(*device, *overlay, bind, cfg.timeout_ms);
        context.emplace(*device, *overlay);
        fused = try_kernel(*context, "main:config_1").has_value();
        runs.emplace(*context, bind, cfg.timeout_ms);
        for (const auto &v : variants)
          for (int i = 1; i <= (fused ? cfg.num : 1); i++)
            runs->load(entries(v, i));
        run_init(*context, bind, cfg.timeout_ms);
      },
      [&](Bench &bench, const Variant &v, const Streams &streams, int i) {
        std::memcpy(a_map, A.data(), a_bytes);
        std::memcpy(b_map, B.data(), b_bytes);
        std::fill_n(c_map, M * N, SENTINEL);
        a_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        b_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        c_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        dispatch_entries(bench, *runs, v, i, entries(v, i), streams);
        if (cfg.no_output_check)
          return;
        bench.check([&] {
          c_bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
          for (int e = 0; e < M * N; e++)
            if (c_map[e] != (v.computes() ? product[e] : SENTINEL))
              return false;
          return true;
        });
      });
}
