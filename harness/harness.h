// The host harness shared by every path: arguments, timed dispatches, the
// configuration order, output checks and the per-dispatch output file. Each
// host (hosts/*.cpp) adds only its design's buffers, entries and expected
// output.

#ifndef HARNESS_H
#define HARNESS_H

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef HARNESS_NO_XRT
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#endif

// Command-line options. The positional argument is the configuration count;
// every option takes one value.
struct Config {
  int num = 8;             // configurations (main:config_1..num)
  int buffer_elements = 4; // elements per buffer (--n)
  int cols = 1;            // column pipelines
  std::string tag;         // ELF-name suffix from the design's Makefile
  int warmup = 1;          // untimed warm-up passes (recorded, pass <= -2)
  int iters = 6;           // timed passes
  int timeout_ms = 60000;  // per-dispatch timeout; 0 = block
  int data_entry = 0;      // time <entry>_data between untimed _cfg/_clr
  int empty_entry = 0;     // time main:nop
  int cfg_entry = 0;       // time <entry>_cfg alone
  std::string variants;    // --variants a,b,...: see Variant
  int no_output_check = 0; // timing-only arm
  unsigned order_seed = 0; // 0 = 1..num each pass; else seeded (Schedule)
  std::string raw_path;    // per-dispatch output file (empty = none)
};

// Exits with status 2 on a bad argument.
inline Config parse_args(int argc, const char *const *argv) {
  auto fail = [](const std::string &message) {
    std::cerr << "error: " << message << "\n";
    std::exit(2);
  };
  // A non-negative integer up to max: an int unless max says otherwise.
  auto number = [&](const std::string &what, const std::string &value,
                    unsigned long max = INT_MAX) {
    size_t end = 0;
    unsigned long n = 0;
    try {
      n = std::stoul(value, &end);
    } catch (const std::exception &) {
    }
    if (value.empty() || !std::isdigit(static_cast<unsigned char>(value[0])) ||
        end != value.size() || n > max)
      fail(what + " " + value + ": not an integer from 0 to " +
           std::to_string(max));
    return n;
  };
  Config c;
  for (int a = 1; a < argc; a++) {
    std::string arg = argv[a];
    if (arg.size() < 2 || arg[0] != '-') {
      c.num = number("configuration count", arg);
      continue;
    }
    if (a + 1 >= argc)
      fail("missing value for " + arg);
    std::string v = argv[++a];
    if (arg == "--n")
      c.buffer_elements = number(arg, v);
    else if (arg == "--cols")
      c.cols = number(arg, v);
    else if (arg == "--two-inputs") {
      if (v != "0")
        fail("--two-inputs " + v + ": only 0 is supported");
    } else if (arg == "--model") {
      if (v != "union")
        fail("--model " + v + ": only union is supported");
    } else if (arg == "--tag")
      c.tag = v;
    else if (arg == "--warmup")
      c.warmup = number(arg, v);
    else if (arg == "--iters")
      c.iters = number(arg, v);
    else if (arg == "--timeout")
      c.timeout_ms = number(arg, v);
    else if (arg == "--data-entry")
      c.data_entry = number(arg, v);
    else if (arg == "--empty-entry")
      c.empty_entry = number(arg, v);
    else if (arg == "--cfg-entry")
      c.cfg_entry = number(arg, v);
    else if (arg == "--variants")
      c.variants = v;
    else if (arg == "--no-output-check")
      c.no_output_check = number(arg, v);
    else if (arg == "--order-seed")
      c.order_seed = number(arg, v, UINT_MAX);
    else if (arg == "--raw")
      c.raw_path = v;
    // The design's run line passes these; the harness has no use for them.
    else if (arg == "--pad" || arg == "--cap" || arg == "--samples")
      continue;
    else
      fail("unknown option " + arg);
  }
  if (c.num < 1 || c.buffer_elements < 1 || c.cols < 1 || c.iters < 1)
    fail("the configuration count, --n, --cols and --iters must be >= 1");
  if ((c.data_entry != 0) + (c.cfg_entry != 0) + (c.empty_entry != 0) > 1)
    fail("--data-entry, --cfg-entry and --empty-entry exclude each other");
  return c;
}

// Microseconds elapsed since t.
inline double us_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - t)
      .count();
}

// A dispatch's elapsed time and whether it completed (vs timed out).
struct DispatchResult {
  double us = 0;
  bool completed = true;
};

// What one scheduled dispatch runs; `--variants` takes comma-separated tokens:
//   full    main:config_<i>
//   parts   _cfg, _data (the variant's time), _clr        (--data-only-entries)
//   cfg     _cfg (the variant's time), then _clr          (--data-only-entries)
//   nop     main:nop (no arguments)
//   l<K>    one xrt::runlist of K runs of main:nop (K empty entries in one
//           dispatch)
//   e       main:config_<i>_e: no commands, arguments bound
//   o       main:config_<i>_o: only config_<i>'s leading load of the empty
//           image of i's parity, arguments bound; configures
//   t<N>_...
//           main:config_<i>_<token>: _cfg with N added write commands (the
//           token's grammar: harness/compose.py), then _clr, as cfg
// Without --variants: one of --data-entry, --cfg-entry, --empty-entry, or
// full.
struct Variant {
  std::string token, kind;
  int runlist_size = 1; // l<K>: runs in the runlist
  // Does the dispatch configure? On CTE, naive CPR and RTE a configuring
  // dispatch also loads a reset image.
  bool configures() const {
    return kind != "nop" && kind != "l" && kind != "e";
  }
  // Does the dispatch compute a result? Other variants leave the sentinel.
  bool computes() const { return kind == "full" || kind == "parts"; }
};

constexpr int32_t SENTINEL = 0x5EED5EED;

inline std::string overlay_elf(const Config &c) {
  return "overlay_" + std::to_string(c.num) + c.tag + ".elf";
}

inline std::vector<Variant> parse_variants(const Config &c) {
  std::string spec = c.variants;
  if (spec.empty())
    spec = c.data_entry    ? "parts"
           : c.cfg_entry   ? "cfg"
           : c.empty_entry ? "nop"
                           : "full";
  std::vector<Variant> out;
  std::stringstream ss(spec);
  for (std::string t; std::getline(ss, t, ',');) {
    Variant v{t, t};
    if (std::regex_match(t, std::regex("t[0-9]+_.+")))
      v.kind = "t";
    else if (std::regex_match(t, std::regex("l[1-9][0-9]{0,3}"))) {
      v.kind = "l";
      v.runlist_size = std::atoi(t.c_str() + 1);
    }
    static const std::vector<std::string> kinds = {
        "full", "parts", "cfg", "nop", "l", "e", "o", "t"};
    if (std::find(kinds.begin(), kinds.end(), v.kind) == kinds.end() ||
        v.runlist_size < 1) {
      std::cerr << "error: unknown variant " << t << "\n";
      std::exit(2);
    }
    out.push_back(v);
  }
  return out;
}

// A variant's entries for one configuration: the parts dispatched untimed
// before and after it, and the one it is timed by (empty = none). `base` is
// the configuration's entry, main:config_<i> or main:sequence.
struct Entries {
  std::string before, run, after;
};
inline Entries entries_of(const Variant &v, const std::string &base) {
  if (v.kind == "full")
    return {"", base, ""};
  if (v.kind == "parts")
    return {base + "_cfg", base + "_data", base + "_clr"};
  if (v.kind == "cfg")
    return {"", base + "_cfg", base + "_clr"};
  if (v.kind == "t")
    return {"", base + "_" + v.token, base + "_clr"};
  if (v.kind == "nop" || v.kind == "l")
    return {"", "main:nop", ""};
  return {"", base + "_" + v.kind, ""}; // e, o
}
inline std::string config_entry(int i) {
  return "main:config_" + std::to_string(i);
}

// One scheduled dispatch: an index into the variants and its configuration.
struct ScheduledDispatch {
  int variant;
  int configuration;
};

// One pass's schedule: NUM rounds, each running every variant once in a seeded
// order (seed 0: as given). Configurations alternate in parity, because CTE
// and naive CPR load an empty image of the opposite parity each time and the
// firmware skips a load_pdi that repeats the last PDI address. Variants that
// don't configure run on the last configuration. Seed 0 with `full` alone and
// an even NUM gives 1..NUM each pass.
struct Schedule {
  int num;
  unsigned seed;
  int last = 0;
  std::vector<int> pool[2];
  size_t next_index[2] = {0, 0};
  unsigned refills = 0;
  Schedule(int n, unsigned s) : num(n), seed(s) {}
  int draw(int parity) {
    if (next_index[parity] >= pool[parity].size()) {
      pool[parity].clear();
      for (int i = 1; i <= num; i++)
        if (i % 2 == parity)
          pool[parity].push_back(i);
      if (seed) {
        std::mt19937 g(seed * 7919u + refills++); // a distinct seed per refill
        std::shuffle(pool[parity].begin(), pool[parity].end(), g);
      }
      next_index[parity] = 0;
    }
    return pool[parity][next_index[parity]++];
  }
  std::vector<ScheduledDispatch> dispatches(const std::vector<Variant> &vs,
                                            int pass) {
    std::vector<ScheduledDispatch> out;
    for (int r = 0; r < num; r++) {
      std::vector<int> order(vs.size());
      std::iota(order.begin(), order.end(), 0);
      if (seed) {
        // a distinct seed per (pass, round)
        std::mt19937 g(seed * 1000u + (unsigned)(pass + 1000) * 131u + r);
        std::shuffle(order.begin(), order.end(), g);
      }
      for (int v : order) {
        if (num == 1) { // one configuration: it repeats (no parity to keep)
          out.push_back({v, 1});
          continue;
        }
        if (!vs[v].configures()) {
          out.push_back({v, last ? last : 1});
          continue;
        }
        int c = draw(last % 2 == 0 ? 1 : 0);
        out.push_back({v, c});
        last = c;
      }
    }
    return out;
  }
};

// One recorded dispatch.
struct Sample {
  std::string stream; // "run" = the timed entry; others name what was timed
  int pass = -1;      // >= 0 timed pass; warm-up pass p is -2 - p; -1 is
                      // Llama's overlay install (llama.py)
  int step = 0;       // 1-based position within the pass
  DispatchResult result;
  bool checked = false;      // an output check ran for this (pass, step)
  bool ok = true;            // that check passed
  bool primary = false;      // the variant's own time (not a part around it)
  std::string configuration; // the configuration it configured, if any (cfgs)
};

struct Invocation {
  std::vector<Sample> samples;
  bool errored = false;
  std::string error;
  int timeouts() const {
    int n = 0;
    for (const auto &s : samples)
      if (!s.result.completed)
        n++;
    return n;
  }
  // Warm-up passes included: every dispatch's output must be correct.
  int mismatches() const {
    int n = 0;
    for (const auto &s : samples)
      if (s.primary && s.checked && !s.ok)
        n++;
    return n;
  }
};

// One CSV row per sample, in dispatch order. Returns whether the file was
// written.
inline bool write_raw(const Invocation &invocation, const std::string &path) {
  std::ofstream f(path);
  f << "pass,step,stream,us,completed,checked,ok,cfgs\n"
    << std::fixed << std::setprecision(3);
  for (const auto &s : invocation.samples)
    f << s.pass << "," << s.step << "," << s.stream << "," << s.result.us << ","
      << (s.result.completed ? 1 : 0) << "," << (s.checked ? 1 : 0) << ","
      << (s.ok ? 1 : 0) << "," << s.configuration << "\n";
  f.close();
  return !f.fail();
}

// Records one invocation's dispatches. After a timeout the device is wedged,
// so nothing more is dispatched or checked.
class Bench {
public:
  explicit Bench(Invocation &invocation) : invocation_(invocation) {}

  // Run op and record its time under `stream`; false after a timeout.
  // `configuration` is the configuration it configures, if any.
  bool measure(const std::string &stream,
               const std::function<DispatchResult()> &op,
               const std::string &configuration = "") {
    if (timed_out_)
      return false;
    DispatchResult result = op();
    invocation_.samples.push_back({stream, pass_, step_, result, false, true,
                                   stream == primary_, configuration});
    timed_out_ = !result.completed;
    return result.completed;
  }
  // The output check of the current dispatch; marks every sample of this
  // (pass, step).
  bool check(const std::function<bool()> &verify) {
    if (timed_out_)
      return false;
    bool ok = verify();
    mark(ok);
    return ok;
  }
  bool timed_out() const { return timed_out_; }
  int pass() const { return pass_; }

  void begin_step(int pass, int step, const std::string &primary) {
    pass_ = pass;
    step_ = step;
    primary_ = primary;
  }

private:
  void mark(bool ok) {
    for (auto it = invocation_.samples.rbegin();
         it != invocation_.samples.rend(); ++it) {
      if (it->pass != pass_ || it->step != step_)
        break;
      it->checked = true;
      it->ok = it->ok && ok;
    }
  }
  Invocation &invocation_;
  int pass_ = -1, step_ = 0;
  std::string primary_;
  bool timed_out_ = false;
};

// Stream names: "run", "cfg", "clr" for a single variant, else prefixed by
// the variant's token.
struct Streams {
  std::string run, cfg, clr;
};
inline Streams streams_of(const Variant &v, bool one_variant) {
  if (one_variant)
    return {"run", "cfg", "clr"};
  return {v.token, v.token + ":cfg", v.token + ":clr"};
}

// One invocation: setup, then warmup + iters passes. Returns 0 if every
// dispatch completed and was correct, 1 on a mismatch or timeout, 2 on an
// error.
inline int run_engine(const Config &cfg, const std::vector<Variant> &variants,
                      const std::function<void()> &setup,
                      const std::function<void(Bench &, const Variant &,
                                               const Streams &, int)> &step) {
  Invocation invocation;
  Bench bench(invocation);
  const bool one_variant = variants.size() == 1;
  try {
    if (setup)
      setup();
    Schedule schedule(cfg.num, cfg.order_seed);
    for (int p = 0; p < cfg.warmup + cfg.iters && !bench.timed_out(); p++) {
      int pass = p >= cfg.warmup ? p - cfg.warmup : -2 - p;
      auto order = schedule.dispatches(variants, p);
      for (size_t s = 0; s < order.size() && !bench.timed_out(); s++) {
        const Variant &v = variants[order[s].variant];
        Streams streams = streams_of(v, one_variant);
        bench.begin_step(pass, (int)s + 1, streams.run);
        step(bench, v, streams, order[s].configuration);
      }
    }
  } catch (const std::exception &e) {
    invocation.errored = true;
    invocation.error = e.what();
  }
  if (!cfg.raw_path.empty() && !write_raw(invocation, cfg.raw_path)) {
    invocation.errored = true;
    if (!invocation.error.empty())
      invocation.error += "; ";
    invocation.error += "cannot write " + cfg.raw_path;
  }
  int timed = 0;
  for (const auto &s : invocation.samples)
    if (s.primary && s.pass >= 0)
      timed++;
  int timeouts = invocation.timeouts(), mismatches = invocation.mismatches();
  bool complete = timed == cfg.iters * cfg.num * (int)variants.size();
  std::cout << "RESULT dispatches=" << timed << " timeouts=" << timeouts
            << " mismatches=" << mismatches
            << " complete=" << (complete ? 1 : 0)
            << " error=" << (invocation.errored ? "1" : "0") << "\n";
  if (invocation.errored) {
    std::cerr << "error: " << invocation.error << "\n";
    return 2;
  }
  return (timeouts == 0 && mismatches == 0 && complete) ? 0 : 1;
}

#ifndef HARNESS_NO_XRT
// Destroying the last handle to an in-flight run aborts the process before it
// can write its output, so a run (or runlist) that did not complete is leaked.
template <class R> void leak_in_flight(const R &r) { new R(r); }

// Time one dispatch of `entry`: start() until wait(timeout) returns. A run
// that ends in any state but completed or timed out throws.
inline DispatchResult timed_dispatch(xrt::run &r, const std::string &entry,
                                     int timeout_ms) {
  auto t = std::chrono::steady_clock::now();
  r.start();
  ert_cmd_state state;
  try {
    state = r.wait(std::chrono::milliseconds(timeout_ms));
  } catch (...) {
    leak_in_flight(r);
    throw;
  }
  double us = us_since(t);
  if (state != ERT_CMD_STATE_COMPLETED)
    leak_in_flight(r);
  if (state != ERT_CMD_STATE_COMPLETED && state != ERT_CMD_STATE_TIMEOUT)
    throw std::runtime_error(entry + " ended in state " +
                             std::to_string(state));
  return {us, state == ERT_CMD_STATE_COMPLETED};
}

// Time one runlist dispatch: execute() until wait(timeout) returns; wait()
// throws on any end but completion.
inline DispatchResult timed_runlist(xrt::runlist &l, int timeout_ms) {
  auto t = std::chrono::steady_clock::now();
  l.execute();
  std::cv_status st;
  try {
    st = l.wait(std::chrono::milliseconds(timeout_ms));
  } catch (...) {
    leak_in_flight(l);
    throw;
  }
  double us = us_since(t);
  bool done = st == std::cv_status::no_timeout;
  if (!done)
    leak_in_flight(l);
  return {us, done};
}

inline std::optional<xrt::ext::kernel> try_kernel(xrt::hw_context &context,
                                                  const std::string &entry) {
  try {
    return xrt::ext::kernel(context, entry);
  } catch (...) {
    return std::nullopt;
  }
}

// Dispatch main:init on `context`, if the overlay has one.
inline void run_init(xrt::hw_context &context,
                     const std::function<void(xrt::run &)> &bind,
                     int timeout_ms) {
  auto init = try_kernel(context, "main:init");
  if (!init)
    return;
  xrt::run run(*init);
  bind(run);
  if (!timed_dispatch(run, "main:init", timeout_ms).completed)
    throw std::runtime_error("main:init did not complete");
}

// A throwaway context and main:init first, so the timed context is not the
// cold first one.
inline void prime_context(xrt::device &device, const xrt::elf &overlay,
                          const std::function<void(xrt::run &)> &bind,
                          int timeout_ms) {
  xrt::hw_context throwaway(device, overlay);
  run_init(throwaway, bind, timeout_ms);
}

// One xrt::run per entry, created on first use and restarted after that. A
// fresh run per dispatch would get the previous run's PDI buffer address back
// (since XRT 2.23 a run owns its PDI buffers), and the firmware skips a
// load_pdi that repeats the last address. A fresh run's first start() also
// syncs all its buffers, which the timer would count.
struct RunPool {
  xrt::hw_context &context;
  std::function<void(xrt::run &)> bind;
  int timeout_ms;
  std::map<std::string, xrt::ext::kernel> kernels;
  std::map<std::string, xrt::run> runs;

  RunPool(xrt::hw_context &context, std::function<void(xrt::run &)> bind,
          int timeout_ms)
      : context(context), bind(std::move(bind)), timeout_ms(timeout_ms) {}

  // _clr is absent when the entry has no teardown (fused_cp).
  void load(const Entries &entries) {
    load_entry(entries.before, true);
    load_entry(entries.run, true);
    load_entry(entries.after, false);
  }
  void load_entry(const std::string &entry, bool required) {
    if (entry.empty() || has(entry))
      return;
    if (auto kernel = try_kernel(context, entry))
      kernels.emplace(entry, *kernel);
    else if (required)
      throw std::runtime_error("no entry " + entry + " in the ELF");
  }
  bool has(const std::string &entry) const { return kernels.count(entry); }
  DispatchResult dispatch(const std::string &entry) {
    auto [it, fresh] = runs.try_emplace(entry, kernels.at(entry));
    if (fresh && entry != "main:nop")
      bind(it->second);
    return timed_dispatch(it->second, entry, timeout_ms);
  }
};

// Dispatch variant v's entries for configuration i, the untimed parts around
// the timed one. `timed` replaces the timed dispatch (l<K>'s runlist).
inline void
dispatch_entries(Bench &bench, RunPool &runs, const Variant &v, int i,
                 const Entries &entries, const Streams &streams,
                 const std::function<DispatchResult()> &timed = {}) {
  const std::string configuration = v.configures() ? std::to_string(i) : "";
  auto part = [&](const std::string &entry, const std::string &stream,
                  const std::string &configured) {
    if (!entry.empty() && runs.has(entry))
      bench.measure(stream, [&] { return runs.dispatch(entry); }, configured);
  };
  part(entries.before, streams.cfg, configuration);
  bench.measure(
      streams.run, [&] { return timed ? timed() : runs.dispatch(entries.run); },
      entries.before.empty() ? configuration : "");
  part(entries.after, streams.clr, "");
}
#endif

#endif // HARNESS_H
