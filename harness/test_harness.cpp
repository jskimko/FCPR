// Offline tests of harness.h. Run by `make -C harness test`.
#define HARNESS_NO_XRT
#include "harness.h"
#include <cassert>
#include <map>
#include <set>

static std::vector<Variant> variants_of(const std::string &spec) {
  Config c;
  c.variants = spec;
  return parse_variants(c);
}

// Over many passes of a schedule: the configurations applied, in dispatch
// order, alternate in parity; every configuring variant covers every
// configuration it may start on.
static void check_schedule(const std::string &spec, unsigned seed, int num) {
  auto variants = variants_of(spec);
  Schedule schedule(num, seed);
  std::vector<int> merged;
  std::map<int, std::set<int>> starts;
  for (int p = 0; p < 40; p++) {
    auto order = schedule.dispatches(variants, p);
    assert((int)order.size() == num * (int)variants.size());
    for (auto [v, c] : order) {
      assert(c >= 1 && c <= num);
      if (variants[v].configures()) {
        merged.push_back(c);
        starts[v].insert(c);
      }
    }
  }
  for (size_t i = 1; i < merged.size(); i++)
    assert(merged[i] % 2 != merged[i - 1] % 2);
  if (!seed && variants.size() > 1) // a fixed variant order may pin a parity
    return;
  for (auto &[v, s] : starts)
    if ((int)s.size() != num) {
      fprintf(stderr, "%s seed %u: %s starts on %zu configs\n", spec.c_str(),
              seed, variants[v].token.c_str(), s.size());
      assert(false);
    }
}

int main() {
  for (unsigned seed : {0u, 1u, 7u, 24u}) {
    check_schedule("full", seed, 8);
    check_schedule("full,parts,nop", seed, 8);
    check_schedule("o,e", seed, 8);
    check_schedule("nop,l1,l2,l4,l16,l64,l322", seed, 8);
    check_schedule(
        "cfg,nop,t1024_w_blk_x0y2,t1024_mw_blk_x7y5,t1024_bw_blk_x0y5", seed,
        8);
  }
  // the design's run line parses; --pad, --cap and --samples are ignored
  {
    const char *argv[] = {"host",      "8",       "--cols", "4",     "--pad",
                          "0",         "--model", "union",  "--cap", "32",
                          "--samples", "s.txt",   "--tag",  "_x"};
    Config c = parse_args(std::size(argv), argv);
    assert(c.num == 8 && c.cols == 4 && c.tag == "_x");
  }
  // seed 0, full alone: 1..NUM every pass
  {
    Schedule s(8, 0);
    auto variants = variants_of("full");
    for (int p = 0; p < 3; p++) {
      auto order = s.dispatches(variants, p);
      for (int i = 0; i < 8; i++)
        assert(order[i].configuration == i + 1);
    }
  }
  // parse_variants: defaults and tokens
  {
    Config c;
    c.data_entry = 1;
    assert(parse_variants(c)[0].kind == "parts");
    c = Config();
    c.cfg_entry = 1;
    assert(parse_variants(c)[0].kind == "cfg");
    c = Config();
    c.empty_entry = 1;
    assert(parse_variants(c)[0].kind == "nop");
    assert(parse_variants(Config())[0].kind == "full");
    // t: named by its token; configures like cfg
    auto ts = variants_of("t1024_mw_blk_x7y5,t8_w_blk_x0y2");
    assert(ts[0].kind == "t" && ts[0].token == "t1024_mw_blk_x7y5" &&
           ts[0].configures() && ts[1].kind == "t");
    // l<K>: K empty entries in one runlist; configures nothing
    auto l = variants_of("l322,nop")[0];
    assert(l.kind == "l" && l.runlist_size == 322 && !l.configures());
    // o: one image load; it configures (its image has configuration i's
    // parity); e configures nothing
    auto o = variants_of("o,e");
    assert(o[0].kind == "o" && o[0].configures() && !o[1].configures());
    assert(streams_of(o[0], false).run == "o" &&
           streams_of(o[0], false).cfg == "o:cfg" &&
           streams_of(o[0], true).run == "run");
  }
  // entries_of: a variant's entries around a configuration's base entry
  {
    Entries parts = entries_of(variants_of("parts")[0], "main:config_3");
    assert(parts.before == "main:config_3_cfg" &&
           parts.run == "main:config_3_data" &&
           parts.after == "main:config_3_clr");
    Entries t = entries_of(variants_of("t8_w_blk_x0y2")[0], "main:sequence");
    assert(t.before.empty() && t.run == "main:sequence_t8_w_blk_x0y2" &&
           t.after == "main:sequence_clr");
    assert(entries_of(variants_of("l4")[0], config_entry(3)).run == "main:nop");
    assert(entries_of(variants_of("o")[0], config_entry(3)).run ==
           "main:config_3_o");
  }

  // Engine: a mismatch at timed pass 1, config 3 marks only that dispatch's
  // rows and exits 1; without it the run exits 0.
  for (bool plant : {false, true}) {
    Config cfg;
    cfg.num = 4;
    cfg.warmup = 1;
    cfg.iters = 3;
    cfg.raw_path = "test_harness_raw.csv";
    auto variants = variants_of("full");
    int rc = run_engine(
        cfg, variants, nullptr,
        [&](Bench &bench, const Variant &, const Streams &streams, int i) {
          bench.measure(streams.cfg, [] { return DispatchResult{1.0}; });
          bench.measure(
              streams.run, [&] { return DispatchResult{10.0 + i}; },
              std::to_string(i));
          bench.check([&] { return !(plant && bench.pass() == 1 && i == 3); });
        });
    assert(rc == (plant ? 1 : 0));
    std::ifstream f(cfg.raw_path);
    std::string line;
    std::getline(f, line);
    assert(line == "pass,step,stream,us,completed,checked,ok,cfgs");
    int rows = 0, bad = 0, runs = 0;
    while (std::getline(f, line)) {
      rows++;
      if (line.find(",run,") != std::string::npos)
        runs++;
      if (line.find(",1,1,0,") != std::string::npos) { // completed checked !ok
        bad++;
        assert(line.rfind("1,3,", 0) == 0); // pass 1, step 3 (config 3)
      }
    }
    assert(rows == 2 * 4 * (1 + 3)); // (cfg, run) x 4 x 4 passes
    assert(runs == 4 * 4);
    assert(bad == (plant ? 2 : 0)); // the cfg and run rows of one dispatch
  }
  std::remove("test_harness_raw.csv");

  // Engine: a wrong output in a warm-up pass fails the invocation too.
  {
    Config cfg;
    cfg.num = 4;
    int rc = run_engine(
        cfg, variants_of("full"), nullptr,
        [&](Bench &bench, const Variant &, const Streams &streams, int) {
          bench.measure(streams.run, [] { return DispatchResult{1.0}; });
          bench.check([&] { return bench.pass() >= 0; });
        });
    assert(rc == 1);
  }

  // Engine: a timed dispatch that times out (the 6th: 4 in the warm-up pass,
  // then timed pass 0, step 2) is the last one; nothing after it is
  // dispatched or checked, it is a timeout and not also a mismatch, and the
  // exit status is 1. The _clr part is dispatched as dispatch_entries does.
  {
    Config cfg;
    cfg.num = 4;
    int run_dispatches = 0, clr_dispatches = 0, checks = 0;
    std::ostringstream result;
    std::streambuf *stdout_buffer = std::cout.rdbuf(result.rdbuf());
    int rc = run_engine(
        cfg, variants_of("full"), nullptr,
        [&](Bench &bench, const Variant &, const Streams &streams, int) {
          bench.measure(streams.run, [&] {
            run_dispatches++;
            return DispatchResult{1.0, run_dispatches != 6};
          });
          bench.measure(streams.clr, [&] {
            clr_dispatches++;
            return DispatchResult{1.0};
          });
          bench.check([&] {
            checks++;
            return true;
          });
        });
    std::cout.rdbuf(stdout_buffer);
    std::cout << result.str();
    assert(rc == 1 && run_dispatches == 6 && clr_dispatches == 5 &&
           checks == 5);
    assert(result.str().find(" timeouts=1 mismatches=0 ") != std::string::npos);
  }

  std::puts("test_harness: OK");
  return 0;
}
