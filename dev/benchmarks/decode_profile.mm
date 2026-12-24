// Per-kernel GPU time attribution for the production executor.
//
//   decode-profile METALLIB MODEL_ROOT [--prompt-tokens N] [--cycles K] [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16]
//                  [--state-format fp32|bf16] [--weights original|auto] [--expert-memory auto|off|SIZE]
//                  [--ple-memory auto|off|SIZE]
//                  [--dispatch-list FILE] [--verify-rows auto|all] [--step-rows T] [--attribute on|off]
//                  [--census on|off] [--census-cycles N] [--plain R] [--experts on|off] [--chat-tokens FILE]
//                  [--warmups on|off] [--warmup-widths N] [--serving-check on|off]
//   decode-profile METALLIB MODEL_ROOT --images HxW[,HxW...] [--cycles K]
//
// Drives the real model runtime with Metal dispatch profiling enabled, so
// every dispatch of a prefill command and B1 through B4 DFlash cycles
// is replayed as its own command and attributed to its pipeline.
// The fused (unprofiled) GPU time of the same work is reported alongside, so
// the gap between the sum of parts and the fused command shows how much a
// cycle pays in dispatch boundaries rather than kernel work. --dispatch-list
// writes the attributed cycles' dispatches in order, one line each: index,
// pipeline and GPU microseconds, B1's to FILE and Bn's to FILE.Bn. A lane
// whose answer ends begins it again between cycles, untimed. --prompt FILE[,FILE...] takes each lane's prompt
// from a file of token ids, lane i the (i mod n)th of n files, as a served
// width's lanes read different text; --widths N profiles B1 through BN.
// --step-rows has every decode step take T rows (at most 16 and at least one
// a lane, within a step's rows: RuntimeInstrumentation::forceStepRows), for
// the cost of a step by its rows; --lane-rows R has every width's steps take
// R rows a lane; --attribute off times the fused cycles alone and the
// prompt's fused prefill. --answer-tokens takes at least two tokens and
// sizes each lane's pages too. --census on adds each width's fused census:
// --census-cycles N (8) cycles are captured, with their routed experts, and
// each pipeline's dispatches of a cycle, in order and nothing else, run as
// one command (3 times, the median), cycle by cycle: what that pipeline's
// dispatches take back to back inside a command, where a dispatch waits for
// the one before it, as in the cycle, against their replay as commands of
// their own, which adds a command's start to every dispatch; each whole
// captured cycle runs too, against the fused cycle (printCensus). Its
// commands write the lanes' rows and states again (the same dispatches over
// the same buffers), so the widths after it run on disturbed states: give
// it one width a run. --plain R makes every decode step a plain step
// (RuntimeInstrumentation::skipDraft): no draft, each lane R rows that all
// hold its anchor, its row a step (R = 1, another engine's plain decode
// step) or copied down a chain (more, another engine's verify of copied
// tokens); --step-rows and --lane-rows give way to it. --experts on runs
// one more cycle a width that copies each MoE visit's selection and prints
// the mean distinct routed experts a visit. --serving-check on (with
// --warmups on) begins serving after the start's warmups, as a start that is
// Ready does (MetalBackend::beginServing), then runs a cycle of every step's
// rows of every width up to --widths, a row a lane to a verify block a lane,
// up to a step's most rows (ExecutionLimits::stepRows), and prints each step
// that created pipelines while serving (the backend logs each with its
// creation time): the kernels a cycle runs that the start's warmups did not
// create, any of which fails the check (exit 1). --warmup-widths N warms the widths up to N
// a start measures alone, as a start whose memory affords N widths does (Bootstrap), and
// creates the rest's pipelines with no step run, as that start does
// (Runtime::prepareDecodeBatch), the rest joining while serving. --block-plans on has a streamed-expert
// target's cycles plan a draft's block a lane at their floor
// (RuntimeInstrumentation::planBlocks), for what the larger class's kernels
// cost a cycle. --expert-memory and --ple-memory hold a MoE target's routed
// experts and a PLE table as plouf serve's do (tools/LoadOptions.hpp):
// auto, the default, as serve's memory plan holds them on this Mac
// (tools::planStreamedParts), off whole, a SIZE through a store of SIZE.
// Its chat and counting requests are built in in the Qwen families' tokens and Flint's; --chat-tokens FILE gives
// them in a model's own, as `python -m dev.benchmarks.chat_prompts decode-profile MODEL_ROOT FILE` renders them
// with its tokenizer and chat template (make benchmark-decode-profile passes it where they are not the built-in
// ones). Another family's model without it (Inkling's), or a prompt token outside the model's vocabulary, is
// refused before Metal opens.
// With --images it profiles the vision encoder instead, loading only the
// model's vision role: K encodes of a synthetic image per patch grid (height
// x width in patches), fused and then attributed.

#include "metal/abi/HyperConnection.h"
#include "metal/abi/Trellis.h"
#include "metal/abi/TrellisMoe.h"
#include "metal/abi/MoE.h"
#include "benchmarks/ExpertRouting.hpp"
#include "engine/Types.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/PageStorage.hpp"
#include "ops/Vision.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/ExpertStore.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "engine/MemoryGovernor.hpp"
#include "model/QwenState.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <chrono>
#include <dlfcn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

using namespace plouf;
using namespace plouf::engine;
using benchmark::Routing;
using benchmark::routingOf;
using metal::BackendInstrumentation;

namespace {

struct Attribution final {
  uint64_t dispatches = 0;
  double gpuSeconds = 0.0;
};

using Table = std::map<std::string, Attribution>;

void accumulate(Table &table, std::span<const metal::DispatchTiming> timings) {
  for (const metal::DispatchTiming &timing : timings) {
    Attribution &entry = table[timing.pipelineName];
    ++entry.dispatches;
    entry.gpuSeconds += timing.gpuSeconds;
  }
}

// `fusedGpuSeconds` is already per unit of work; the table accumulated
// `divisor` units.
void print(const std::string &title, const Table &table, double divisor,
           double fusedGpuSeconds) {
  std::vector<std::pair<std::string, Attribution>> rows(table.begin(),
                                                        table.end());
  std::sort(rows.begin(), rows.end(), [](const auto &left, const auto &right) {
    return left.second.gpuSeconds > right.second.gpuSeconds;
  });
  double total = 0.0;
  uint64_t dispatches = 0;
  for (const auto &[_, entry] : rows) {
    total += entry.gpuSeconds;
    dispatches += entry.dispatches;
  }
  std::printf("\n== %s: %.2f ms fused, %.2f ms as %llu separate dispatches ==\n",
              title.c_str(), fusedGpuSeconds * 1e3, total * 1e3 / divisor,
              static_cast<unsigned long long>(dispatches / divisor));
  std::printf("%-44s %9s %10s %6s\n", "pipeline", "count", "gpu_ms", "share");
  for (const auto &[name, entry] : rows) {
    std::printf("%-44s %9.1f %10.3f %5.1f%%\n", name.c_str(),
                entry.dispatches / divisor, entry.gpuSeconds * 1e3 / divisor,
                entry.gpuSeconds / total * 100.0);
  }
}

// "e1 e2-4 e5-8 e9-16 e17+": a routing's mean experts a visit by their routes.
std::string routesHistogram(const Routing &routing) {
  char text[128];
  std::snprintf(text, sizeof text, "%.2f/%.2f/%.2f/%.2f/%.2f", routing.byRoutes[0], routing.byRoutes[1],
                routing.byRoutes[2], routing.byRoutes[3], routing.byRoutes[4]);
  return text;
}

// The routed experts of a cycle (--experts on).
void printExperts(const std::string &title, const Routing &routing) {
  if (!routing.visits) {
    std::printf("%s routed experts: no MoE visit\n", title.c_str());
    return;
  }
  std::printf("%s routed experts: %zu visits of %u rows, %u a row: %.2f distinct experts a visit, %.3f of its "
              "routes; experts a visit of 1/2-4/5-8/9-16/17+ routes %s\n",
              title.c_str(), routing.visits, routing.rows, routing.topK, routing.distinct,
              routing.distinct / (double(routing.rows) * routing.topK), routesHistogram(routing).c_str());
}

// The fused census of `cycles` captured cycles (--census on, --census-cycles):
// each pipeline's dispatches of a cycle, in order and alone, run as one
// command kCensusRounds times, the median, cycle by cycle; the whole cycle
// alike. A line a pipeline, the most time first: its dispatches a cycle, us a
// dispatch and ms a cycle, the median over the cycles and their least and
// most, and, where cycles were attributed (`attributed` of them in
// `replayed`), its replayed us a dispatch and how many times the fused us
// that is. A pipeline of an indirect grid (~), such as a MoE expert pass,
// reads the grid and the tables of the cycle's last dispatch that wrote them
// when its dispatches run alone, so its line is its last visit's routing, not
// each visit's. Each cycle's routed experts head the lines (routingOf).
constexpr uint32_t kCensusRounds = 3;
void printCensus(metal::MetalBackend &backend, const std::string &title,
                 const std::vector<std::vector<metal::CapturedCommand>> &cycles,
                 const std::vector<Routing> &routing, const Table &replayed, uint32_t attributed,
                 double fusedGpuSeconds) {
  const auto median = [&](std::span<const metal::ComputeDispatch> dispatches) {
    std::vector<double> seconds;
    for (uint32_t round = 0; round < kCensusRounds; ++round)
      seconds.push_back(backend.submitCommandAsync(dispatches).wait().gpuSeconds);
    std::sort(seconds.begin(), seconds.end());
    return seconds[kCensusRounds / 2];
  };
  // The median and the least and most of values a cycle.
  struct Spread {
    double median = 0.0, least = 0.0, most = 0.0;
  };
  const auto spread = [](std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return Spread{values[values.size() / 2], values.front(), values.back()};
  };
  struct Line {
    std::vector<double> seconds;
    std::vector<double> dispatches;
    bool indirect = false;
    std::vector<double> same;
  };
  std::map<std::string, Line> lines;
  std::vector<double> wholes, sums;
  size_t dispatches = 0;
  for (const std::vector<metal::CapturedCommand> &commands : cycles) {
    std::vector<metal::ComputeDispatch> all;
    for (const metal::CapturedCommand &command : commands)
      all.insert(all.end(), command.dispatches.begin(), command.dispatches.end());
    dispatches = all.size();
    std::map<std::string, std::vector<metal::ComputeDispatch>> byPipeline;
    for (const metal::ComputeDispatch &dispatch : all) byPipeline[dispatch.pipelineName].push_back(dispatch);
    double sum = 0.0;
    for (const auto &[name, own] : byPipeline) {
      Line &line = lines[name];
      line.seconds.push_back(median(own));
      line.dispatches.push_back(double(own.size()));
      line.indirect = line.indirect || std::ranges::any_of(own, [](const metal::ComputeDispatch &dispatch) {
                        return static_cast<bool>(dispatch.indirectThreadgroups.buffer);
                      });
      sum += line.seconds.back();
      // PLOUF_CENSUS_SAME: the same dispatches again, each the pipeline's first, so that its weights stay in cache.
      if (std::getenv("PLOUF_CENSUS_SAME") && own.size() > 8 && !line.indirect)
        line.same.push_back(median(std::vector<metal::ComputeDispatch>(own.size(), own.front())));
    }
    sums.push_back(sum);
    wholes.push_back(median(all));
  }
  // PLOUF_PRELOAD_LAB : chaque cycle capture rejoue en entier, bras entrelaces dans un ordre tournant.
  if (std::getenv("PLOUF_PRELOAD_LAB")) {
    struct Arm { const char *name; metal::Preload set; };
    std::vector<Arm> arms = {{"serie", {}}, {"serie bis", {}}, {"barrieres", {1}}};
    // PLOUF_PRELOAD_ARMS="octets/us:masque,..."
    static std::vector<std::string> names; names.reserve(64);
    if (const char *text = std::getenv("PLOUF_PRELOAD_ARMS")) {
      std::istringstream in(text); std::string one;
      while (std::getline(in, one, ',')) { metal::Preload set{2}; std::sscanf(one.c_str(), "%u:%u", &set.bytes, &set.shorts); if (!set.bytes) set.mode = 3; names.push_back(one); arms.push_back({names.back().c_str(), set}); }
    }
    std::vector<std::vector<double>> times(arms.size());
    const int rounds = 9;
    for (const auto &commands : cycles) {
      std::vector<metal::ComputeDispatch> all;
      for (const auto &command : commands) all.insert(all.end(), command.dispatches.begin(), command.dispatches.end());
      std::vector<std::vector<double>> own(arms.size());
      for (int r = 0; r < rounds; ++r)
        for (size_t k = 0; k < arms.size(); ++k) {
          const size_t a = (k * (r % 2 ? arms.size() - 1 : 1) + size_t(r)) % arms.size();
          metal::preload() = arms[a].set;
          own[a].push_back(backend.submitCommandAsync(all).wait().gpuSeconds * 1e3);
        }
      metal::preload() = {};
      for (size_t a = 0; a < arms.size(); ++a) { std::sort(own[a].begin(), own[a].end()); times[a].push_back(own[a][rounds / 2]); }
    }
    std::printf("\n== prechargement : %zu cycles, medianes de %d tours ==\n", cycles.size(), rounds);
    for (size_t a = 0; a < arms.size(); ++a) {
      double mean = 0, delta = 0, square = 0; const double n = double(cycles.size());
      for (size_t c = 0; c < cycles.size(); ++c) { const double d = times[a][c] - times[0][c]; mean += times[a][c] / n; delta += d / n; square += d * d; }
      std::printf("%-14s %8.3f ms  ecart %+7.3f +- %.3f ms\n", arms[a].name, mean, delta,
                  1.96 * std::sqrt(std::max(0.0, square / n - delta * delta) / std::max(1.0, n - 1)));
    }
    return;
  }
  const Spread whole = spread(wholes), sum = spread(sums);
  std::printf("\n== %s fused census: %zu cycles of %zu dispatches; the cycle %.2f ms fused, %.2f ms as a captured "
              "cycle (%.2f-%.2f), %.2f ms as each pipeline alone ==\n",
              title.c_str(), cycles.size(), dispatches, fusedGpuSeconds * 1e3, whole.median * 1e3, whole.least * 1e3,
              whole.most * 1e3, sum.median * 1e3);
  if (!routing.empty() && routing.front().visits) {
    std::printf("routed experts a visit, cycle by cycle, distinct and by their routes 1/2-4/5-8/9-16/17+:\n");
    for (const Routing &cycle : routing)
      std::printf("  %zu visits of %u rows, %u a row: %.2f (%s)\n", cycle.visits, cycle.rows, cycle.topK,
                  cycle.distinct, routesHistogram(cycle).c_str());
  }
  std::vector<std::pair<std::string, Spread>> order;
  for (const auto &[name, line] : lines)
    if (line.seconds.size() == cycles.size()) order.emplace_back(name, spread(line.seconds));
  std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) { return a.second.median > b.second.median; });
  std::printf("%-44s %6s %10s %9s %9s %9s %11s %7s\n", "pipeline", "count", "fused_us", "fused_ms", "least_ms",
              "most_ms", "replayed_us", "ratio");
  for (const auto &[name, time] : order) {
    const Line &line = lines.at(name);
    const double count = spread(line.dispatches).median, each = time.median * 1e6 / count;
    const std::string label = name + (line.indirect ? " ~" : "");
    std::printf("%-44s %6.0f %10.2f %9.3f %9.3f %9.3f", label.c_str(), count, each, time.median * 1e3,
                time.least * 1e3, time.most * 1e3);
    const auto found = replayed.find(name);
    if (attributed && found != replayed.end() && found->second.dispatches) {
      const double replayedEach = found->second.gpuSeconds * 1e6 / double(found->second.dispatches);
      std::printf(" %11.2f %7.2f", replayedEach, replayedEach / each);
    }
    if (!line.same.empty()) std::printf(" same_weights_ms %.3f", spread(line.same).median * 1e3);
    std::printf("\n");
  }
}

// PLOUF_HYPER_LAB: the hyper-connection mixes of a captured cycle alone (norm, down, up: three dispatches a mix), in
// the cycle's order on its own weights and buffers, as they are and with their dependences cut (a projection's input
// bound to another buffer: what overlapping the two would leave, its values wrong), and with part of the weights read
// ahead under the norm. Medians of interleaved rounds, us a mix.
void hyperLab(metal::MetalBackend &backend, const std::vector<metal::CapturedCommand> &commands) {
  std::vector<metal::ComputeDispatch> all;
  for (const auto &command : commands) all.insert(all.end(), command.dispatches.begin(), command.dispatches.end());
  std::vector<std::array<metal::ComputeDispatch, 3>> mixes;
  std::map<std::string, uint32_t> kinds;
  for (size_t i = 0; i + 2 < all.size(); ++i)
    if (all[i].pipelineName.starts_with("hyper_connection_") && all[i].pipelineName.find("norm") != std::string::npos &&
        all[i + 1].pipelineName.starts_with("gguf_matrix_l") && all[i + 2].pipelineName.starts_with("gguf_matrix_u")) {
      mixes.push_back({all[i], all[i + 1], all[i + 2]});
      ++kinds[all[i].pipelineName];
    }
  for (const auto &[name, count] : kinds) std::printf("lab: %u mixes start with %s\n", count, name.c_str());
  for (const auto &d : mixes[1]) {
    std::printf("lab: %-44s grid %llu %llu %llu threads %llu, constants", d.pipelineName.c_str(),
                (unsigned long long)d.threadgroups.x, (unsigned long long)d.threadgroups.y,
                (unsigned long long)d.threadgroups.z, (unsigned long long)d.threadsPerThreadgroup.x);
    for (uint32_t c : d.constants) std::printf(" %u", c);
    std::printf(", buffers");
    for (const auto &b : d.buffers) std::printf(" %u:%llu", b.index, (unsigned long long)b.buffer.sizeBytes());
    std::printf("\n");
  }
  metal::MetalBuffer other = backend.allocateBuffer(1 << 20, metal::BufferStorage::Shared, "hyper lab");
  metal::MetalBuffer wide = backend.allocateBuffer(64 << 20, metal::BufferStorage::Shared, "hyper lab wide");
  uint32_t next = 0;
  metal::MetalBuffer sink = backend.allocateBuffer(1 << 12, metal::BufferStorage::Shared, "hyper lab sink");
  const auto rebound = [&](metal::ComputeDispatch d, uint32_t index) {
    for (auto &b : d.buffers) if (b.index == index) b.buffer = other;
    return d;
  };
  const auto touch = [&](const metal::ComputeDispatch &d, uint32_t kib) {
    metal::ComputeDispatch t;
    t.pipelineName = "hyper_lab_touch";
    for (const auto &b : d.buffers) if (b.index == 1) t.buffers.push_back({0, b.buffer});
    t.buffers.push_back({1, sink});
    t.threadgroups = {kib / 16, 1, 1};
    t.threadsPerThreadgroup = {256, 1, 1};
    return t;
  };
  std::vector<std::pair<std::string, std::vector<metal::ComputeDispatch>>> variants;
  const auto add = [&](const char *name, auto make) {
    std::vector<metal::ComputeDispatch> own;
    for (const auto &m : mixes) for (auto &d : make(m)) own.push_back(std::move(d));
    variants.emplace_back(name, std::move(own));
  };
  using List = std::vector<metal::ComputeDispatch>;
  using Mix = std::array<metal::ComputeDispatch, 3>;
  add("as it is: norm, down, up", [](const Mix &m) { return List{m[0], m[1], m[2]}; });
  add("norm alone", [](const Mix &m) { return List{m[0]}; });
  add("down alone", [](const Mix &m) { return List{m[1]}; });
  add("up alone", [](const Mix &m) { return List{m[2]}; });
  add("bound: down does not wait for the norm", [&](const Mix &m) { return List{m[0], rebound(m[1], 0), m[2]}; });
  add("bound: up does not wait for the down", [&](const Mix &m) { return List{m[0], m[1], rebound(m[2], 0)}; });
  const auto apart = [&](metal::ComputeDispatch d, std::initializer_list<uint32_t> writes) {
    // Every small buffer it writes in a place of its own, so that nothing orders it after another.
    for (auto &b : d.buffers)
      for (uint32_t w : writes)
        if (b.index == w) b.buffer = backend.view(wide, (next++ % 64) << 20, 1 << 20);
    return d;
  };
  add("bound: nothing waits at all", [&](const Mix &m) {
    return List{apart(m[0], {0, 3, 4, 6, 7}), apart(m[1], {0, 4, 5, 6}), apart(m[2], {0, 4, 5, 6, 7})};
  });
  // Arrangements the kernels already have: the norm's rows two a threadgroup, the down's K in more or fewer parts.
  static std::deque<std::array<uint8_t, 64>> payloads;
  const auto paired = [](metal::ComputeDispatch d) {
    if (const size_t at = d.pipelineName.find("streams1"); at != std::string::npos) {
      d.pipelineName.replace(at, 8, "streams2");
      d.threadgroups.y = (d.threadgroups.y + 1) / 2;
    }
    return d;
  };
  const auto split = [&](metal::ComputeDispatch d, uint32_t splits) {
    for (auto &b : d.bytes) {
      auto &copy = payloads.emplace_back();
      std::memcpy(copy.data(), b.data, b.sizeBytes);
      std::memcpy(copy.data() + 20, &splits, 4);
      b.data = copy.data();
    }
    d.threadgroups.y = splits;
    return d;
  };
  add("norm by pairs of rows", [&](const Mix &m) { return List{paired(m[0]), m[1], m[2]}; });
  for (uint32_t splits : {1u, 4u})
    add(("down in K parts: " + std::to_string(splits)).c_str(),
        [&](const Mix &m) { return List{m[0], split(m[1], splits), m[2]}; });
  add("as it is, again (control)", [](const Mix &m) { return List{m[0], m[1], m[2]}; });
  add("bound: neither waits (up still waits the norm)",
      [&](const Mix &m) { return List{m[0], rebound(m[1], 0), rebound(m[2], 0)}; });
  for (uint32_t kib : {256u, 512u, 768u, 1024u, 1536u})
    add(("down's weights read under the norm, KiB " + std::to_string(kib)).c_str(),
        [&](const Mix &m) { return List{touch(m[1], kib), m[0], m[1], m[2]}; });
  for (uint32_t kib : {256u, 512u, 1024u})
    add(("up's weights read under the norm, KiB " + std::to_string(kib)).c_str(),
        [&](const Mix &m) { return List{touch(m[2], kib), m[0], m[1], m[2]}; });
  std::vector<std::vector<double>> times(variants.size());
  for (uint32_t round = 0; round < 41; ++round)
    for (size_t k = 0; k < variants.size(); ++k) {
      const size_t v = round % 2 ? variants.size() - 1 - k : k;
      times[v].push_back(backend.submitCommandAsync(variants[v].second).wait().gpuSeconds * 1e6 / double(mixes.size()));
    }
  std::vector<double> gain;
  for (size_t v = 0; v < variants.size(); ++v) {
    gain.clear();
    for (size_t r = 1; r < times[v].size(); ++r) gain.push_back(times[v][r] - times[0][r]);
    std::sort(gain.begin(), gain.end());
    std::vector<double> t(times[v].begin() + 1, times[v].end());
    std::sort(t.begin(), t.end());
    std::printf("lab: %-52s %7.2f us a mix, %+6.2f (10th %+.2f, 90th %+.2f)\n", variants[v].first.c_str(), t[t.size() / 2],
                gain[gain.size() / 2], gain[gain.size() / 10], gain[gain.size() * 9 / 10]);
  }
}

// The GPU's DRAM read bandwidth as the power controller's histogram has it (IOReport, PMP / DCS BW / AGX RD: 4 GB/s
// bins, biased toward busy time): compared between loads of one rhythm alone, never read as an absolute.
class DramMeter {
public:
  DramMeter() {
    void *lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
    const auto load = [&](auto &fn, const char *name) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name)); };
    CFMutableDictionaryRef (*channels)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
    void *(*subscribe)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
    load(channels, "IOReportCopyChannelsInGroup");
    load(subscribe, "IOReportCreateSubscription");
    load(sample_, "IOReportCreateSamples");
    load(delta_, "IOReportCreateSamplesDelta");
    load(name_, "IOReportChannelGetChannelName");
    load(count_, "IOReportStateGetCount");
    load(residency_, "IOReportStateGetResidency");
    subscription_ = subscribe(nullptr, channels(CFSTR("PMP"), CFSTR("DCS BW"), 0, 0, 0), &subscribed_, 0, nullptr);
  }
  CFDictionaryRef sample() const { return sample_(subscription_, subscribed_, nullptr); }
  double mean(CFDictionaryRef from, CFDictionaryRef to) const {
    NSDictionary *d = CFBridgingRelease(delta_(from, to, nullptr));
    double sum = 0, count = 0;
    for (NSDictionary *c in d[@"IOReportChannels"]) {
      CFDictionaryRef k = (__bridge CFDictionaryRef)c;
      if (![(__bridge NSString *)name_(k) isEqualToString:@"AGX RD"]) continue;
      for (int i = 0; i < count_(k); ++i) {
        const double n = double(residency_(k, i));
        sum += n * (4.0 * i + 2.0);
        count += n;
      }
    }
    return count ? sum / count : 0.0;
  }

private:
  void *subscription_ = nullptr;
  CFMutableDictionaryRef subscribed_ = nullptr;
  CFDictionaryRef (*sample_)(void *, CFMutableDictionaryRef, CFTypeRef);
  CFDictionaryRef (*delta_)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
  CFStringRef (*name_)(CFDictionaryRef);
  int (*count_)(CFDictionaryRef);
  int64_t (*residency_)(CFDictionaryRef, int);
};

using Sized = std::vector<std::pair<metal::ComputeDispatch, double>>; // each with the bytes it needs
struct DramLoad { std::string name; Sized dispatches; bool known; };
// `f` times the bytes of `list`: dispatches left out evenly below 1, others of `pool` read again, half a cycle away,
// above it.
Sized scaled(const Sized &list, const Sized &pool, double f) {
  double got = 0;
  Sized out;
  if (f <= 1) {
    double due = 0;
    for (const auto &x : list) {
      due += x.second * f;
      if (got + x.second / 2 <= due) { out.push_back(x); got += x.second; }
    }
    return out;
  }
  double due = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    out.push_back(list[i]);
    due += list[i].second * (f - 1);
    const auto &again = pool[(i + pool.size() / 2) % pool.size()];
    if (got + again.second / 2 <= due) { out.push_back(again); got += again.second; }
  }
  return out;
}
// The loads in eighths of a cycle, an eighth every 2 ms, so that all have one rhythm, in rounds of shuffled order; a
// line a reading: the load, its bytes, the meter and the GPU's busy share.
void dramRounds(metal::MetalBackend &backend, const std::vector<DramLoad> &loads) {
  DramMeter meter;
  uint32_t seed = 12345;
  for (int round = 0; round < 8; ++round) {
    std::vector<size_t> order(loads.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (size_t i = order.size(); i > 1; --i) { seed = seed * 1664525u + 1013904223u; std::swap(order[i - 1], order[(seed >> 8) % i]); }
    for (size_t at : order) {
      const DramLoad &load = loads[at];
      std::vector<std::vector<metal::ComputeDispatch>> parts(8);
      double whole = 0, done = 0;
      for (const auto &x : load.dispatches) whole += x.second;
      for (const auto &x : load.dispatches) { parts[std::min<size_t>(7, size_t((done + x.second / 2) / whole * 8))].push_back(x.first); done += x.second; }
      for (int i = 0; i < 16; ++i) (void)backend.submitCommandAsync(parts[i % 8]).wait();
      CFDictionaryRef from = meter.sample();
      auto next = std::chrono::steady_clock::now();
      double busy = 0;
      for (int i = 0; i < 280; ++i) {
        busy += backend.submitCommandAsync(parts[i % 8]).wait().gpuSeconds;
        next += std::chrono::microseconds(2000);
        while (std::chrono::steady_clock::now() < next) {}
      }
      CFDictionaryRef to = meter.sample();
      std::printf("dramraw %d %s %d %.2f %.4f %.4f\n", round, load.name.c_str(), load.known, whole / 1e6, meter.mean(from, to), busy / 0.56);
    }
  }
}

// PLOUF_TRELLIS_LAB: a captured cycle's oQh projections alone (gguf_matrix_trellis_a_m16), on their own weights, as
// they are and with parts of their work taken out (kernels/decode/trellis_lab.metal), beside a pure read of the same
// weights in the same calls. Medians of interleaved rounds, ms a cycle.
void trellisLab(metal::MetalBackend &backend, const std::vector<metal::CapturedCommand> &commands) {
  using List = std::vector<metal::ComputeDispatch>;
  List real;
  for (const auto &command : commands)
    for (const auto &d : command.dispatches)
      if (d.pipelineName == "gguf_matrix_trellis_a_m16") real.push_back(d);
  struct Shape { uint32_t count = 0; double weights = 0, logical = 0, input = 0, other = 0, output = 0; };
  std::map<std::string, Shape> shapes;
  Shape total;
  metal::MetalBuffer sink = backend.allocateBuffer(1 << 12, metal::BufferStorage::Shared, "trellis lab sink");
  List reads;
  for (const auto &d : real) {
    GgufTrellisParams p;
    std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
    std::string name = std::to_string(p.input_size) + " ->";
    Shape one;
    one.count = 1;
    for (int i = 0; i < 3; ++i) {
      if (!p.cols[i]) continue;
      name += " " + std::to_string(p.cols[i]) + "@" + std::to_string(p.code[i] / 8.0).substr(0, 3);
      const double bytes = double(p.cols[i]) / 16 * p.input_size / 16 * p.code[i] * 4;
      const uint32_t loads = p.code[i] <= TrellisT3 ? 2 : p.code[i] == TrellisT5 ? 0 : 3;
      one.weights += bytes;
      // A unit's loads: 32 lanes by two quads by `loads` of 16 bytes (T5: 13/4 on average, a slot in four loading two
      // fine words).
      one.logical += double(p.cols[i]) / 16 * p.input_size / 64 * 64 * 16 * (loads ? loads : 3.25);
      one.input += double(p.cols[i]) / 16 * p.input_size * 2 * 16;
      one.other += p.input_size / 8.0 / 3 + p.cols[i] * 4.0 + p.cols[i] / 8.0;
      metal::ComputeDispatch t;
      t.pipelineName = "trellis_lab_touch";
      for (const auto &b : d.buffers) if (b.index == uint32_t(1 + 3 * i)) t.buffers.push_back({0, b.buffer});
      t.buffers.push_back({1, sink});
      t.threadgroups = {std::max<uint32_t>(1, uint32_t(bytes / 65536)), 1, 1};
      t.threadsPerThreadgroup = {256, 1, 1};
      reads.push_back(t);
    }
    one.output = 2.0 * p.rows * (p.cols[0] + p.cols[1] + p.cols[2]);
    name += ", splits " + std::to_string(p.splits) + ", rows " + std::to_string(p.rows);
    for (Shape *s : {&shapes[name], &total}) {
      s->count += 1; s->weights += one.weights; s->logical += one.logical; s->input += one.input;
      s->other += one.other; s->output += one.output;
    }
  }
  shapes["total"] = total;
  for (const auto &[name, s] : shapes)
    std::printf("trellis: %3u x %-58s weights %7.1f MB, loaded by threads %7.1f MB, input rows loaded %6.1f MB, signs "
                "and scales %.2f MB, output %.2f MB\n", s.count, name.c_str(), s.weights / 1e6, s.logical / 1e6,
                s.input / 1e6, s.other / 1e6, s.output / 1e6);
  double readBytes = 0;
  for (const auto &d : reads) readBytes += d.threadgroups.x * 65536.0;
  std::printf("trellis: the pure read takes %.1f MB in %zu calls\n", readBytes / 1e6, reads.size());
  std::vector<std::pair<std::string, List>> variants;
  const auto renamed = [&](const std::string &name) {
    List own = real;
    for (auto &d : own) d.pipelineName = name;
    return own;
  };
  variants.emplace_back("the kernel", real);
  variants.emplace_back("the kernel, again (control)", real);
  variants.emplace_back("pure read, same weights, same calls", reads);
  List apart = reads;
  for (size_t i = 0; i < apart.size(); ++i) apart[i].buffers[1].buffer = backend.view(sink, 16 * (i % 256), 16);
  variants.emplace_back("pure read, no order between calls", apart);
  const char *names[] = {"copy of the kernel", "decodes, multiplies nothing", "loads the words, decodes nothing",
                         "multiplies words not decoded", "no barrier in the fold", "walks no unit (fixed cost)",
                         "multiplies 8 rows, not 16"};
  for (int k = 0; k < 7; ++k) variants.emplace_back(names[k], renamed("trellis_lab_" + std::to_string(k)));
  for (int k = 0; k < 7; ++k)
    if (k != 5) variants.emplace_back(std::string(names[k]) + ", in cache", renamed("trellis_lab_cached_" + std::to_string(k)));
  // The outputs of the copies against the kernel's, bit for bit, call by call.
  // Each on the same input, put back between the two: an output may lie over it.
  for (const char *name : {"gguf_matrix_trellis_a_m16", "trellis_lab_0", "trellis_lab_6"}) {
    uint64_t moved = 0;
    uint64_t values = 0, different = 0, zeros = 0;
    for (const auto &d : real) {
      GgufTrellisParams p;
      std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
      const uint64_t n = uint64_t{p.rows} * p.out_stride;
      const uint16_t *out = nullptr;
      for (const auto &b : d.buffers) if (b.index == 10) out = static_cast<const uint16_t *>(b.buffer.contents());
      if (!out) continue;
      (void)backend.submitCommandAsync(List{d}).wait();
      const std::vector<uint16_t> want(out, out + n);
      metal::ComputeDispatch other = d;
      other.pipelineName = name;
      std::memset(const_cast<uint16_t *>(out), 0, n * 2);
      (void)backend.submitCommandAsync(List{other}).wait();
      for (uint64_t i = 0; i < n; ++i) { different += out[i] != want[i]; zeros += want[i] == 0; if (out[i] != want[i]) { const uint32_t a = uint32_t(want[i]) << 16, b = uint32_t(out[i]) << 16; float x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); if (moved++ < 3) std::printf("trellis:   %s call of K %u, value %llu: %g, then %g\n", name, p.input_size, (unsigned long long)i, x, y); } }
      values += n;
    }
    std::printf("trellis: %s against the kernel: %llu of %llu values differ (%llu zeros, %llu)\n", name,
                (unsigned long long)different, (unsigned long long)values, (unsigned long long)zeros, 0ull);
  }
  std::vector<std::vector<double>> times(variants.size());
  for (uint32_t round = 0; round < 41; ++round)
    for (size_t k = 0; k < variants.size(); ++k) {
      const size_t v = round % 2 ? variants.size() - 1 - k : k;
      times[v].push_back(backend.submitCommandAsync(variants[v].second).wait().gpuSeconds * 1e3);
    }
  for (size_t v = 0; v < variants.size(); ++v) {
    std::vector<double> t, gain;
    for (size_t r = 1; r < times[v].size(); ++r) { t.push_back(times[v][r]); gain.push_back(times[v][r] - times[0][r]); }
    std::sort(t.begin(), t.end());
    std::sort(gain.begin(), gain.end());
    std::printf("trellis: %-46s %6.3f ms, %+6.3f (10th %+.3f, 90th %+.3f)\n", variants[v].first.c_str(), t[t.size() / 2],
                gain[gain.size() / 2], gain[gain.size() / 10], gain[gain.size() * 9 / 10]);
  }
  if (!std::getenv("PLOUF_LAB_DRAM")) return;
  std::vector<double> volumes;
  for (const auto &d : reads) volumes.push_back(d.threadgroups.x * 65536.0);
  Sized known;
  for (size_t i = 0; i < reads.size(); ++i) known.push_back({reads[i], volumes[i]});
  std::vector<DramLoad> loads;
  for (double f : {0.90, 0.94, 0.97, 1.0, 1.03, 1.06, 1.08, 1.10, 1.15}) loads.push_back({"known", scaled(known, known, f), true});
  for (const char *slow : {"trellis_lab_touch_slow", "trellis_lab_touch_slower"})
    for (double f : {1.0, 1.08}) {
      Sized own = scaled(known, known, f);
      for (auto &x : own) x.first.pipelineName = slow;
      loads.push_back({slow, own, true});
    }
  const auto same = [&](const List &list) {
    Sized own;
    for (const auto &d : list) {
      GgufTrellisParams p;
      std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
      double bytes = 0;
      for (int i = 0; i < 3; ++i) bytes += double(p.cols[i]) / 16 * p.input_size / 16 * p.code[i] * 4;
      own.push_back({d, bytes});
    }
    return own;
  };
  loads.push_back({"kernel", same(real), false});
  loads.push_back({"words", same(renamed("trellis_lab_2")), false});
  dramRounds(backend, loads);
}

// PLOUF_MOE_LAB: a captured cycle's expert passes (moe_trellis_pass_m16) and their rotations, each on the tiles, routes
// and rows its own layer had, taken apart as the dense projections are, the gate/up and the down apart.
void moeLab(metal::MetalBackend &backend, const std::vector<metal::CapturedCommand> &commands) {
  using List = std::vector<metal::ComputeDispatch>;
  constexpr uint64_t kArena = 512ull << 20;
  metal::MetalBuffer arena = backend.allocateBuffer(kArena, metal::BufferStorage::Shared, "moe lab arena");
  uint64_t used = 0;
  std::deque<uint32_t> counts;
  List pending;
  const auto kept = [&](const metal::MetalBuffer &from, uint64_t most) {
    const uint64_t bytes = std::min<uint64_t>(from.sizeBytes(), most) / 4 * 4;
    metal::MetalBuffer to = backend.view(arena, used, bytes);
    used = (used + bytes + 16383) / 16384 * 16384;
    if (used > kArena) throw std::runtime_error("the moe lab arena is full");
    counts.push_back(uint32_t(bytes / 4));
    metal::ComputeDispatch d;
    d.pipelineName = "lab_copy";
    d.buffers.push_back({0, from});
    d.buffers.push_back({1, to});
    d.bytes.push_back({2, &counts.back(), 4});
    d.threadgroups = {(bytes / 4 + 255) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    pending.push_back(d);
    return to;
  };
  List passes[2], turns[2], routing, combines;
  std::map<uint32_t, uint64_t> none;
  for (const auto &command : commands) {
    for (const auto &d : command.dispatches) {
      const bool pass = d.pipelineName == "moe_trellis_pass_m16", turn = d.pipelineName.starts_with("moe_trellis_rotate");
      if (pass || turn) {
        metal::ComputeDispatch own = d;
        uint64_t input = 4ull << 20;
        if (pass) {
          MoeTrellisPassParams p;
          std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
          input = p.sums_offset + uint64_t{p.sums_offset} / (2 * p.input_size) * (p.input_size / p.block) * 4;
        }
        for (auto &b : own.buffers) {
          if (b.index == 0) b.buffer = kept(b.buffer, input);
          if (b.index == 1) b.buffer = kept(b.buffer, 1 << 16);
          if (b.index == 2) {
            b.buffer = kept(b.buffer, 1 << 12);
            if (pass) own.indirectThreadgroups.buffer = b.buffer;
          }
          if (b.index == 3 && turn) b.buffer = kept(b.buffer, 1 << 16);
        }
        if (pass) {
          MoeTrellisPassParams p;
          std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
          passes[p.projection == 0 ? 0 : 1].push_back(own);
        } else {
          MoeTrellisRotateParams p;
          std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
          turns[p.source == MOE_TRELLIS_GATHER ? 0 : 1].push_back(own);
        }
      }
      if (d.pipelineName == "moe_route_select_f32" || d.pipelineName == "moe_group_routes_verified") routing.push_back(d);
      if (d.pipelineName.starts_with("moe_combine") || d.pipelineName.starts_with("hyper_connection_moe_norm")) combines.push_back(d);
      pending.push_back(d);
    }
  }
  (void)backend.submitCommandAsync(pending).wait();
  // What each pass's tiles hold, by layer.
  double routed[2] = {}, shared[2] = {}, logical[2] = {}, inputs[2] = {};
  std::vector<double> bytesOf[2];
  uint64_t tileCount = 0, rowCount = 0;
  for (int k = 0; k < 2; ++k)
    for (size_t i = 0; i < passes[k].size(); ++i) {
      const auto &d = passes[k][i];
      MoeTrellisPassParams p;
      std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
      const MoeTileDescriptor *tiles = nullptr;
      const uint32_t *count = nullptr;
      for (const auto &b : d.buffers) {
        if (b.index == 1) tiles = static_cast<const MoeTileDescriptor *>(b.buffer.contents());
        if (b.index == 2) count = static_cast<const uint32_t *>(b.buffer.contents());
      }
      const double each = double(p.input_size) / 16 * p.output_size / 16 * 4 * (k ? 1 : 2);
      double all = 0;
      std::string rows;
      for (uint32_t t = 0; t < count[0]; ++t) {
        const bool own = tiles[t].expert < p.experts;
        const uint32_t code = own ? p.routed_code : p.shared_code;
        (own ? routed : shared)[k] += each * code;
        all += each * code;
        logical[k] += double(p.input_size) * p.output_size * (code <= TrellisT3 ? 2 : code == TrellisT5 ? 3.25 : 3) * (k ? 1 : 2);
        inputs[k] += double(p.output_size) / 16 * p.input_size * 32 * (k ? 1 : 2);
        if (!k) { rowCount += tiles[t].rows; ++tileCount; rows += " " + std::to_string(tiles[t].rows); }
      }
      bytesOf[k].push_back(all);
      if (!k)
        std::printf("moe: layer %2zu K %u N %u routed code %u shared %u, tiles %u, MB %.2f, rows%s\n", i, p.input_size,
                    p.output_size, p.routed_code, p.shared_code, count[0], all / 1e6, rows.c_str());
      else
        std::printf("moe: layer %2zu down K %u N %u routed code %u shared %u, MB %.2f\n", i, p.input_size, p.output_size,
                    p.routed_code, p.shared_code, all / 1e6);
    }
  std::printf("moe: %zu + %zu passes, %llu tiles of %llu rows\n", passes[0].size(), passes[1].size(),
              (unsigned long long)tileCount, (unsigned long long)rowCount);
  for (int k = 0; k < 2; ++k)
    std::printf("moe: %s: routed %.1f MB, shared %.1f MB, words loaded by threads %.1f MB, input rows loaded %.1f MB\n",
                k ? "down" : "gate/up", routed[k] / 1e6, shared[k] / 1e6, logical[k] / 1e6, inputs[k] / 1e6);
  const auto renamed = [](List own, const std::string &name) {
    for (auto &d : own) d.pipelineName = name;
    return own;
  };
  // Parity of the copies, call by call, over the live rows.
  metal::MetalBuffer seen = backend.allocateBuffer(8 << 20, metal::BufferStorage::Shared, "moe lab output");
  for (const char *name : {"moe_trellis_pass_m16", "moe_lab_0", "moe_lab_6", "moe_lab_7"}) {
    uint64_t values = 0, different = 0;
    for (int k = 0; k < 2; ++k)
      for (const auto &d : passes[k]) {
        MoeTrellisPassParams p;
        std::memcpy(&p, d.bytes.begin()->data, sizeof(p));
        const uint32_t *count = nullptr;
        const MoeTileDescriptor *tiles = nullptr;
        metal::MetalBuffer out;
        for (const auto &b : d.buffers) {
          if (b.index == 1) tiles = static_cast<const MoeTileDescriptor *>(b.buffer.contents());
          if (b.index == 2) count = static_cast<const uint32_t *>(b.buffer.contents());
          if (b.index == 11) out = b.buffer;
        }
        uint32_t live = 0;
        for (uint32_t t = 0; t < count[0]; ++t) live = std::max(live, tiles[t].first_row + tiles[t].rows);
        const uint32_t words = live * p.output_size * (k ? 1 : 2) / 2;
        std::vector<uint32_t> want;
        for (int pass = 0; pass < 2; ++pass) {
          metal::ComputeDispatch run = d, copy;
          if (pass) run.pipelineName = name;
          copy.pipelineName = "lab_copy";
          copy.buffers.push_back({0, out});
          copy.buffers.push_back({1, seen});
          copy.bytes.push_back({2, &words, 4});
          copy.threadgroups = {(words + 255) / 256, 1, 1};
          copy.threadsPerThreadgroup = {256, 1, 1};
          (void)backend.submitCommandAsync(List{run, copy}).wait();
          const auto *got = static_cast<const uint32_t *>(seen.contents());
          if (!pass) want.assign(got, got + words);
          else for (uint32_t i = 0; i < words; ++i) different += got[i] != want[i];
        }
        values += words;
      }
    std::printf("moe: %s against the pass: %llu of %llu pairs of values differ\n", name, (unsigned long long)different,
                (unsigned long long)values);
  }
  if (std::getenv("PLOUF_LAB_DRAM")) {
    Sized known, kernel, words;
    for (size_t i = 0; i < passes[0].size(); ++i)
      for (int k = 0; k < 2; ++k) {
        known.push_back({renamed({passes[k][i]}, "moe_lab_touch")[0], bytesOf[k][i]});
        kernel.push_back({passes[k][i], bytesOf[k][i]});
        words.push_back({renamed({passes[k][i]}, "moe_lab_2")[0], bytesOf[k][i]});
      }
    std::vector<DramLoad> loads;
    for (double f : {0.92, 0.96, 1.0, 1.04, 1.08, 1.12}) loads.push_back({"known", scaled(known, known, f), true});
    loads.push_back({"kernel", kernel, false});
    loads.push_back({"words", words, false});
    for (const char *name : {"moe_lab_0", "moe_lab_7"}) {
      Sized own = kernel;
      for (auto &x : own) x.first.pipelineName = name;
      loads.push_back({name, own, false});
    }
    dramRounds(backend, loads);
    return;
  }
  std::vector<std::pair<std::string, List>> variants;
  const char *names[] = {"copy of the pass", "decodes, multiplies nothing", "loads the words, decodes nothing",
                         "", "no barrier in the fold", "walks no unit (fixed cost)", "multiplies 8 rows, not 16"};
  for (int k = 0; k < 2; ++k) {
    const std::string which = k ? "down: " : "gate/up: ";
    variants.emplace_back(which + "the pass", passes[k]);
    variants.emplace_back(which + "the pass, again (control)", passes[k]);
    variants.emplace_back(which + "pure read of its weights", renamed(passes[k], "moe_lab_touch"));
    for (int m : {0, 1, 2, 4, 5, 6}) variants.emplace_back(which + names[m], renamed(passes[k], "moe_lab_" + std::to_string(m)));
    for (int m : {0, 1, 2}) variants.emplace_back(which + names[m] + ", in cache", renamed(passes[k], "moe_lab_cached_" + std::to_string(m)));
    variants.emplace_back(which + "routed experts alone", renamed(passes[k], "moe_lab_routed"));
    variants.emplace_back(which + "shared expert alone", renamed(passes[k], "moe_lab_shared"));
    variants.emplace_back(which + "rotation of its rows", turns[k]);
  }
  variants.emplace_back("routing and grouping", routing);
  variants.emplace_back("combine, with the next mix's norm", combines);
  // PLOUF_MOE_LAB=2: the words loaded once a SIMD group against the pass and its copy, whole and by routed code.
  if (std::string_view(std::getenv("PLOUF_MOE_LAB")) == "2") {
    variants.clear();
    for (uint32_t code : {0u, 24u, 28u, 32u}) {
      List own;
      for (size_t i = 0; i < passes[0].size(); ++i)
        for (int k = 0; k < 2; ++k) {
          MoeTrellisPassParams p;
          std::memcpy(&p, passes[k][i].bytes.begin()->data, sizeof(p));
          if (!code || p.routed_code == code) own.push_back(passes[k][i]);
        }
      const std::string which = code ? "routed code " + std::to_string(code) + ": " : "all: ";
      variants.emplace_back(which + "the pass", own);
      for (int m : {0, 7, 2, 9, 1, 8}) variants.emplace_back(which + (m >= 7 ? "shared words, mode " : "own words, mode ") + std::to_string(m >= 7 ? m - 7 : m), renamed(own, "moe_lab_" + std::to_string(m)));
      for (int m : {0, 7, 2, 9, 1, 8}) variants.emplace_back(which + "in cache, " + (m >= 7 ? "shared words, mode " : "own words, mode ") + std::to_string(m >= 7 ? m - 7 : m), renamed(own, "moe_lab_cached_" + std::to_string(m)));
    }
  }
  std::vector<std::vector<double>> times(variants.size());
  for (uint32_t round = 0; round < 41; ++round)
    for (size_t k = 0; k < variants.size(); ++k) {
      const size_t v = round % 2 ? variants.size() - 1 - k : k;
      times[v].push_back(backend.submitCommandAsync(variants[v].second).wait().gpuSeconds * 1e3);
    }
  size_t base = 0;
  for (size_t v = 0; v < variants.size(); ++v) {
    if (variants[v].first.ends_with(": the pass")) base = v;
    std::vector<double> t, gain;
    for (size_t r = 1; r < times[v].size(); ++r) { t.push_back(times[v][r]); gain.push_back(times[v][r] - times[base][r]); }
    std::sort(t.begin(), t.end());
    std::sort(gain.begin(), gain.end());
    std::printf("moe: %-52s %3zu calls %7.3f ms, %+7.3f (10th %+.3f, 90th %+.3f)\n", variants[v].first.c_str(),
                variants[v].second.size(), t[t.size() / 2], gain[gain.size() / 2], gain[gain.size() / 10], gain[gain.size() * 9 / 10]);
  }
}

// PLOUF_MIX_DUMP=FILE: a captured cycle run again up to each hyper-connection mix, whose rows and weights go to FILE.
void mixDump(metal::MetalBackend &backend, const std::vector<metal::CapturedCommand> &commands, const char *path) {
  using List = std::vector<metal::ComputeDispatch>;
  std::FILE *file = std::fopen(path, "wb");
  const auto bound = [](const metal::ComputeDispatch &d, uint32_t index) -> const uint8_t * {
    for (const auto &b : d.buffers) if (b.index == index) return static_cast<const uint8_t *>(b.buffer.contents());
    return nullptr;
  };
  uint32_t mixes = 0, unreadable = 0;
  for (const auto &command : commands) {
    const auto &all = command.dispatches;
    List pending;
    for (size_t i = 0; i < all.size(); ++i) {
      pending.push_back(all[i]);
      if (!all[i].pipelineName.starts_with("hyper_connection_") || all[i].pipelineName.find("norm") == std::string::npos ||
          i + 2 >= all.size() || !all[i + 1].pipelineName.starts_with("gguf_matrix_l") ||
          !all[i + 2].pipelineName.starts_with("gguf_matrix_u"))
        continue;
      (void)backend.submitCommandAsync(pending).wait();
      pending.clear();
      (void)backend.submitCommandAsync(List{all[i + 1], all[i + 2]}).wait();
      HyperConnectionParams p;
      std::memcpy(&p, all[i].bytes.begin()->data, sizeof(p));
      const uint32_t head[3] = {p.rows, p.inject, mixes};
      const uint64_t wide = uint64_t{p.hidden} * 4;
      const std::vector<std::pair<const uint8_t *, uint64_t>> parts{
          {bound(all[i], 0), p.rows * wide * 4}, {bound(all[i], 1), wide * 4}, {bound(all[i], 2), wide * 16},
          {bound(all[i], 3), p.rows * wide * 2}, {bound(all[i], 4), p.rows * 16ull}, {bound(all[i + 1], 1), 2097152},
          {bound(all[i + 1], 3), 131072}, {bound(all[i + 1], 4), p.rows * 512ull}, {bound(all[i + 2], 1), 2097152},
          {bound(all[i + 2], 3), 131072}, {bound(all[i + 2], 4), p.rows * 4096ull}};
      if (!p.inject || std::any_of(parts.begin(), parts.end(), [](const auto &x) { return !x.first; })) { ++unreadable; i += 2; continue; }
      std::fwrite(head, 4, 3, file);
      for (const auto &[data, bytes] : parts) std::fwrite(data, 1, bytes, file);
      ++mixes;
      i += 2;
    }
    if (!pending.empty()) (void)backend.submitCommandAsync(pending).wait();
  }
  std::fclose(file);
  std::printf("dump: %u mixes, %u left out\n", mixes, unreadable);
}

std::vector<uint32_t> pageRange(uint32_t first, uint32_t count) {
  std::vector<uint32_t> result(count);
  for (uint32_t index = 0; index < count; ++index)
    result[index] = first + index;
  return result;
}

// The two requests a profile sends, in a model's tokens. The chat request asks for a long answer, so decode cycles
// keep producing tokens instead of a stop token right after prefill: its user text repeats one sentence, "Write a
// detailed, multi-paragraph essay about the history of the Roman Empire. ", until the prompt reaches the requested
// length, and the answer starts without thinking. The counting request, "Count upward from 1, writing each number
// and its English name on a new line. Continue until you reach 200." answered without thinking, is an answer of
// near-certain chains, where a lookup has nothing to copy at first. Built in are the Qwen families' tokens (one
// tokenizer) and Flint's; --chat-tokens gives any model's (dev/benchmarks/chat_prompts.py renders them).
struct ChatTokens final {
  std::vector<uint32_t> userHeader;
  std::vector<uint32_t> sentence;
  std::vector<uint32_t> assistantHeader;
  std::vector<uint32_t> counting;
};
const ChatTokens kQwenChat{
    // <|im_start|>user\n
    .userHeader = {248045, 846, 198},
    .sentence = {7734, 264, 11346, 11, 7072, 12, 26829, 8627, 883, 279, 3712, 314, 279, 12386, 19825, 13, 220},
    // <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    .assistantHeader = {248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
    .counting = {248045, 846, 198, 2427, 38453, 494, 220, 16, 11, 4237, 1754, 1324, 321, 1141,
                 6163, 803, 383, 264, 491, 1500, 13, 14569, 2980, 488, 5372, 220, 17, 15,
                 15, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}};
const ChatTokens kFlintChat{
    // <|user|>
    .userHeader = {150003},
    .sentence = {7421, 260, 7426, 11, 4519, 12, 41088, 6369, 762, 269, 3476, 297, 269, 10831, 18381, 13, 220},
    // <|assistant|><think></think>
    .assistantHeader = {150004, 150006, 150007},
    .counting = {150003, 3201, 29915, 497, 220, 16, 11, 3758, 1218, 1067, 299, 869, 5095, 1060, 358,
                 260, 618, 1507, 13, 27110, 2843, 361, 4495, 220, 905, 13, 150004, 150006, 150007}};

// --chat-tokens FILE: ChatTokens' four parts, one line of whitespace-separated token ids each, in its order.
ChatTokens readChatTokens(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input)
    throw std::invalid_argument("cannot read --chat-tokens " + path.string());
  std::vector<std::vector<uint32_t>> lines;
  for (std::string line; std::getline(input, line);) {
    std::istringstream words(line);
    std::vector<uint32_t> &ids = lines.emplace_back();
    for (uint32_t id = 0; words >> id;)
      ids.push_back(id);
    if (!words.eof())
      throw std::invalid_argument("--chat-tokens reads lines of token ids");
  }
  if (lines.size() != 4 || std::any_of(lines.begin(), lines.end(), [](const auto &ids) { return ids.empty(); }))
    throw std::invalid_argument("--chat-tokens takes 4 lines of tokens: the chat request's user header, its "
                                "sentence and its assistant header, and the counting request");
  return {std::move(lines[0]), std::move(lines[1]), std::move(lines[2]), std::move(lines[3])};
}

std::vector<uint32_t> chatPrompt(const ChatTokens &chat, uint32_t tokens) {
  if (tokens < chat.userHeader.size() + chat.assistantHeader.size() + 1)
    throw std::invalid_argument("prompt is too short for a chat request");
  std::vector<uint32_t> prompt = chat.userHeader;
  const uint32_t body = tokens - chat.userHeader.size() - chat.assistantHeader.size();
  for (uint32_t index = 0; index < body; ++index)
    prompt.push_back(chat.sentence[index % chat.sentence.size()]);
  prompt.insert(prompt.end(), chat.assistantHeader.begin(), chat.assistantHeader.end());
  return prompt;
}

// The Qwen families' targets, which read one tokenizer's tokens (kQwenChat's).
bool qwenTarget(const model::TargetLayout &target) {
  return std::holds_alternative<model::Qwen3_8Layout>(target) ||
         std::holds_alternative<model::Qwen3_6MoeLayout>(target) ||
         std::holds_alternative<model::Qwen4ExpLayout>(target);
}

// The prompts a text profile sends, in the model's tokens: each --prompt file's, else the chat request of
// `promptTokens` tokens or the counting request, by --chat-tokens or the tokens built in for the Qwen families and
// Flint; another family's (Inkling's) needs --chat-tokens. Refused, before Metal opens, where a token lies outside
// the model's vocabulary.
std::vector<std::vector<uint32_t>> profilePrompts(const model::ModelDescriptor &descriptor,
                                                  const std::optional<std::filesystem::path> &chatTokens,
                                                  bool counting, uint32_t promptTokens,
                                                  const std::vector<std::filesystem::path> &promptFiles) {
  const uint32_t vocabulary = descriptor.capabilities.vocabularySize;
  const auto inVocabulary = [&](const std::vector<uint32_t> &tokens, std::string_view source) {
    for (const uint32_t token : tokens)
      if (token >= vocabulary)
        throw std::invalid_argument(std::string(source) + " token " + std::to_string(token) +
                                    " lies outside the model's vocabulary of " + std::to_string(vocabulary) +
                                    " tokens");
  };
  std::vector<std::vector<uint32_t>> prompts;
  for (const std::filesystem::path &file : promptFiles) {
    std::ifstream input(file);
    std::vector<uint32_t> &ids = prompts.emplace_back();
    for (uint32_t id = 0; input >> id;)
      ids.push_back(id);
    if (ids.empty() || !input.eof())
      throw std::invalid_argument("--prompt reads files of token ids");
    if (ids.size() > promptTokens)
      throw std::invalid_argument("--prompt-tokens holds no lane's prompt of " + file.string());
    inVocabulary(ids, "--prompt");
  }
  if (!prompts.empty())
    return prompts;
  ChatTokens chat;
  if (chatTokens)
    chat = readChatTokens(*chatTokens);
  else if (qwenTarget(descriptor.target))
    chat = kQwenChat;
  else if (std::holds_alternative<model::FlintLayout>(descriptor.target))
    chat = kFlintChat;
  else
    throw std::invalid_argument("the built-in prompts are the Qwen families' and Flint's tokens, not " +
                                descriptor.name + "'s: --chat-tokens FILE gives its own, as `python -m "
                                "dev.benchmarks.chat_prompts decode-profile MODEL_ROOT FILE` renders them");
  for (const std::vector<uint32_t> *part : {&chat.userHeader, &chat.sentence, &chat.assistantHeader, &chat.counting})
    inVocabulary(*part, chatTokens ? "--chat-tokens" : "built-in prompt");
  prompts.push_back(counting ? chat.counting : chatPrompt(chat, promptTokens));
  return prompts;
}

uint32_t parseCount(std::string_view text, std::string_view label) {
  uint32_t value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      !value) {
    throw std::invalid_argument(std::string(label) + " must be positive");
  }
  return value;
}

// HxW[,HxW...]: patch grids of images the encoder accepts.
std::vector<ops::ImageGrid> parseGrids(std::string_view text) {
  std::vector<ops::ImageGrid> grids;
  while (true) {
    const std::string_view item = text.substr(0, text.find(','));
    const size_t cross = item.find('x');
    if (cross == std::string_view::npos)
      throw std::invalid_argument("--images takes HxW[,HxW...] patch grids");
    const ops::ImageGrid grid{parseCount(item.substr(0, cross), "grid height"),
                              parseCount(item.substr(cross + 1), "grid width")};
    if (!grid.valid() || grid.patches() > ops::kMaximumImagePatches) {
      throw std::invalid_argument(
          std::string(item) + " is not a grid of even sides and at most " +
          std::to_string(ops::kMaximumImagePatches) + " patches");
    }
    grids.push_back(grid);
    if (item.size() == text.size())
      return grids;
    text.remove_prefix(item.size() + 1);
  }
}

// The vision encoder as the runtime runs it for the largest of the images:
// an arena sized for that image's patches, and each image's dispatches in
// one command. Every image is encoded once to warm up, then `cycles` times
// fused for the median GPU time and `cycles` times attributed.
void profileImages(metal::MetalBackend &backend,
                   const std::filesystem::path &root,
                   std::span<const ops::ImageGrid> grids, uint32_t cycles) {
  const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
  if (!descriptor.hasVision())
    throw std::invalid_argument("the model has no vision role");
  model::WeightImages images(backend, descriptor.sourceIdentity);
  const auto loader = model::planVisionLoader(root, descriptor);
  const model::VisionTowerWeights vision =
      model::loadVisionWeights(backend, images, loader.get());
  uint64_t largest = 0;
  for (const ops::ImageGrid &grid : grids)
    largest = std::max(largest, grid.patches());
  const auto encoder = ops::ImageEncoder::make(backend, vision.tensors, static_cast<uint32_t>(largest));
  const uint32_t patch = vision.tensors.layout.patchSize;

  for (const ops::ImageGrid &grid : grids) {
    // Gradients along both axes and a checkerboard of patch-sized squares.
    const metal::MetalBuffer pixels = backend.allocateBuffer(
        grid.pixelBytes(patch), metal::BufferStorage::Shared, "image pixels");
    const uint32_t height = grid.height * patch;
    const uint32_t width = grid.width * patch;
    auto *pixel = static_cast<uint8_t *>(pixels.contents());
    for (uint32_t y = 0; y < height; ++y) {
      for (uint32_t x = 0; x < width; ++x, pixel += ops::kImageChannels) {
        pixel[0] = static_cast<uint8_t>(x * 255 / width);
        pixel[1] = static_cast<uint8_t>(y * 255 / height);
        pixel[2] = static_cast<uint8_t>(
            (x / patch + y / patch) % 2 * 255);
      }
    }
    const metal::MetalBuffer embeddings = backend.allocateBuffer(
        uint64_t{grid.mergedTokens()} *
            vision.tensors.layout.outputHiddenSize * sizeof(uint16_t),
        metal::BufferStorage::Private, "image embeddings");
    const auto encode = [&] {
      metal::CommandGraph graph;
      encoder->encode(graph, grid, pixels, embeddings);
      return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds;
    };

    static_cast<void>(encode());
    std::vector<double> fused;
    for (uint32_t cycle = 0; cycle < cycles; ++cycle)
      fused.push_back(encode());
    std::sort(fused.begin(), fused.end());
    BackendInstrumentation::setDispatchProfiling(backend, true);
    for (uint32_t cycle = 0; cycle < cycles; ++cycle)
      static_cast<void>(encode());
    BackendInstrumentation::setDispatchProfiling(backend, false);
    Table table;
    accumulate(table, BackendInstrumentation::takeDispatchProfile(backend));
    print("image " + std::to_string(grid.height) + "x" +
              std::to_string(grid.width) + " (" +
              std::to_string(grid.patches()) + " patches) encode",
          table, cycles, fused[fused.size() / 2]);
  }
}

// A lane's output budget, unless --answer-tokens gives another.
constexpr uint32_t kAnswerTokens = 256;

struct Lane final {
  uint64_t id = 0;
  uint32_t stateLane = 0;
  uint64_t position = 0;
  std::vector<uint32_t> pages;
  // Its blocks' window unit pages, a table a page (kv::Layout::blockPages),
  // as the engine's lanes hold them (engine::Cache::cutPageTable): absent
  // before its window, windowPages blocks before its committed ones end,
  // each made absent as the window passes it; `units` keeps them all for a
  // prompt that begins again.
  std::vector<std::vector<uint32_t>> windows;
  std::vector<std::vector<uint32_t>> units;
  uint32_t windowFrom = 0;
  // A revision for each change of its tables, from the first changed page.
  uint64_t pageTableRevision = 1;
  uint32_t firstChanged = 0;
  // The tokens of its answer so far, its cycles, and its output budget.
  uint32_t answered = 0;
  uint32_t answerCycles = 0;
  uint32_t budget = kAnswerTokens;
  // Its answer ended in the last cycle, at a stop token or its output
  // budget: it begins again before the next.
  bool finished = false;
};

// The window pages of the layout (kv::Layout::windowPages), none without one.
uint32_t windowPages = 0;

// A command of the lane at its position: the units its window has passed
// leave its tables first, as an engine lane's cut makes them absent.
void cutWindow(Lane &lane) {
  if (!windowPages)
    return;
  const auto blocks = static_cast<uint32_t>(lane.position / kv::kPageTokens);
  const uint32_t start = blocks - std::min(blocks, windowPages);
  if (start <= lane.windowFrom)
    return;
  for (std::vector<uint32_t> &table : lane.windows)
    std::fill(table.begin() + lane.windowFrom, table.begin() + start, kv::kAbsentPage);
  ++lane.pageTableRevision;
  lane.firstChanged = lane.windowFrom;
  lane.windowFrom = start;
}

// How each lane's request answers: greedy or sampled, under a thinking
// budget or none, and within its output budget.
struct Answer final {
  SamplingParameters sampling;
  std::optional<ThinkingBudget> thinking;
  uint32_t tokens = kAnswerTokens;
};

void prefill(model::Runtime &executor, Lane &lane,
             std::span<const uint32_t> prompt, const Answer &answer) {
  EngineRequest request;
  request.id = lane.id;
  request.prompt.assign(prompt.begin(), prompt.end());
  request.maxNewTokens = answer.tokens;
  lane.budget = answer.tokens;
  request.sampling = answer.sampling;
  request.thinkingBudget = answer.thinking;
  lane.answered = 0;
  lane.answerCycles = 0;
  // A prompt that begins again holds its units from its first page.
  lane.position = 0;
  if (lane.windowFrom) {
    lane.windows = lane.units;
    lane.windowFrom = 0;
    ++lane.pageTableRevision;
    lane.firstChanged = 0;
  }
  executor.beginColdRequest(request.modelView(), lane.stateLane);
  uint32_t offset = 0;
  while (offset < prompt.size()) {
    const uint32_t count = std::min<uint32_t>(
        model::ExecutionLimits::prefillTokenBudget,
        static_cast<uint32_t>(prompt.size()) - offset);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{lane.id, count, offset}},
                   .decodeStage = DecodeStage::Regular};
    lane.position = offset;
    cutWindow(lane);
    ModelBatchItem item{lane.id, offset, count, lane.pages,
                        lane.pageTableRevision};
    item.pageTableFirstChanged = lane.firstChanged;
    item.windowTables = lane.windows;
    item.inputTokens = prompt.subspan(offset, count);
    auto results =
        executor.prefill(plan, std::span<const ModelBatchItem>(&item, 1));
    if (results.size() != 1 || results[0].consumedPromptTokens != count)
      throw std::runtime_error("prefill consumed the wrong row count");
    if (!results[0].failure.empty())
      throw std::runtime_error(results[0].failure);
    offset += count;
  }
  lane.position = prompt.size();
}

struct CycleTiming final {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
  uint64_t commands = 0;
  uint64_t tokens = 0;
};

// Each answer's first two cycles, a lane's: its place among the active lanes,
// the cycle of its answer, the rows it verified and the tokens it retained
// (decode-profile --step-log on), until profileWidth prints them.
struct AnswerCycle final {
  uint32_t lane = 0, cycle = 0, rows = 0, tokens = 0;
};
std::vector<AnswerCycle> answerCycles;
// An FNV-1a digest of every token the timed cycles of a width retained, each
// lane's in its place, until profileWidth prints it: two builds that lay the
// same rows (--step-rows) and compute them alike print the same digest.
uint64_t outputDigest = 0;

CycleTiming decodeCycle(metal::MetalBackend &backend,
                        model::Runtime &executor,
                        std::span<Lane> lanes) {
  const uint64_t submissionsBefore =
      BackendInstrumentation::submittedCommands(backend);
  const auto started = std::chrono::steady_clock::now();
  BatchPlan plan;
  plan.kind = WorkKind::Decode;
  std::vector<ModelBatchItem> items;
  for (Lane &lane : lanes) {
    cutWindow(lane);
    plan.items.push_back({lane.id, 0, 0});
    items.push_back({lane.id, lane.position, 0, lane.pages,
                     lane.pageTableRevision});
    items.back().pageTableFirstChanged = lane.firstChanged;
    items.back().windowTables = lane.windows;
  }
  auto results = executor.decode(plan, items);
  if (results.size() != lanes.size())
    throw std::runtime_error("decode width changed");
  uint64_t tokens = 0;
  for (size_t index = 0; index < lanes.size(); ++index) {
    tokens += results[index].outputTokens.size();
    for (const uint32_t token : results[index].outputTokens)
      for (const uint64_t word : {uint64_t{index}, uint64_t{token}})
        outputDigest = (outputDigest ^ word) * 0x100000001b3ULL;
    if (!results[index].failure.empty())
      throw std::runtime_error(results[index].failure);
    lanes[index].answered += static_cast<uint32_t>(results[index].outputTokens.size());
    if (++lanes[index].answerCycles <= 2)
      answerCycles.push_back({static_cast<uint32_t>(index), lanes[index].answerCycles,
                              results[index].draftedTokens + 1,
                              static_cast<uint32_t>(results[index].outputTokens.size())});
    lanes[index].finished = results[index].finished || lanes[index].answered == lanes[index].budget;
    lanes[index].position += results[index].outputTokens.size() -
                             results[index].outputTokensWithoutKv;
  }
  const auto finished = std::chrono::steady_clock::now();
  return {executor.telemetry().lastDecodeGpuSeconds,
          std::chrono::duration<double>(finished - started).count(),
          BackendInstrumentation::submittedCommands(backend) - submissionsBefore, tokens};
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: decode-profile METALLIB MODEL_ROOT "
                     "[--prompt-tokens N] [--cycles K] [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] "
                     "[--state-format fp32|bf16] [--weights original|auto] [--expert-memory auto|off|SIZE] "
                     "[--ple-memory auto|off|SIZE] "
                     "[--dispatch-list FILE] [--verify-rows auto|all] [--step-rows T] [--lane-rows R] [--activations auto|bf16] [--attribute on|off] [--census on|off] [--census-cycles N] [--plain R] [--experts on|off] "
                     "[--widths N] "
                     "[--warmups on|off] [--warmup-widths N] [--serving-check on|off] "
                     "[--prompt chat|counting|FILE[,FILE...]] [--chat-tokens FILE] "
                     "[--step-log on|off] "
                     "[--block-plans on|off] "
                     "[--temperature T [--seed S]] [--thinking-budget TOKENS] [--answer-tokens N]\n"
                     "       decode-profile METALLIB MODEL_ROOT "
                     "--images HxW[,HxW...] [--cycles K]\n";
        return 2;
      }
      uint32_t promptTokens = 512;
      uint32_t cycles = 4;
      // The widest width profiled, B1 through it.
      uint32_t widths = 4;
      kv::Format format = kv::Format::Int8;
      ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
      std::vector<ops::ImageGrid> grids;
      // Streamed routed experts and PLE table (tools/LoadOptions.hpp).
      model::ModelLoadOptions loadOptions;
      tools::StreamedSettings streamed;
      bool textOptions = false;
      std::string dispatchList;
      model::VerifyRows verifyRows = model::VerifyRows::Auto;
      std::optional<uint32_t> stepRows;
      // Rows a lane every step takes at every width (--lane-rows), in place
      // of one count of rows for every width (--step-rows).
      std::optional<uint32_t> laneRows;
      // The engine's --activations: auto (int8 where the plans take it) or bf16 (none: a decode step's attention
      // queries stay bf16); not given, the model's default (ModelDescriptor::activations).
      std::optional<ops::Int8Activations> int8Activations;
      bool attribute = true, census = false, routedExperts = false;
      uint32_t censusCycles = 8;
      // Rows a lane of plain steps (--plain): no draft, each lane's anchor copied down a chain.
      std::optional<uint32_t> plainRows;
      // The start's warmups (its prefill of the most rows and of each row class, with the pipelines they create,
      // and its decode warmups, which measure the step costs, StepCosts);
      // the counting prompt, or a file's token ids; and each cycle's choice
      // of its rows.
      bool warmups = false, counting = false, stepLog = false, blockPlans = false;
      // Serving after the warmups, a cycle of every step's rows of every width (--serving-check), and the
      // widths the warmups warm (--warmup-widths; every lane's by default).
      bool servingCheck = false;
      std::optional<uint32_t> warmupWidths;
      // A file of token ids a lane, lane i the (i mod n)th of n.
      std::vector<std::filesystem::path> promptFiles;
      // The chat request's and the counting request's tokens in the model's own (--chat-tokens).
      std::optional<std::filesystem::path> chatTokens;
      // Sampled answers at Qwen's recommended top-k 20 and top-p 0.95, and a
      // thinking budget the answers think under from an open thinking block.
      Answer answer;
      answer.sampling.seed = 1000;
      std::optional<uint32_t> thinkingTokens;
      for (int index = 3; index < argc; index += 2) {
        const std::string_view option(argv[index]);
        if (index + 1 >= argc)
          throw std::invalid_argument(std::string(option) + " requires a value");
        if (option == "--prompt-tokens") {
          promptTokens = parseCount(argv[index + 1], "--prompt-tokens");
          textOptions = true;
        } else if (option == "--cycles")
          cycles = parseCount(argv[index + 1], "--cycles");
        else if (option == "--widths") {
          widths = parseCount(argv[index + 1], "--widths");
          if (widths > model::ExecutionLimits::maximumBatchWidth)
            throw std::invalid_argument("--widths takes 1 to the most lanes of a step");
          textOptions = true;
        }
        else if (option == "--kv-format") {
          const std::string_view value(argv[index + 1]);
          const std::optional<kv::Format> parsed = kv::parseFormat(value);
          if (!parsed) throw std::invalid_argument("--kv-format takes " + kv::formatChoices());
          format = *parsed;
          textOptions = true;
        } else if (option == "--state-format") {
          const std::string_view value(argv[index + 1]);
          if (value != "fp32" && value != "bf16")
            throw std::invalid_argument("--state-format takes fp32 or bf16");
          stateFormat = value == "fp32" ? ops::GdnStateFormat::Float32 : ops::GdnStateFormat::BFloat16;
          textOptions = true;
        } else if (tools::takeLoadOption(option, argv[index + 1], loadOptions, &streamed)) {
          textOptions = true;
        } else if (option == "--verify-rows") {
          const std::string_view value(argv[index + 1]);
          if (value != "auto" && value != "all")
            throw std::invalid_argument("--verify-rows takes auto or all");
          verifyRows = value == "all" ? model::VerifyRows::All : model::VerifyRows::Auto;
          textOptions = true;
        } else if (option == "--warmups" || option == "--step-log" || option == "--block-plans" ||
                   option == "--serving-check") {
          const std::string_view value(argv[index + 1]);
          if (value != "on" && value != "off")
            throw std::invalid_argument(std::string(option) + " takes on or off");
          (option == "--warmups"         ? warmups
           : option == "--step-log"      ? stepLog
           : option == "--serving-check" ? servingCheck
                                         : blockPlans) = value == "on";
          textOptions = true;
        } else if (option == "--prompt") {
          const std::string_view value(argv[index + 1]);
          counting = value == "counting";
          if (value != "chat" && !counting)
            for (size_t start = 0; start <= value.size();) {
              const size_t comma = std::min(value.find(',', start), value.size());
              promptFiles.emplace_back(std::string(value.substr(start, comma - start)));
              start = comma + 1;
            }
          textOptions = true;
        } else if (option == "--chat-tokens") {
          chatTokens = std::filesystem::path(argv[index + 1]);
          textOptions = true;
        } else if (option == "--temperature") {
          answer.sampling.temperature = std::stof(argv[index + 1]);
          if (!(answer.sampling.temperature > 0.0F))
            throw std::invalid_argument("--temperature takes a positive temperature");
          answer.sampling.topK = 20;
          answer.sampling.topP = 0.95F;
          textOptions = true;
        } else if (option == "--seed") {
          answer.sampling.seed = std::stoull(argv[index + 1]);
          textOptions = true;
        } else if (option == "--answer-tokens") {
          answer.tokens = parseCount(argv[index + 1], "--answer-tokens");
          if (answer.tokens < 2)
            throw std::invalid_argument("--answer-tokens must be at least 2 to profile decoding");
          textOptions = true;
        } else if (option == "--thinking-budget") {
          thinkingTokens = parseCount(argv[index + 1], "--thinking-budget");
          textOptions = true;
        } else if (option == "--attribute") {
          const std::string_view value(argv[index + 1]);
          if (value != "on" && value != "off")
            throw std::invalid_argument("--attribute takes on or off");
          attribute = value == "on";
          textOptions = true;
        } else if (option == "--census-cycles") {
          censusCycles = parseCount(argv[index + 1], "--census-cycles");
          if (!censusCycles) throw std::invalid_argument("--census-cycles takes at least one cycle");
          textOptions = true;
        } else if (option == "--experts") {
          const std::string_view value(argv[index + 1]);
          if (value != "on" && value != "off")
            throw std::invalid_argument("--experts takes on or off");
          routedExperts = value == "on";
          textOptions = true;
        } else if (option == "--plain") {
          plainRows = parseCount(argv[index + 1], "--plain");
          if (!*plainRows || *plainRows > model::ExecutionLimits::targetVerifyRows)
            throw std::invalid_argument("--plain takes 1 to a verify block's rows a lane");
          textOptions = true;
        } else if (option == "--census") {
          const std::string_view value(argv[index + 1]);
          if (value != "on" && value != "off")
            throw std::invalid_argument("--census takes on or off");
          census = value == "on";
          textOptions = true;
        } else if (option == "--warmup-widths") {
          warmupWidths = parseCount(argv[index + 1], "--warmup-widths");
          if (!*warmupWidths || *warmupWidths > model::ExecutionLimits::maximumBatchWidth)
            throw std::invalid_argument("--warmup-widths takes 1 to the most lanes of a step");
          textOptions = true;
        } else if (option == "--step-rows") {
          stepRows = parseCount(argv[index + 1], "--step-rows");
          textOptions = true;
        } else if (option == "--activations") {
          const std::string_view value(argv[index + 1]);
          if (value != "auto" && value != "bf16")
            throw std::invalid_argument("--activations takes auto or bf16");
          int8Activations = value == "auto" ? ops::Int8Activations::On : ops::Int8Activations::Off;
          textOptions = true;
        } else if (option == "--lane-rows") {
          laneRows = parseCount(argv[index + 1], "--lane-rows");
          if (*laneRows > model::ExecutionLimits::targetVerifyRows)
            throw std::invalid_argument("--lane-rows takes 1 to a verify block's rows");
          textOptions = true;
        } else if (option == "--dispatch-list") {
          dispatchList = argv[index + 1];
          textOptions = true;

        } else if (option == "--images")
          grids = parseGrids(argv[index + 1]);
        else
          throw std::invalid_argument("unknown option");
      }
      if (!grids.empty() && textOptions)
        throw std::invalid_argument("--images takes no other option than --cycles");
      if (servingCheck && (!warmups || plainRows || stepRows || laneRows))
        throw std::invalid_argument("--serving-check takes --warmups on and forces its own steps");

      const std::filesystem::path root(argv[2]);
      if (!grids.empty()) {
        metal::MetalBackend backend(argv[1]);
        std::printf("device %s, %u encodes per image\n",
                    backend.capabilities().deviceName.c_str(), cycles);
        profileImages(backend, root, grids, cycles);
        return 0;
      }
      // The model's record and its prompts, refused before Metal opens where they do not fit it.
      // PLOUF_MTP, as plouf serve reads it: of one lane, as PLOUF_RECORD is.
      const char *mtpMode = std::getenv("PLOUF_MTP");
      const bool mtp = mtpMode && std::string_view(mtpMode) != "0";
      const model::ModelDescriptor descriptor =
          mtp ? model::withMtp(model::inspectModelRoot(root)) : model::inspectModelRoot(root);
      if (const std::optional<std::string> refusal = model::kvFormatRefusal(descriptor, format))
        throw std::invalid_argument(*refusal);
      std::vector<std::vector<uint32_t>> prompts =
          profilePrompts(descriptor, chatTokens, counting, promptTokens, promptFiles);
      metal::MetalBackend backend(argv[1]);
      // Streamed weights read on a pool of SSD readers, as the engine's do.
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      ops::ExecutionPlans operators(backend.capabilities(), int8Activations.value_or(descriptor.activations()));
      // The lanes a start runs that profiles its widths: the default's, or
      // more as --max-concurrent-requests asks.
      const uint32_t runtimeLanes = mtp || std::getenv("PLOUF_RECORD") ? 1 : std::max(widths, model::ExecutionLimits::defaultLanes);
      // The routed experts and the PLE table as plouf serve's plan holds
      // them, unless --expert-memory or --ple-memory says otherwise.
      tools::planStreamedParts(backend, root, descriptor, operators, format, stateFormat, runtimeLanes, 0, streamed,
                               loadOptions);
      model::LoadedModel model =
          model::loadModel(backend, root, descriptor, loadOptions);
      const uint32_t routesPerToken =
          std::visit([](const auto &layout) { return layout.moeBlockShape().routesPerToken(); }, descriptor.target);

      // Enough Page32 pages for each width's lanes of prompt plus generated rows.
      const uint32_t pagesPerLane =
          (promptTokens + std::max(answer.tokens, kAnswerTokens) + model::ExecutionLimits::targetVerifyRows) /
              kv::kPageTokens +
          2;
      // Whole extents of the largest size the pool rule picks, as a large
      // pool's would be, and at least the startup runway of the runtime's
      // lanes, as the engine's KV pool holds it: a start's warmups
      // (--warmups on) run on its pages from page 0, a block's base page and
      // its window unit's (ExecutionLimits::runwayPages), more than a short
      // prompt's lanes take of a windowed layout's.
      const kv::Layout kvLayout = model.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t pageCount =
          std::max((pagesPerLane * kvLayout.blockPages() * widths + extentPages - 1) / extentPages * extentPages,
                   model::ExecutionLimits::runwayPages(extentPages, runtimeLanes, kvLayout.blockPages()));
      MemoryGovernor governor(
          backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
          queryHostMemory, 0);
      // Every allocation through the governor is for a claim: the profile's
      // are a start's, one Floor claim for its whole run.
      const MemoryGovernor::Scope run(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout,
                            pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent) {
        if (!pages.allocateExtent(extent))
          throw std::runtime_error("could not allocate the KV extents");
      }
      model::QwenStateStorage states(backend,
                                      governor.allocationAdmission(),
                                      model.stateLayout(stateFormat), nullptr);
      model::RuntimeContext context{backend, model, pages, states, operators};
      context.verifyRows = verifyRows;
      context.lanes = runtimeLanes;
      model::Runtime executor(context);
      if (warmups) {
        // A start's prefill warmups (Bootstrap): the prefill of the most rows,
        // then a chunk of each row class, and the pipelines they created.
        const auto prefillStarted = std::chrono::steady_clock::now();
        static_cast<void>(executor.warmupPrefill(model::ExecutionLimits::prefillTokenBudget));
        const size_t mostPipelines = BackendInstrumentation::cachedPipelines(backend);
        const auto classesStarted = std::chrono::steady_clock::now();
        for (const uint32_t rows : executor.prefillRowClasses()) static_cast<void>(executor.warmupPrefill(rows));
        std::printf("prefill warmups: most rows %.2f s, %zu row classes %.2f s, pipelines %zu then %zu\n",
                    std::chrono::duration<double>(classesStarted - prefillStarted).count(),
                    executor.prefillRowClasses().size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - classesStarted).count(),
                    mostPipelines, BackendInstrumentation::cachedPipelines(backend));
        const std::vector<uint32_t> measured = model::ExecutionLimits::measuredLanes(context.lanes);
        for (uint32_t width = 1; width <= context.lanes; ++width) {
          const auto started = std::chrono::steady_clock::now();
          if (width <= warmupWidths.value_or(context.lanes) && std::ranges::binary_search(measured, width)) {
            // A start's decode warmup of the lane count, which measures its
            // classes' costs, and the costs it measured.
            static_cast<void>(executor.warmupDecodeBatch(width));
            std::printf("B%u decode warmup: %.2f s\n", width,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            for (const model::StepCosts::Point &point : model::RuntimeInstrumentation::stepPoints(executor, width))
              std::printf("B%u step class %u-%u rows, lane cap %u: %.2f ms\n", width, point.first, point.last,
                          point.cap, point.milliseconds);
            continue;
          }
          // A width the start's memory does not afford to warm, or one it
          // does not measure: its cycles' pipelines, no step run (Bootstrap,
          // Runtime::prepareDecodeBatch).
          static_cast<void>(executor.prepareDecodeBatch(width));
          std::printf("B%u decode pipelines prepared, no warmup step: %.2f s\n", width,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        }
        // What the start's warmups and preparations took together, and the
        // pipelines it holds when it begins serving.
        std::printf("start: %zu pipelines after %.2f s of warmups\n", BackendInstrumentation::cachedPipelines(backend),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - prefillStarted).count());
        static_cast<void>(model::RuntimeInstrumentation::takeStepChoices(executor));
      }
      model::RuntimeInstrumentation::forceStepRows(executor, stepRows);
      if (plainRows) model::RuntimeInstrumentation::skipDraft(executor, plainRows);
      model::RuntimeInstrumentation::planBlocks(executor, blockPlans);

      std::printf("device %s, %u prompt tokens, %u cycles per width, %s state\n",
                  backend.capabilities().deviceName.c_str(), promptTokens,
                  cycles, std::string(ops::formatName(stateFormat)).c_str());

      std::array<Lane, model::ExecutionLimits::maximumBatchWidth> lanes;
      // Lane i's tables are the i-th run of blockPages tables of
      // pagesPerLane pages: its base pages, then each window unit page's.
      const uint32_t blockPages = kvLayout.blockPages();
      windowPages = kvLayout.windowUnitPages() ? kvLayout.windowPages() : 0;
      for (uint32_t index = 0; index < lanes.size(); ++index) {
        const uint32_t first = index * blockPages * pagesPerLane;
        std::vector<std::vector<uint32_t>> windows;
        for (uint32_t table = 1; table < blockPages; ++table)
          windows.push_back(pageRange(first + table * pagesPerLane, pagesPerLane));
        lanes[index] = {index + 1, index, 0, pageRange(first, pagesPerLane), windows, windows};
      }
      // Lane `index`'s prompt.
      const auto promptOf = [&](uint32_t index) -> std::vector<uint32_t> & { return prompts[index % prompts.size()]; };
      std::vector<uint32_t> &prompt = prompts.front();
      // Under a thinking budget a Qwen answer thinks: a prompt's empty
      // thinking block stays open, and the budget's end is "\n\n</think>".
      if (thinkingTokens) {
        if (!qwenTarget(descriptor.target))
          throw std::invalid_argument("--thinking-budget takes a Qwen target");
        constexpr uint32_t kThinkEnd = 248069, kBlankLines = 271;
        if (prompt.size() >= 2 && prompt[prompt.size() - 2] == kThinkEnd && prompt.back() == kBlankLines)
          prompt.resize(prompt.size() - 2);
        answer.thinking = ThinkingBudget{*thinkingTokens, {kBlankLines, kThinkEnd}, kThinkEnd};
      }

      // Restart finished lanes outside decode timing, dispatch profiling and capture.
      const auto refill = [&](std::span<Lane> active) {
        for (Lane &lane : active)
          if (lane.finished) {
            executor.end(lane.id);
            prefill(executor, lane, promptOf(lane.stateLane), answer);
            lane.finished = false;
          }
      };

      if (servingCheck) {
        // As a start that is Ready: every pipeline from here on is one a
        // request waits for. Lane w joins before width w's steps.
        backend.beginServing();
        uint64_t created = 0;
        for (uint32_t width = 1; width <= widths; ++width) {
          prefill(executor, lanes[width - 1], promptOf(width - 1), answer);
          const std::span<Lane> active(lanes.data(), width);
          for (uint32_t rows = width; rows <= model::ExecutionLimits::stepRows(width); ++rows) {
            model::RuntimeInstrumentation::forceStepRows(executor, rows);
            const uint64_t before = backend.pipelinesCreatedWhileServing();
            const CycleTiming timing = decodeCycle(backend, executor, active);
            const uint64_t made = backend.pipelinesCreatedWhileServing() - before;
            if (made)
              std::printf("serving check B%u %u rows: %llu pipelines created while serving, the cycle %.2f ms\n",
                          width, rows, static_cast<unsigned long long>(made), timing.wallSeconds * 1e3);
            created += made;
            refill(active);
          }
        }
        std::printf("serving check: %llu pipelines created while serving over B1-B%u, every step's rows%s\n",
                    static_cast<unsigned long long>(created), widths, created ? ": FAIL" : "");
        for (uint32_t index = 0; index < widths; ++index) executor.end(lanes[index].id);
        return created ? 1 : 0;
      }

      // Warm prefill and B1 decode with real work before measuring.
      prefill(executor, lanes[0], prompt, answer);
      static_cast<void>(decodeCycle(backend, executor, std::span<Lane>(&lanes[0], 1)));
      executor.end(lanes[0].id);

      // Prefill: fused timing first, then the attributed replay. Both cover
      // every chunk of the prompt.
      const double prefillBefore = executor.telemetry().totalPrefillGpuSeconds;
      prefill(executor, lanes[0], prompt, answer);
      const double prefillFused =
          executor.telemetry().totalPrefillGpuSeconds - prefillBefore;
      if (attribute) {
        executor.end(lanes[0].id);
        BackendInstrumentation::setDispatchProfiling(backend, true);
        prefill(executor, lanes[0], prompt, answer);
        BackendInstrumentation::setDispatchProfiling(backend, false);
        Table prefillTable;
        accumulate(prefillTable,
                   BackendInstrumentation::takeDispatchProfile(backend));
        print("prefill " + std::to_string(prompt.size()) + " rows", prefillTable,
              1.0, prefillFused);
      } else {
        std::printf("== prefill %zu rows: %.2f ms fused ==\n", prompt.size(), prefillFused * 1e3);
      }

      const model::ExpertStore *experts = model.expertStore();
      auto profileWidth = [&](const char *title, std::span<Lane> active) {
        if (laneRows)
          model::RuntimeInstrumentation::forceStepRows(executor, *laneRows * static_cast<uint32_t>(active.size()));
        std::vector<CycleTiming> fused;
        static_cast<void>(model::RuntimeInstrumentation::takeStepChoices(executor));
        answerCycles.clear();
        outputDigest = 0xcbf29ce484222325ULL;
        for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
          fused.push_back(decodeCycle(backend, executor, active));
          refill(active);
        }
        // Attribute only the timed cycles. Replays, --experts and --census
        // run more cycles and would inflate the per-cycle counts below.
        const auto measured = experts ? experts->stats() : model::ExpertStoreStats{};
        std::printf("%s output digest %016llx\n", title, static_cast<unsigned long long>(outputDigest));
        if (stepLog)
          for (const AnswerCycle &answer : answerCycles)
            std::printf("%s answer cycle: lane %u, cycle %u, rows %u, tokens %u\n", title, answer.lane, answer.cycle,
                        answer.rows, answer.tokens);
        if (stepLog)
          for (const auto &choice : model::RuntimeInstrumentation::takeStepChoices(executor)) {
            std::printf("%s step: %u rows at lane cap %u (expected %.3f, cost %.2f ms), verified %u, "
                        "retained %u, wall %.2f ms, gpu %.2f ms, k %.4f, floor %.4f\n",
                        title, choice.rows, choice.laneCap, choice.expected, choice.cost, choice.verified,
                        choice.retained, choice.wallMilliseconds, choice.gpuMilliseconds, choice.contextCost,
                        choice.floor);
          }
        // The cycles in the order they ran, and their mean: a greedy prompt
        // runs the same cycle sequence every time, so two builds compare
        // cycle by cycle; the median alone may pick a different cycle.
        double fusedSum = 0.0;
        std::printf("\n%s: fused gpu ms in order:", title);
        for (const CycleTiming &timing : fused) {
          std::printf(" %.2f", timing.gpuSeconds * 1e3);
          fusedSum += timing.gpuSeconds;
        }
        std::printf("\n%s: mean fused gpu %.3f ms\n", title,
                    fusedSum * 1e3 / double(fused.size()));
        std::sort(fused.begin(), fused.end(),
                  [](const CycleTiming &left, const CycleTiming &right) {
                    return left.gpuSeconds < right.gpuSeconds;
                  });
        const CycleTiming median = fused[fused.size() / 2];
        double tokens = 0.0, wall = 0.0;
        for (const CycleTiming &cycle : fused) {
          tokens += cycle.tokens;
          wall += cycle.wallSeconds;
        }
        std::printf("\n%s: median fused gpu %.2f ms, wall %.2f ms, %llu "
                    "command(s) per cycle, %.2f tokens per cycle, %.2f wall ms per token\n",
                    title, median.gpuSeconds * 1e3, median.wallSeconds * 1e3,
                    static_cast<unsigned long long>(median.commands), tokens / fused.size(),
                    wall * 1e3 / tokens);
        Table replayed;
        if (attribute) {
          for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
            BackendInstrumentation::setDispatchProfiling(backend, true);
            static_cast<void>(decodeCycle(backend, executor, active));
            BackendInstrumentation::setDispatchProfiling(backend, false);
            refill(active);
          }
          const std::vector<metal::DispatchTiming> timings =
              BackendInstrumentation::takeDispatchProfile(backend);
          if (!dispatchList.empty()) {
            const std::string path =
                active.size() == 1 ? dispatchList : dispatchList + ".B" + std::to_string(active.size());
            FILE *file = std::fopen(path.c_str(), "w");
            if (!file) throw std::runtime_error("cannot write " + path);
            for (size_t index = 0; index < timings.size(); ++index)
              std::fprintf(file, "%zu %s %.2f\n", index, timings[index].pipelineName.c_str(),
                           timings[index].gpuSeconds * 1e6);
            std::fclose(file);
          }
          accumulate(replayed, timings);
          print(title, replayed, cycles, median.gpuSeconds);
        }
        // Binding 0 of the verified grouping is the selected ids, seven
        // before the last (lane rows). Prefetch predictions don't dispatch a verified grouping.
        const auto routedCycle = [&] {
          BackendInstrumentation::snapshotEvery(backend, "moe_group_routes_verified", 7);
          static_cast<void>(decodeCycle(backend, executor, active));
          BackendInstrumentation::snapshotEvery(backend, {}, 0);
          uint32_t verifiedRows = 0;
          for (uint32_t lane = 0; lane < active.size(); ++lane)
            verifiedRows += model::RuntimeInstrumentation::lastVerifyRows(executor, lane);
          return routingOf(BackendInstrumentation::takeSnapshots(backend), routesPerToken, verifiedRows);
        };
        // PLOUF_ROUTES: a line a MoE visit of PLOUF_ROUTE_CYCLES cycles, "cycle visit rows : ids", for studying the
        // routing beside the cycles' own record (PLOUF_RECORD, whose last lines these cycles are).
        if (const char *path = std::getenv("PLOUF_ROUTES")) {
          const char *count = std::getenv("PLOUF_ROUTE_CYCLES");
          std::FILE *file = std::fopen(path, "w");
          if (!file) throw std::runtime_error("cannot write the routes");
          for (uint32_t cycle = 0; cycle < (count ? std::strtoul(count, nullptr, 10) : 100); ++cycle) {
            BackendInstrumentation::snapshotEvery(backend, "moe_group_routes_verified", 7);
            static_cast<void>(decodeCycle(backend, executor, active));
            BackendInstrumentation::snapshotEvery(backend, {}, 0);
            const uint32_t rows = model::RuntimeInstrumentation::lastVerifyRows(executor, 0);
            uint32_t visit = 0;
            for (const auto &snapshot : BackendInstrumentation::takeSnapshots(backend)) {
              std::fprintf(file, "%u %u %u", cycle, visit++, rows);
              for (uint32_t row = 0; row < rows; ++row)
                for (uint32_t k = 0; k < 8; ++k) {
                  uint32_t id = 0;
                  std::memcpy(&id, snapshot.buffer.data() + (uint64_t{row} * routesPerToken + k) * sizeof(id), sizeof(id));
                  std::fprintf(file, " %u", id);
                }
              std::fputc('\n', file);
            }
            refill(active);
          }
          std::fclose(file);
        }
        if (routedExperts) {
          printExperts(title, routedCycle());
          refill(active);
        }
        if (census) {
          // Each captured cycle runs as usual, its MoE selections copied.
          std::vector<std::vector<metal::CapturedCommand>> captured;
          std::vector<Routing> routing;
          for (uint32_t cycle = 0; cycle < censusCycles; ++cycle) {
            BackendInstrumentation::captureCommands(backend, true);
            routing.push_back(routedCycle());
            BackendInstrumentation::captureCommands(backend, false);
            captured.push_back(BackendInstrumentation::takeCapturedCommands(backend));
            refill(active);
          }
          if (std::getenv("PLOUF_MOE_LAB")) moeLab(backend, captured.front());
          else if (std::getenv("PLOUF_TRELLIS_LAB")) trellisLab(backend, captured.front());
          else if (const char *path = std::getenv("PLOUF_MIX_DUMP")) mixDump(backend, captured.front(), path);
          else if (std::getenv("PLOUF_HYPER_LAB")) hyperLab(backend, captured.front());
          else
          printCensus(backend, title, captured, routing, replayed, attribute ? cycles : 0, median.gpuSeconds);
        }
        return measured;
      };
      // The streamed experts each width's cycles read (--expert-memory): per
      // cycle, the routed experts, those not resident and of them those read
      // ahead whole (prefetched), the experts read ahead whole, the bytes
      // read, and the loads' host steps (pickup: the GPU's work before a step
      // to the runner taking it up; work: reading and staging; resume: its
      // end to the GPU's work after it), which tell what a cycle waits for
      // the SSD and for the round trips, and what of its read-ahead no load
      // took.
      const auto profileExperts = [&](const std::string &width, std::span<Lane> active) {
        const model::ExpertStoreStats before = experts ? experts->stats() : model::ExpertStoreStats{};
        const auto after = profileWidth((width + " decode cycle").c_str(), active);
        if (!experts) return;
        // Latencies don't split by cycle: report the run's so far, this
        // width's extra cycles included like the earlier widths'.
        const model::ExpertStoreStats run = experts->stats();
        const model::ExpertStoreStats::Use &u = after.uses[1], &b = before.uses[1], &r = run.uses[1];
        const double perCycle = 1.0 / cycles;
        const auto mean = [](const model::LatencyStats &stats) {
          return stats.count ? stats.totalMilliseconds / stats.count : 0.0;
        };
        std::printf("experts %s: %llu of %llu resident in %llu MiB; per cycle %.1f block loads, %.1f routed, %.1f "
                    "not resident, %.1f prefetched, %.1f read ahead, %.2f MiB read; host step work mean %.3f p50 "
                    "%.3f p95 %.3f ms, pickup mean %.3f ms, resume mean %.3f ms over the run\n",
                    width.c_str(), (unsigned long long)after.resident, (unsigned long long)after.experts,
                    (unsigned long long)(after.capBytes >> 20), (u.loads - b.loads) * perCycle,
                    (u.routed - b.routed) * perCycle, (u.read - b.read) * perCycle,
                    (u.prefetched - b.prefetched) * perCycle, (u.readAhead - b.readAhead) * perCycle,
                    (u.readBytes - b.readBytes) * perCycle / (1 << 20), mean(r.work), r.work.p50Milliseconds,
                    r.work.p95Milliseconds, mean(r.pickup), mean(r.resume));
      };
      profileExperts("B1", std::span<Lane>(&lanes[0], 1));
      // Add one lane at a time so M16 and M24 paths are measured too.
      for (uint32_t index = 1; index < widths; ++index) {
        prefill(executor, lanes[index], promptOf(index), answer);
        profileExperts("B" + std::to_string(index + 1), std::span<Lane>(lanes.data(), index + 1));
      }

      // A streamed table's stages and reads over the whole run (--ple-memory),
      // which tell what reading its rows from its source costs, and how many
      // of the stages that read rows read them through the file cache
      // (--ple-file-cache on or auto).
      if (const model::SparseRowStore *store = model.streamedTable()) {
        const model::SparseRowStats stats = store->stats();
        for (uint32_t use = 0; use < model::kSparseRowUses; ++use) {
          const model::SparseRowStats::Use &u = stats.uses[use];
          std::printf("table %s %s: %llu stages, %llu ids, %llu distinct, %llu hit, %llu read; stage mean %.3f "
                      "p50 %.3f p95 %.3f p99 %.3f max %.3f ms; %llu of %llu reading stages (%.1f%%) and %llu rows "
                      "read through the file cache\n",
                      stats.table.c_str(), use == 0 ? "prefill" : "decode", (unsigned long long)u.stages,
                      (unsigned long long)u.requestedRows, (unsigned long long)u.uniqueRows,
                      (unsigned long long)u.hitRows, (unsigned long long)u.readRows,
                      u.stage.count ? u.stage.totalMilliseconds / u.stage.count : 0.0, u.stage.p50Milliseconds,
                      u.stage.p95Milliseconds, u.stage.p99Milliseconds, u.stage.maximumMilliseconds,
                      (unsigned long long)u.cachedStages, (unsigned long long)u.readStages,
                      u.readStages ? 100.0 * double(u.cachedStages) / double(u.readStages) : 0.0,
                      (unsigned long long)u.cachedReadRows);
        }
        std::printf("table %s reads: %llu bytes, %llu prefetched rows; a row's read p50 %.3f p95 %.3f p99 %.3f ms\n",
                    stats.table.c_str(), (unsigned long long)stats.readBytes,
                    (unsigned long long)stats.prefetchReadRows, stats.read.p50Milliseconds, stats.read.p95Milliseconds,
                    stats.read.p99Milliseconds);
        if (const std::optional<model::CachedSpansStats> &spans = stats.fileCache)
          std::printf("table %s file cache: %.1f MiB of its files, %s now; %llu samples of the host, "
                      "%llu drops\n",
                      stats.table.c_str(), double(spans->bytes) / double(1 << 20),
                      spans->cached ? "cached" : "uncached", (unsigned long long)spans->samples,
                      (unsigned long long)spans->drops);
      }
      for (uint32_t index = 0; index < widths; ++index)
        executor.end(lanes[index].id);
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "decode-profile: " << error.what() << '\n';
      return 1;
    }
  }
}
