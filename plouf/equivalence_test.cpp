// Independent full scan for multi-lookup, including a wrapped 4096-token window.
#include "model/LookupProposals.hpp"
#include "model/StepCosts.hpp"
#include <algorithm>
#include <cassert>
#include <random>

using namespace splash::model;

static std::vector<uint32_t> scan(const LookupIndex &index, size_t count) {
  const auto tokens = index.tokens();
  auto match = index.match();
  if (!match.length || !count) return {};
  const auto key = tokens.last(match.length);
  std::vector<size_t> starts{match.end + 1};
  for (size_t s = match.end; s >= key.size() && tokens.size() - s < 4096 && starts.size() < 4; --s)
    if (std::equal(key.begin(), key.end(), tokens.begin() + (s - key.size())))
      starts.push_back(s);
  for (size_t d = 0; starts.size() > 1 && d < count; ++d) {
    unsigned best = 1;
    uint32_t winner = 0;
    for (auto s : starts) {
      if (s + d >= tokens.size()) continue;
      unsigned votes = 0;
      for (auto t : starts)
        votes += t + d < tokens.size() && tokens[s + d] == tokens[t + d];
      if (votes > best) {
        best = votes;
        winner = tokens[s + d];
      }
    }
    if (best == 1) break;
    std::erase_if(starts, [&](auto s) { return s + d >= tokens.size() || tokens[s + d] != winner; });
  }
  const auto path = tokens.subspan(starts.front(), std::min(count, tokens.size() - starts.front()));
  return {path.begin(), path.end()};
}

int main() {
  std::mt19937 gen(731);
  for (uint32_t alphabet : {1, 4, 12, 1000}) {
    LookupIndex index;
    index.enableConsensus();
    for (int i = 0; i < 14000; ++i) {
      uint32_t token = gen() % alphabet;
      index.append({&token, 1});
      const unsigned depth = gen() % 16;
      const auto got = index.consensus(depth);
      const auto want = scan(index, depth);
      assert(std::ranges::equal(got, want));
    }
  }

  // Verify cache invalidation for calibration reloads and constrained cycles.
  const std::array<uint32_t, 3> classes{1, 5, 9};
  StepCosts costs(1, classes, 16, true);
  std::array<float, 15> p{};
  p.fill(1);
  const std::array<std::span<const float>, 1> curves{p};
  std::string first;
  for (double ms : {8.0, 20.0}) {
    costs.measure(1, std::array{std::vector<double>(costs.steps(1).size(), ms)});
    if (first.empty()) first = costs.text(1);
    assert(costs.choose(curves).milliseconds == ms);
    assert(costs.choose(curves).step.rows == 16);
    assert(costs.choose(curves, {}, ms - 1).step.rows == 1);
  }
  costs.recall(1, first);
  assert(costs.choose(curves).milliseconds == 8);
  costs.forget();
  assert(costs.choose(curves).step.rows == 8 && costs.choose(curves).milliseconds == 0);
}
