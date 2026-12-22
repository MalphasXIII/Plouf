// Standalone CPU benchmark. See benchmarks/README.md for the baseline revision.
#include "model/LookupProposals.hpp"
#include "model/StepCosts.hpp"
#include "model/VerifyBudget.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace plouf::model;

template<class Run>
void timed(const char *label, unsigned n, Run run) {
  const auto start = std::chrono::steady_clock::now();
  const auto checksum = run(n);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  std::cout << label << ' ' << std::chrono::duration<double, std::nano>(elapsed).count() / n
            << " ns/op checksum " << checksum << '\n';
}

template<class Index>
void track(Index &index) {
  if constexpr (requires { index.enableConsensus(); })
    index.enableConsensus();
}

int main() {
  unsetenv("PLOUF_ADAPTIVE");
  std::mt19937 rand(42);
  // Repeat short phrases amid variable suffixes. Include the cost of indexing.
  std::vector<uint32_t> stream(120000);
  for (size_t i = 0; i < stream.size(); ++i)
    stream[i] = i % 8 == 0 ? rand() % 1024 : i % 8;
  timed("lookup", stream.size()/4, [&](unsigned n) {
    LookupIndex index;
    track(index);
    uint64_t sum = 0;
    for (unsigned i = 0; i < n; ++i) {
      index.append(std::span(stream).subspan(i*4, 4));
      for (uint32_t token : index.consensus(7))
        sum = sum*31 + token;
    }
    return sum;
  });
  const std::array<uint32_t, 4> classes{1, 3, 5, 9};
  StepCosts costs(1, classes, 16, true);
  std::vector<double> times;
  for (auto s : costs.steps(1)) times.push_back(24.0 + s.rows);
  costs.measure(1, std::array{times});
  std::array<float, 15> p{};
  for (unsigned i = 0; i < p.size(); ++i) p[i] = 0.95F/(i+1);
  timed("choose", 300000, [&](unsigned n) {
    uint64_t sum = 0;
    for (unsigned i = 0; i < n; ++i) {
      const std::array<std::span<const float>, 1> curves{std::span(p).first(i%16)};
      auto c = costs.choose(curves, std::array<uint64_t, 1>{i}, 25+i%18);
      sum = 31*sum + c.step.rows;
    }
    return sum;
  });
  // A cycle's choice and its lesson under the online refinement.
  setenv("PLOUF_ADAPTIVE", "1", 1);
  StepCosts refined(1, classes, 16, true);
  unsetenv("PLOUF_ADAPTIVE");
  refined.measure(1, std::array{times});
  timed("refine", 300000, [&](unsigned n) {
    uint64_t sum = 0;
    for (unsigned i = 0; i < n; ++i) {
      const std::array<std::span<const float>, 1> curves{std::span(p).first(i%16)};
      const std::array<uint64_t, 1> history{1000 + i%4096};
      const auto step = refined.choose(curves, history).step;
      refined.observeContext(step, std::array{step.rows}, history, 27.0 + step.rows + i%3);
      sum = 31*sum + step.rows;
    }
    return sum;
  });
  VerifyBudget budget;
  std::array<VerifyBudget::Lane, 1> lane{};
  for (unsigned i = 0; i < VerifyBudget::kPositions; ++i)
    lane[0].labels.push_back({i, 0.3F, true});
  // Switch from mixed samples to greedy only once both windows are full.
  for (unsigned i = 0; i < 1280; ++i) {
    lane[0].samples = i%2;
    lane[0].labels[0].accepted = (i%3 != 0);
    budget.observe(lane);
  }
  lane[0].samples = false;
  timed("observe", 4096, [&](unsigned n) {
    for (unsigned i = 0; i < n; ++i) {
      lane[0].labels[0].accepted = (i%3 != 0);
      budget.observe(lane);
    }
    return budget.acceptance(false).slope;
  });
}
