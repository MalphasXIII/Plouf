// The online refinement of a lone lane's step costs (PLOUF_ADAPTIVE=1).
// No model, no Metal: cycles whose times are made here.
#include "model/StepCosts.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>

using plouf::model::StepCosts;

#define CHECK(...)                                                                                                     \
  do {                                                                                                                 \
    if (!(__VA_ARGS__)) {                                                                                              \
      std::fprintf(stderr, "adaptive_test:%d: %s\n", __LINE__, #__VA_ARGS__);                                          \
      std::exit(1);                                                                                                    \
    }                                                                                                                  \
  } while (0)

constexpr std::array<uint32_t, 5> kClasses{1, 3, 9, 13, 16};   // points 1 2 3 8 9 12 13 15 16
const std::vector<double> kTrue{22.6, 24.1, 24.7, 28.4, 29.8, 30.7, 31.3, 32.1, 32.2};
const std::string kWrong8 = "1:8:22.6 2:8:24.1 3:8:24.7 8:8:30.6 9:16:29.8 12:16:30.7 13:16:31.3 15:16:32.1 16:16:32.2";

StepCosts made(const char *mode, bool rising = true, uint32_t lanes = 1) {
  setenv("PLOUF_ADAPTIVE", mode, 1);
  return StepCosts(lanes, kClasses, lanes * 16, rising);
}
StepCosts exact() {
  StepCosts costs = made("0");
  costs.measure(1, std::vector(3, kTrue));
  return costs;
}
// What serving adds to a step here: 2.5 ms whatever its rows, and 0.1 ms a
// pass over a thousand tokens of history.
double served(const StepCosts &truth, uint32_t rows, uint64_t history) {
  return truth.refinement(rows).base + 2.5 + 0.1 * (rows > 8 ? 2 : 1) * double(history) / 1000;
}
void observe(StepCosts &costs, uint32_t rows, uint64_t history, double ms) {
  costs.observeContext({1, rows, rows > 8 ? 16U : 8U}, std::array{rows}, std::array{history}, ms);
}
// Cycles of mixed texts, each at the step chosen for it, in the time `time` gives.
void serve(StepCosts &costs, int cycles, uint64_t history,
           const std::function<double(uint32_t rows, uint64_t history, std::mt19937_64 &)> &time, uint32_t seed = 1) {
  std::mt19937_64 random(seed);
  std::uniform_real_distribution unit(0.0, 1.0);
  for (int cycle = 0; cycle < cycles; ++cycle) {
    const double agreement = 0.45 + 0.52 * unit(random);
    std::vector<float> chances;
    for (double chance = agreement; chances.size() < 15; chance *= agreement) chances.push_back(float(chance));
    const std::array<std::span<const float>, 1> lane{chances};
    const uint32_t rows = costs.choose(lane, std::array{history}).step.rows;
    observe(costs, rows, history, time(rows, history, random));
  }
}
double own(const StepCosts &costs, uint32_t rows) {
  const auto now = costs.refinement(rows);
  return now.correction - now.common;
}

// Off, on a dense target and on more lanes, no cycle moves a price.
void offByDefault() {
  const std::vector<float> chances(15, 0.9F);
  const std::array<std::span<const float>, 1> lane{chances};
  for (StepCosts costs : {made("0"), made("1", false), made("1", true, 4)}) {
    CHECK(!costs.adaptiveEnabled());
    costs.measure(1, std::vector(3, std::vector<double>(costs.steps(1).size(), 10.0)));
    for (int i = 0; i < 200; ++i) observe(costs, 8, 0, 14.0);
    CHECK(costs.choose(lane).milliseconds == 10.0 && costs.refinement(8).correction == 0.0 && !costs.refined());
  }
  unsetenv("PLOUF_ADAPTIVE");
  CHECK(!StepCosts(1, kClasses, 16, true).adaptiveEnabled());
}

// Cycles of one step alone teach what every step costs over the table, which
// favours no other step, tried or not.
void commonPart() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.measure(1, std::vector(3, kTrue));
  for (int i = 0; i < 500; ++i) observe(costs, 8, 0, served(truth, 8, 0));
  for (uint32_t rows = 1; rows <= 16; ++rows) CHECK(std::fabs(costs.refinement(rows).correction - 2.5) < 1e-6);
  CHECK(costs.refinement(8).cycles == 500 && costs.refinement(9).cycles == 0);
  costs.forget();
  costs.measure(1, std::vector(3, kTrue));
  CHECK(costs.refinement(8).correction == 0.0 && costs.refinement(8).cycles == 0);
}

// The initial table prices 8 rows 7.7% too dear, a real draw's error: the
// chosen steps alone, 8 among them again, bring it back.
void wrongTableRecovers() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.recall(1, kWrong8);
  serve(costs, 6000, 2000, [&](uint32_t rows, uint64_t history, std::mt19937_64 &random) {
    return served(truth, rows, history) * (1 + std::normal_distribution(0.0, 0.03)(random));
  });
  CHECK(own(costs, 8) < -1.4 && own(costs, 8) > -2.8);
  // Every step it takes is priced within 2.5% of what it takes.
  for (const uint32_t rows : {3U, 6U, 8U, 12U, 16U}) {
    const auto now = costs.refinement(rows);
    CHECK(now.cycles > 0 && std::fabs(now.base + now.correction + 0.1 * (rows > 8 ? 4 : 2) - served(truth, rows, 2000)) <
                                0.025 * served(truth, rows, 2000));
  }
}

// A step priced so dear that no cycle would take it is tried all the same.
void noLock() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.measure(1, std::vector(3, kTrue));
  std::vector<float> chances(15, 1.0F);
  const std::array<std::span<const float>, 1> lane{chances};
  std::array<int, 17> taken{};
  for (int cycle = 0; cycle < 6400; ++cycle) {
    const auto rows = costs.choose(lane).step.rows;
    ++taken[rows];
    observe(costs, rows, 0, served(truth, rows, 0));
  }
  // 15 rows alone lie within kNear of 16's rate; one cycle in 64 explores.
  CHECK(taken[15] >= 40 && taken[16] >= 6300 && taken[15] + taken[16] == 6400);
}

// Other work on the Mac, a third of the time at 20 to 40% more: the prices
// stay the true table's, within 3% of one another, no single cycle moves one
// by more than 0.3%, and nothing learned then is kept.
void contention() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.recall(1, kWrong8 + " v2:8:1");
  std::mt19937_64 other(9);
  std::uniform_real_distribution unit(0.0, 1.0);
  int burst = 0;
  double slow = 0.0, before = 0.0;
  for (int slice = 0; slice < 6000; ++slice) {
    serve(costs, 1, 1000, [&](uint32_t rows, uint64_t history, std::mt19937_64 &random) {
      if (--burst < 0) {
        const bool busy = unit(other) < 0.33;
        burst = 1 + int(10 * unit(other)), slow = busy ? 0.2 + 0.2 * unit(other) : 0.0;
      }
      return served(truth, rows, history) * (1 + std::normal_distribution(0.0, 0.02)(random)) * (1 + slow);
    }, 100 + slice);
    const double now = costs.refinement(16).correction;
    if (slice > 500) CHECK(std::fabs(now - before) < 0.003 * 32.2);
    before = now;
    CHECK(!costs.refined());
  }
  CHECK(costs.disturbed() > 0.05);
  for (const uint32_t rows : {3U, 8U, 16U})
    CHECK(std::fabs(costs.refinement(rows).base + own(costs, rows) - truth.refinement(rows).base) <
          0.03 * truth.refinement(rows).base);
}

// A longer history costs passes, not rows; and a Mac slower for good is
// learned after a run of slow cycles.
void histories() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.measure(1, std::vector(3, kTrue));
  const auto time = [&](uint32_t rows, uint64_t history, std::mt19937_64 &random) {
    return served(truth, rows, history) * (1 + std::normal_distribution(0.0, 0.02)(random));
  };
  for (int turn = 0; turn < 6; ++turn) serve(costs, 500, turn % 2 ? 30000 : 1000, time, turn);
  const std::vector<float> sure(15, 1.0F);
  const std::array<std::span<const float>, 1> lane{sure};
  for (const uint64_t history : {uint64_t{1000}, uint64_t{30000}}) {
    StepCosts copy = costs;
    const auto choice = copy.choose(lane, std::array{history});
    CHECK(std::fabs(choice.milliseconds - served(truth, choice.step.rows, history)) < 1.2);
  }
  for (int i = 0; i < 400; ++i) observe(costs, 16, 1000, 1.25 * served(truth, 16, 1000));
  CHECK(costs.refinement(16).correction > 6.0);
}

// A quiet run replaces a kept table whose 8 rows are in doubt, once, by a
// line this build recalls, 8 rows corrected and the common part left out.
void replacesDoubt() {
  const StepCosts truth = exact();
  StepCosts costs = made("1");
  costs.recall(1, kWrong8 + " v2:8:1");
  std::optional<std::string> line;
  int cycles = 0;
  for (; !line && cycles < 20000; ++cycles) {
    serve(costs, 1, 1000, [&](uint32_t rows, uint64_t history, std::mt19937_64 &random) {
      return served(truth, rows, history) * (1 + std::normal_distribution(0.0, 0.02)(random));
    }, cycles);
    line = costs.refined();
  }
  CHECK(line && cycles > 2048 && !costs.refined());
  StepCosts next = made("0");
  next.recall(1, *line);
  CHECK(next.measured(1) && !next.doubtful(1) && next.suspects(1).empty());
  for (const uint32_t rows : {3U, 8U, 16U})
    CHECK(std::fabs(next.refinement(rows).base / truth.refinement(rows).base - 1) < 0.03);
  // A table without doubt is not replaced.
  StepCosts sound = made("1");
  sound.recall(1, kWrong8 + " v2:0:1");
  serve(sound, 2000, 0, [&](uint32_t rows, uint64_t history, std::mt19937_64 &) { return served(truth, rows, history); });
  CHECK(!sound.refined());
}

int main() {
  offByDefault();
  commonPart();
  wrongTableRecovers();
  noLock();
  contention();
  histories();
  replacesDoubt();
  std::puts("adaptive_test: PASS");
}
