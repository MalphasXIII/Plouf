// The startup calibration of a lone lane: replays, suspect
// points, the kept line and its check. No model, no Metal.
#include "model/Model.hpp"
#include "model/StepCosts.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>

using plouf::model::ExecutionLimits;
using plouf::model::StepCosts;
using Passes = std::vector<std::vector<double>>;

#define CHECK(...)                                                                                                     \
  do {                                                                                                                 \
    if (!(__VA_ARGS__)) {                                                                                              \
      std::fprintf(stderr, "calibration_test:%d: %s\n", __LINE__, #__VA_ARGS__);                                       \
      std::exit(1);                                                                                                    \
    }                                                                                                                  \
  } while (0)

// The points of Qwen4-35B-A3B on an M6: 1 2 3 8 at the narrow cap, 9 12 13 15 16 at the wide one.
constexpr std::array<uint32_t, 5> kClasses{1, 3, 9, 13, 16};
const std::vector<double> kQuiet{22.6, 24.1, 24.7, 28.4, 29.8, 30.7, 31.3, 32.1, 32.2};
const std::string kOldLine = "1:8:22.6306 2:8:24.0961 3:8:24.6944 8:8:28.4221 9:16:29.7808 12:16:30.6958 "
                             "13:16:31.3493 15:16:32.2329 16:16:32.1592";
const std::vector<double> kBusy{24.95, 26.85, 28.25, 32.74, 36.14, 37.30, 38.16, 35.47, 35.00};

StepCosts lone() { return StepCosts(1, kClasses, 16, true); }
std::vector<double> times(double factor, std::vector<double> from = kQuiet) {
  for (double &ms : from) ms *= factor;
  return from;
}
double at(const StepCosts &costs, size_t point) { return costs.points(1)[point].milliseconds; }
bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }

// The price the lone lane's fast path gives its 16 rows is the table's now.
void pricesFollow(const StepCosts &costs) {
  const std::vector<float> sure(15, 1.0F);
  const std::array<std::span<const float>, 1> lane{sure};
  const auto choice = costs.choose(lane);
  if (costs.measured(1))
    CHECK(choice.step.rows == 16 && choice.milliseconds == costs.points(1).back().milliseconds);
  else
    CHECK(choice.step.rows == 8 && choice.milliseconds == 0.0);
}

void orders() {
  std::set<size_t> firsts;
  for (uint32_t pass = 0; pass < 6; ++pass) {
    const auto order = StepCosts::order(9, pass);
    CHECK(order.size() == 10 && std::set(order.begin() + 1, order.end()).size() == 9);
    for (size_t i = 1; i < order.size(); ++i) CHECK(order[i] == (order[i - 1] + 1) % 9);
    firsts.insert(order[1]);
  }
  CHECK(firsts == std::set<size_t>({0, 3, 6}));
  CHECK(StepCosts::order(1, 5) == std::vector<size_t>({0, 0}) && StepCosts::order(2, 1) == std::vector<size_t>({0, 1, 0}));
  for (const uint32_t lanes : {1U, 4U, 8U}) {
    const StepCosts each(lanes, kClasses, ExecutionLimits::stepRows(lanes), true);
    each.requireRunway(ExecutionLimits::decodeWarmupBlock, ExecutionLimits::runwayPages(1, lanes, 1));
    // The untimed step's rows are counted with the timed ones'.
    const auto steps = each.steps(1);
    for (uint32_t pass = 0; pass < 3; ++pass) {
      uint32_t rows = 1 + StepCosts::kWideCap;
      for (const size_t step : StepCosts::order(steps.size(), pass)) rows += steps[step].laneCap;
      CHECK(StepCosts::laneBlocks(steps) * PLOUF_TARGET_KV_BLOCK_TOKENS >= rows);
    }
  }
}

using Steps = std::vector<size_t>;

// Three replays that agree are enough; a point whose replays do not is timed
// again alone, seven times at the most.
void threeToSeven() {
  StepCosts costs = lone();
  costs.measure(1, Passes{times(1.0), times(1.01), times(1.02)});
  CHECK(costs.suspects(1).empty() && near(at(costs, 3), 28.4 * 1.01));
  Passes replays{times(1.0), times(1.0), times(1.0)};
  replays[1][3] *= 1.10, replays[2][3] *= 1.035;
  costs.measure(1, replays);
  CHECK(costs.suspects(1) == Steps{3} && near(at(costs, 3), 28.4 * 1.035));
  // Two undisturbed replays more, after a slowed one: the three fastest agree.
  const Steps eight{3};
  costs.retime(1, eight, std::array{28.4 * 1.2});
  CHECK(costs.suspects(1) == eight);
  costs.retime(1, eight, std::array{28.4 * 1.01});
  CHECK(costs.suspects(1) == eight);
  costs.retime(1, eight, std::array{28.4 * 1.005});
  CHECK(costs.suspects(1).empty() && near(at(costs, 3), 28.4 * 1.005) && costs.retimed() == 1);
  // The others did not move, and their prices follow.
  for (const size_t other : {0, 1, 2, 4, 5, 6, 7, 8}) CHECK(at(costs, other) == kQuiet[other]);
  pricesFollow(costs);
  costs.finish(1);
  CHECK(!costs.doubtful(1));
  // Never agreeing: seven replays, then in doubt.
  costs.measure(1, replays);
  uint32_t more = 0;
  for (; !costs.suspects(1).empty(); ++more) costs.retime(1, eight, std::array{28.4 * (1.2 + 0.1 * more)});
  costs.finish(1);
  CHECK(more == 4 && costs.doubtful(1) == 1 && costs.record(1).ends_with(" v2:8:1"));
  // Bad replays are refused.
  for (const auto &bad : {std::vector<double>{}, std::vector<double>{NAN}, std::vector<double>{1.0, 1.0}}) {
    bool threw = false;
    try {
      costs.retime(1, eight, bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
}

// Other work that slowed all three replays of a point alike: they agree, and
// the table's shape tells.
void shapes() {
  const auto suspectsOf = [](size_t point, double factor) {
    std::vector<double> replay = kQuiet;
    replay[point] *= factor;
    StepCosts costs = lone();
    costs.measure(1, Passes(3, replay));
    return costs.suspects(1);
  };
  CHECK(suspectsOf(0, 1.0).empty());
  // 8 rows 8% too dear pass 9's: both, as either may be wrong.
  const Steps both = suspectsOf(3, 1.08);
  CHECK(std::ranges::count(both, size_t{3}) && std::ranges::count(both, size_t{4}));
  // 9 rows 7% too dear: a jump of 12%.
  CHECK(std::ranges::count(suspectsOf(4, 1.07), size_t{4}));
  // 15 rows above 16.
  CHECK(suspectsOf(7, 1.04) == Steps({7, 8}));
  // Off the line of its neighbours, without passing one.
  CHECK(std::ranges::count(suspectsOf(1, 1.02), size_t{1}));
  // The table a compiler distorted, which 0.5.0 kept.
  StepCosts busy = lone();
  busy.measure(1, Passes(3, kBusy));
  for (const size_t point : {3, 4, 6, 7, 8}) CHECK(std::ranges::count(busy.suspects(1), point));
  // A Mac whose steps do cost that ends with it, the falling points at their
  // mean, and is not in doubt; and no later start goes over its shape again.
  uint32_t passes = 0;
  for (Steps which = busy.suspects(1); !which.empty(); which = busy.suspects(1), ++passes) {
    std::vector<double> again;
    for (const size_t step : which) again.push_back(kBusy[step]);
    busy.retime(1, which, again);
  }
  busy.finish(1);
  CHECK(passes == 4 && !busy.doubtful(1));
  for (size_t point = 5; point < 9; ++point) CHECK(at(busy, point) >= at(busy, point - 1));
  StepCosts kept = lone();
  kept.recall(1, busy.record(1));
  CHECK(kept.suspects(1).empty());
  // A dense target's classes, and more lanes, cost what they do.
  StepCosts dense(1, kClasses, 16, false);
  std::vector<double> falling(dense.steps(1).size());
  for (size_t i = 0; i < falling.size(); ++i) falling[i] = 30.0 - double(i);
  dense.measure(1, Passes(3, falling));
  CHECK(dense.suspects(1).empty());
  dense.finish(1);
  CHECK(dense.points(1).back().milliseconds == falling.back());
}

// A recalled table: a pass over it finds the points too dear, which alone
// are timed again; a slower Mac now changes nothing.
void recalled() {
  StepCosts costs = lone();
  costs.recall(1, kOldLine);
  CHECK(costs.measured(1) && costs.suspects(1).empty() && costs.record(1) == kOldLine);
  costs.check(1, times(1.5));
  costs.check(1, times(0.98));
  CHECK(costs.suspects(1).empty() && costs.text(1) == kOldLine);
  // The other bad table 0.5.0 kept, 8 rows at 29.98.
  std::string bad = kOldLine;
  bad.replace(bad.find("28.4221"), 7, "29.98");
  costs.recall(1, bad);
  std::vector<double> now = kQuiet;
  costs.check(1, now);
  CHECK(costs.suspects(1) == Steps{3} && at(costs, 3) == 28.4);
  costs.retime(1, Steps{3}, std::array{28.5});
  costs.retime(1, Steps{3}, std::array{28.6});
  CHECK(costs.suspects(1).empty() && near(at(costs, 3), 28.5) && near(at(costs, 4), 29.7808));
  pricesFollow(costs);
  // A suspect shape under a busy Mac never raises a recalled cost.
  costs.recall(1, bad.replace(bad.find("24.0961"), 7, "24.9"));
  const Steps shape = costs.suspects(1);
  CHECK(std::ranges::count(shape, size_t{1}));
  for (int replay = 0; replay < 3; ++replay) costs.retime(1, Steps{1}, std::array{40.0});
  CHECK(near(at(costs, 1), 24.9));
}

// A point in doubt is timed again by the next starts, three in all.
void doubts() {
  std::string line = kOldLine + " v2:8:1";
  for (uint32_t start = 2; start <= StepCosts::kAttempts; ++start) {
    StepCosts costs = lone();
    costs.recall(1, line);
    CHECK(costs.doubtful(1) == 1 && costs.suspects(1).empty());
    costs.check(1, times(1.3));
    CHECK(costs.suspects(1) == Steps{3});
    for (uint32_t more = 0; !costs.suspects(1).empty(); ++more) costs.retime(1, Steps{3}, std::array{40.0 * (1 + more)});
    costs.finish(1);
    CHECK(near(at(costs, 3), 28.4221));
    line = costs.record(1);
    CHECK(line.ends_with(start < StepCosts::kAttempts ? " v2:8:2" : " v2:0:3"));
  }
  StepCosts forgotten = lone();
  forgotten.recall(1, kOldLine + " v2:8:2");
  forgotten.forget();
  CHECK(!forgotten.measured(1) && !forgotten.doubtful(1));
  pricesFollow(forgotten);
  forgotten.measure(1, Passes(3, kQuiet));
  forgotten.finish(1);
  CHECK(forgotten.record(1).ends_with(" v2:0:1"));
}

// Every cut of a line and every character of it changed is refused whole, or
// gives a table of positive costs; none crashes.
void damagedLines() {
  const std::string line = kOldLine + " v2:8:1";
  const auto taken = [](const std::string &text) {
    StepCosts got = lone();
    got.recall(1, text);
    for (const auto &point : got.points(1))
      CHECK(got.measured(1) ? std::isfinite(point.milliseconds) && point.milliseconds > 0 : point.milliseconds == 0.0);
    if (got.measured(1)) {
      got.check(1, std::vector<double>(9, 30.0));
      static_cast<void>(got.suspects(1));
      got.finish(1);
      static_cast<void>(got.record(1));
    }
    const std::vector<float> sure(15, 1.0F);
    const auto choice = got.choose(std::array{std::span<const float>(sure)});
    CHECK(choice.step.rows >= 1 && choice.step.rows <= 16 && (choice.milliseconds > 0.0) == got.measured(1));
    return got.measured(1);
  };
  for (size_t cut = 0; cut < line.size(); ++cut) taken(line.substr(0, cut));
  for (size_t at = 0; at < line.size(); ++at)
    for (const char other : {'x', '-', ' ', ':', '0', '9', '\0'}) {
      std::string changed = line;
      changed[at] = other;
      taken(changed);
    }
  for (const std::string &bad :
       {std::string(), kOldLine + " v2", kOldLine + " v2:1", kOldLine + " v3:0:1", kOldLine + " v2:0:0",
        kOldLine + " v2:512:1", kOldLine + " v2:99999999999999999999999:1", kOldLine + " v2:0:1 x", line + ":4",
        std::string("8:8:0.001 16:16:0.001")})
    CHECK(!taken(bad));
  CHECK(taken(line) && taken(kOldLine) && taken(line + " "));
  // More lanes' runtime takes a lone lane's finished line, and keeps none.
  StepCosts four(4, kClasses, 64, true);
  four.recall(1, line);
  CHECK(four.measured(1));
}

int main() {
  unsetenv("PLOUF_ADAPTIVE");
  orders();
  threeToSeven();
  shapes();
  recalled();
  doubts();
  damagedLines();
  std::puts("calibration_test: PASS");
}
