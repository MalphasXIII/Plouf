#include "model/StepCosts.hpp"

#include "model/Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace plouf::model {
namespace {

// A step of each rows T over `chances.size()` lanes of up to `cap` rows a
// lane, each lane's chances its first cap - 1 (which its tree took in
// order): T's expected accepted tokens, its anchors and its T - lanes
// largest chances, expected[T - lanes]; and the most rows a lane of it
// holds, its anchor and its chances among them, widest[T - lanes].
struct Pool final {
  std::vector<double> expected;
  std::vector<uint32_t> widest;
  // Its passes over history, the sum over lanes of a lane's history in
  // thousands of tokens times the passes its rows take (`contexts` given).
  std::vector<double> passes;
};

// The passes a lane of `rows` rows takes, a pass a draft's block of rows.
uint32_t passesOf(uint32_t rows) { return (rows + StepCosts::kNarrowCap - 1) / StepCosts::kNarrowCap; }

Pool poolOf(std::span<const std::span<const float>> chances, uint32_t cap, std::span<const uint64_t> contexts = {}) {
  const auto history = [&](size_t lane) { return lane < contexts.size() ? double(contexts[lane]) / 1000.0 : 0.0; };
  double anchors = 0.0;
  for (size_t lane = 0; lane < chances.size(); ++lane)
    anchors += history(lane);
  Pool pool{{double(chances.size())}, {1}, {anchors}};
  std::vector<uint32_t> held(chances.size(), 1);
  const auto next = [&](size_t lane) { return chances[lane][held[lane] - 1]; };
  for (;;) {
    // The lane whose next chance is the largest; among equal ones, the lane
    // holding the fewest rows, then the earlier: a forced chain's certain
    // rows beside a first cycle's take the narrow cap where they fit it.
    std::optional<size_t> taker;
    for (size_t lane = 0; lane < chances.size(); ++lane)
      if (held[lane] < std::min<size_t>(chances[lane].size() + 1, cap) &&
          (!taker || next(lane) > next(*taker) || (next(lane) == next(*taker) && held[lane] < held[*taker])))
        taker = lane;
    if (!taker)
      return pool;
    pool.expected.push_back(pool.expected.back() + std::clamp(double(next(*taker)), 0.0, 1.0));
    ++held[*taker];
    pool.widest.push_back(std::max(pool.widest.back(), held[*taker]));
    pool.passes.push_back(pool.passes.back() +
                          (passesOf(held[*taker]) - passesOf(held[*taker] - 1)) * history(*taker));
  }
}

} // namespace

namespace {

// Throws unless there are lanes and the classes start a step of one row and
// rise.
void requireClasses(uint32_t lanes, std::span<const uint32_t> classes) {
  if (!lanes || classes.empty() || classes.front() != 1 || !std::ranges::is_sorted(classes))
    throw std::invalid_argument("invalid step classes");
}

} // namespace

StepCosts::StepCosts(uint32_t runtimeLanes, std::span<const uint32_t> classes, uint32_t mostRows, bool rising,
                     std::span<const uint32_t> between)
    : mostRows_(mostRows), rising_(rising) {
  requireClasses(runtimeLanes, classes);
  // Only a rising target's lone lane has a table every cycle's rows lie in.
  const char *mode = std::getenv("PLOUF_ADAPTIVE");
  adaptive_ = rising && runtimeLanes == 1 && mode && std::string_view(mode) == "1";
  if (!mostRows || !std::ranges::is_sorted(between))
    throw std::invalid_argument("invalid step classes");
  for (const uint32_t lanes : ExecutionLimits::measuredLanes(runtimeLanes)) {
    std::vector<Point> &points = tables_.emplace_back(Table{.lanes = lanes}).points;
    // The narrow cap's last step: a draft's block a lane, or the most rows
    // where they hold less, where the wide cap's point is measured too.
    const uint32_t most = stepRows(lanes), narrow = std::min(lanes * kNarrowCap, most);
    if (most <= lanes)
      throw std::invalid_argument("a step's most rows hold nothing past its lanes' anchors");
    // A class starts where the kernels change and where the cap does.
    std::vector<uint32_t> starts(classes.begin(), classes.end());
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    const auto [end, last] = std::ranges::unique(starts);
    starts.erase(end, last);
    for (size_t i = 0; i < starts.size(); ++i) {
      const uint32_t first = std::max(starts[i], lanes);
      const uint32_t lastRow = std::min(i + 1 < starts.size() ? starts[i + 1] - 1 : most, most);
      // A class of the anchors alone yields a token a lane: the next class
      // beats it wherever a lane's best row has a chance of a few percent.
      if (first > lastRow || lastRow == lanes)
        continue;
      const uint32_t cap = lastRow <= narrow ? kNarrowCap : kWideCap;
      if (rising && first < lastRow) {
        points.push_back({.first = first, .last = first, .cap = cap, .opens = true});
        points.push_back({.first = first + 1, .last = lastRow, .cap = cap, .rises = true});
      } else {
        points.push_back({.first = first, .last = lastRow, .cap = cap});
      }
    }
    // What the wide cap adds to a step of a draft's block a lane, where a
    // lane takes more than a draft's block: from two lanes, after the narrow
    // cap's point there.
    const auto atNarrow = std::ranges::find(points, narrow, &Point::last);
    if (lanes > 1 && atNarrow != points.end())
      points.insert(atNarrow + 1, {.first = narrow, .last = narrow, .cap = kWideCap});
    for (auto point = points.begin(); point != points.end(); ++point) {
      const auto alike = [&](const Point &other) { return point->alike(other); };
      point->derived = std::ranges::binary_search(between, *std::prev(std::ranges::upper_bound(classes, point->last))) &&
                       std::any_of(points.begin(), point, alike) && std::any_of(point + 1, points.end(), alike);
    }
  }
}

StepCosts::Table &StepCosts::table(uint32_t lanes) {
  const auto found = std::ranges::find(tables_, lanes, &Table::lanes);
  if (found == tables_.end())
    throw std::invalid_argument("invalid step lane count");
  return *found;
}

const StepCosts::Table &StepCosts::table(uint32_t lanes) const {
  const auto found = std::ranges::find(tables_, lanes, &Table::lanes);
  if (found == tables_.end())
    throw std::invalid_argument("invalid step lane count");
  return *found;
}

std::span<const StepCosts::Point> StepCosts::points(uint32_t lanes) const { return table(lanes).points; }

std::vector<ops::StepRows> StepCosts::steps(uint32_t lanes) const {
  std::vector<ops::StepRows> steps;
  for (const Point &point : table(lanes).points)
    if (!point.derived)
      steps.push_back({lanes, point.last, point.cap});
  return steps;
}

std::vector<size_t> StepCosts::order(size_t count, uint32_t pass) {
  if (!count)
    throw std::invalid_argument("a pass over no steps");
  const size_t first = count < kReplays ? pass % count : pass % kReplays * count / kReplays;
  std::vector<size_t> order{(first + count - 1) % count};
  for (size_t index = 0; index < count; ++index) order.push_back((first + index) % count);
  return order;
}

uint32_t StepCosts::laneBlocks(std::span<const ops::StepRows> steps) {
  // The prompt's token, the untimed step's rows and the verify block more.
  uint32_t rows = 1 + 2 * kWideCap;
  for (const ops::StepRows &step : steps) rows += step.laneCap;
  return (rows + PLOUF_TARGET_KV_BLOCK_TOKENS - 1) / PLOUF_TARGET_KV_BLOCK_TOKENS;
}

void StepCosts::requireRunway(uint32_t firstBlock, uint32_t runwayBlocks) const {
  for (const Table &each : tables_) {
    const uint32_t blocks = laneBlocks(steps(each.lanes));
    if (firstBlock + each.lanes * blocks > runwayBlocks)
      throw std::logic_error("a lane count's step costs take more blocks than the startup runway");
  }
}

namespace {

double median(std::vector<double> times) {
  std::ranges::sort(times);
  const size_t half = times.size() / 2;
  return times.size() % 2 ? times[half] : 0.5 * (times[half - 1] + times[half]);
}

bool timed(double ms) { return std::isfinite(ms) && ms > 0.0; }

// Makes a lone lane's points of each cap cost no less than those of fewer
// rows, points out of order taking their mean (the least squares fit that
// rises, by pooling neighbours).
void straighten(std::vector<StepCosts::Point> &points) {
  struct Run final {
    double sum;
    size_t count;
    uint32_t cap;
    [[nodiscard]] double mean() const { return sum / double(count); }
  };
  std::vector<Run> runs;
  for (const StepCosts::Point &point : points) {
    runs.push_back({point.milliseconds, 1, point.cap});
    while (runs.size() > 1 && runs.rbegin()[1].cap == runs.back().cap && runs.rbegin()[1].mean() > runs.back().mean()) {
      runs.rbegin()[1].sum += runs.back().sum;
      runs.rbegin()[1].count += runs.back().count;
      runs.pop_back();
    }
  }
  auto point = points.begin();
  for (const Run &run : runs)
    for (size_t i = 0; i < run.count; ++i, ++point)
      if (run.count > 1)
        point->milliseconds = run.mean();
}

// Whether three replays or more agree: the three fastest within kAgree.
bool agree(std::vector<double> times) {
  if (times.size() < StepCosts::kReplays)
    return false;
  std::ranges::partial_sort(times, times.begin() + 3);
  return times[2] <= (1.0 + StepCosts::kAgree) * times[0];
}

// A point's cost from its replays: their median, of the three fastest where
// there are more.
double costOf(std::vector<double> times) {
  if (times.size() > StepCosts::kReplays) {
    std::ranges::partial_sort(times, times.begin() + StepCosts::kReplays);
    times.resize(StepCosts::kReplays);
  }
  return median(std::move(times));
}

} // namespace

void StepCosts::measure(uint32_t lanes, std::span<const std::vector<double>> replays) {
  Table &measuring = table(lanes);
  std::vector<Point> &points = measuring.points;
  const auto steps = static_cast<size_t>(std::ranges::count(points, false, &Point::derived));
  if (replays.empty() || std::ranges::any_of(replays, [&](const std::vector<double> &replay) {
        return replay.size() != steps || !std::ranges::all_of(replay, timed);
      }))
    throw std::invalid_argument("invalid step replays");
  measuring.timings.assign(steps, {});
  for (size_t step = 0; step < steps; ++step)
    for (const std::vector<double> &replay : replays) measuring.timings[step].replays.push_back(replay[step]);
  measuring.starts = 0;
  measuring.shaped = false;
  size_t step = 0;
  for (Point &point : points)
    if (!point.derived) {
      std::vector<double> times = measuring.timings[step++].replays;
      point.milliseconds = median(std::move(times));
    }
  reprice(measuring);
}

// The derived points' costs, and a lone lane's prices.
void StepCosts::reprice(Table &priced) {
  std::vector<Point> &points = priced.points;
  for (auto point = points.begin(); point != points.end(); ++point) {
    if (!point->derived)
      continue;
    const auto measured = [&](const Point &other) { return !other.derived && point->alike(other); };
    const Point &before = *std::find_if(std::make_reverse_iterator(point), points.rend(), measured),
                &after = *std::find_if(point + 1, points.end(), measured);
    point->milliseconds = before.milliseconds + (after.milliseconds - before.milliseconds) *
                                                    (double(point->last) - before.last) / (after.last - before.last);
  }
  if (priced.lanes == 1)
    refreshSinglePrices();
}

std::vector<size_t> StepCosts::suspects(uint32_t lanes) const {
  const Table &own = table(lanes);
  if (!measured(own))
    throw std::invalid_argument("an unmeasured lane count has no suspect points");
  std::vector<bool> suspect;
  for (const Table::Timing &timing : own.timings)
    suspect.push_back(!timing.replays.empty() && !agree(timing.replays));
  // A lone lane's points are all measured: no class of its few rows lies
  // between two of one tile.
  const std::vector<Point> &points = own.points;
  if (lanes == 1 && rising_ && !own.shaped && points.size() == own.timings.size()) {
    const auto ms = [&](size_t i) { return points[i].milliseconds; };
    for (size_t i = 0; i + 1 < points.size(); ++i) {
      // Which of the two is wrong the shape does not tell. Two steps of one
      // cap may cost the same, 15 rows and 16: a hundredth is no fall.
      if (ms(i) > 1.01 * ms(i + 1) ||
          (points[i].cap != points[i + 1].cap && (ms(i) > ms(i + 1) || ms(i + 1) > (1.0 + kJump) * ms(i))))
        suspect[i] = suspect[i + 1] = true;
      if (!i || points[i - 1].cap != points[i].cap)
        continue;
      const double line = ms(i - 1) + (ms(i + 1) - ms(i - 1)) * (double(points[i].last) - points[i - 1].last) /
                                          (double(points[i + 1].last) - points[i - 1].last);
      // Other work only adds time: a point above the line is suspect, and
      // one below it makes its neighbours so.
      if (ms(i) > (1.0 + kFit) * line)
        suspect[i] = true;
      else if (ms(i) < (1.0 - kFit) * line)
        suspect[i - 1] = suspect[i + 1] = true;
    }
  }
  std::vector<size_t> steps;
  for (size_t step = 0; step < suspect.size(); ++step)
    if (suspect[step] && own.timings[step].replays.size() < kMostReplays)
      steps.push_back(step);
  return steps;
}

void StepCosts::retime(uint32_t lanes, std::span<const size_t> which, std::span<const double> times) {
  Table &own = table(lanes);
  if (!measured(own) || which.size() != times.size() || !std::ranges::all_of(times, timed) ||
      std::ranges::any_of(which, [&](size_t step) { return step >= own.timings.size(); }))
    throw std::invalid_argument("invalid step replays");
  for (size_t i = 0; i < which.size(); ++i) {
    Table::Timing &timing = own.timings[which[i]];
    retimed_ += !std::exchange(timing.retimed, true);
    timing.replays.push_back(times[i]);
  }
  size_t step = 0;
  for (Point &point : own.points) {
    if (point.derived)
      continue;
    const Table::Timing &timing = own.timings[step++];
    if (timing.replays.empty())
      continue;
    point.milliseconds = costOf(timing.replays);
    if (timing.recalled > 0.0)
      point.milliseconds = std::min(point.milliseconds, timing.recalled);
  }
  reprice(own);
}

void StepCosts::check(uint32_t lanes, std::span<const double> pass) {
  Table &own = table(lanes);
  if (!measured(own) || pass.size() != own.timings.size() || !std::ranges::all_of(pass, timed))
    throw std::invalid_argument("invalid step check");
  size_t step = 0;
  for (Point &point : own.points) {
    if (point.derived)
      continue;
    const double now = pass[step];
    Table::Timing &timing = own.timings[step++];
    if (point.milliseconds > (1.0 + kDrift) * now) {
      timing.replays = {now};
      timing.recalled = 0.0;
      point.milliseconds = now;
    } else if (timing.doubtful) {
      timing.replays = {now};
    }
  }
  reprice(own);
}

void StepCosts::finish(uint32_t lanes) {
  Table &own = table(lanes);
  if (!measured(own) || lanes != 1)
    throw std::invalid_argument("only a lone lane's calibration ends");
  if (rising_)
    straighten(own.points);
  own.starts = std::min(own.starts + 1, kAttempts);
  own.shaped = true;
  for (Table::Timing &timing : own.timings)
    timing.doubtful = own.starts < kAttempts && !timing.replays.empty() && !agree(timing.replays);
  reprice(own);
}

uint32_t StepCosts::doubtful(uint32_t lanes) const {
  return static_cast<uint32_t>(std::ranges::count(table(lanes).timings, true, &Table::Timing::doubtful));
}

void StepCosts::refreshSinglePrices() {
  const auto &single = table(1);
  lessons_ = {};
  corrections_ = {};
  ran_ = {};
  common_ = disturbed_ = slope_ = slopeSum_ = slopeWeight_ = 0.0;
  learned_ = steady_ = 0;
  slowed_ = 0;
  singlePrices_ = {};
  if (!measured(single))
    return;
  for (uint32_t row = 1; row <= std::min(single.points.back().last, kWideCap); ++row)
    singlePrices_[row] = price(single, row, row <= kNarrowCap ? kNarrowCap : kWideCap);
}

double StepCosts::level(uint32_t lanes, std::span<const double> replays) const {
  if (!measured(lanes) || replays.empty() || !std::ranges::all_of(replays, timed))
    throw std::invalid_argument("invalid level check");
  return table(lanes).points.back().milliseconds / median({replays.begin(), replays.end()});
}

void StepCosts::forget() {
  for (Table &each : tables_) {
    for (Point &point : each.points) point.milliseconds = 0.0;
    each.timings.clear();
    each.starts = 0;
    each.shaped = false;
  }
  refreshSinglePrices();
}

std::string StepCosts::text(uint32_t lanes) const {
  if (!measured(lanes))
    throw std::logic_error("an unmeasured lane count has no costs to keep");
  std::ostringstream line;
  line << std::setprecision(9);
  const char *separator = "";
  for (const Point &point : table(lanes).points) {
    line << separator << point.last << ':' << point.cap << ':' << point.milliseconds;
    separator = " ";
  }
  return line.str();
}

std::string StepCosts::record(uint32_t lanes) const {
  std::ostringstream line;
  line << std::setprecision(9) << text(lanes);
  const Table &own = table(lanes);
  if (own.starts) {
    uint64_t doubtful = 0;
    for (size_t step = 0; step < own.timings.size(); ++step)
      doubtful |= uint64_t{own.timings[step].doubtful} << step;
    line << " v2:" << doubtful << ':' << own.starts;
  }
  return line.str();
}

void StepCosts::recall(uint32_t lanes, std::string_view line) {
  Table &own = table(lanes);
  std::vector<Point> &points = own.points;
  std::istringstream text{std::string(line)};
  std::vector<double> costs;
  for (const Point &point : points) {
    uint32_t last = 0, cap = 0;
    double milliseconds = 0.0;
    char colon = 0, second = 0;
    if (!(text >> last >> colon >> cap >> second >> milliseconds) || colon != ':' || second != ':' ||
        last != point.last || cap != point.cap || !std::isfinite(milliseconds) || milliseconds <= 0.0)
      return;
    costs.push_back(milliseconds);
  }
  const size_t timed = steps(lanes).size();
  uint64_t doubtful = 0;
  uint32_t starts = 0;
  if (!(text >> std::ws).eof()) {
    // What record() adds, whole or not at all.
    char mark = 0, version = 0, colon = 0, second = 0;
    if (!(text >> mark >> version >> colon >> doubtful >> second >> starts) || mark != 'v' || version != '2' ||
        colon != ':' || second != ':' || !starts || timed >= 64 || doubtful >> timed || !(text >> std::ws).eof())
      return;
  }
  own.timings.assign(timed, {});
  own.starts = std::min(starts, kAttempts);
  own.shaped = starts > 0;
  for (size_t point = 0, step = 0; point < points.size(); ++point)
    if (!points[point].derived) {
      own.timings[step].recalled = costs[point];
      own.timings[step].doubtful = own.starts < kAttempts && (doubtful >> step & 1);
      ++step;
    }
  for (size_t point = 0; point < points.size(); ++point)
    points[point].milliseconds = costs[point];
  if (lanes == 1)
    refreshSinglePrices();
}

ops::StepRows StepCosts::block(std::span<const uint32_t> holds) {
  ops::StepRows step{.lanes = uint32_t(holds.size()), .rows = 0, .laneCap = kNarrowCap};
  for (const uint32_t held : holds)
    step.rows += std::min(held, kNarrowCap);
  ops::requireStepRows(step);
  return step;
}

ops::StepRows StepCosts::forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap) {
  const uint32_t clamped = std::clamp(rows, lanes, lanes * laneCap.value_or(kWideCap));
  return {lanes, clamped, laneCap.value_or(ops::verifyLaneCap(clamped, lanes))};
}

bool StepCosts::measured(uint32_t lanes) const { return measured(table(lanes)); }

bool StepCosts::measured(const Table &table) {
  return !table.points.empty() &&
         std::ranges::all_of(table.points, [](const Point &point) { return point.milliseconds > 0.0; });
}

namespace {

// The rows of a measured width's narrow cap's last step: a draft's block a
// lane, or the most rows where they hold less.
uint32_t narrowRows(uint32_t lanes, std::span<const StepCosts::Point> points) {
  return std::min(lanes * StepCosts::kNarrowCap, points.back().last);
}

} // namespace

std::optional<StepCosts::Basis> StepCosts::priced(uint32_t lanes) const {
  if (!lanes || lanes > tables_.back().lanes)
    throw std::invalid_argument("invalid step lane count");
  // The widest measured widths up to it, the last and the one before, and
  // the narrowest past it.
  const Table *below = nullptr, *before = nullptr, *above = nullptr;
  for (const Table &each : tables_) {
    if (!measured(each))
      continue;
    if (each.lanes <= lanes)
      before = std::exchange(below, &each);
    else if (!above)
      above = &each;
  }
  if (below && below->lanes == lanes)
    return Basis{.lanes = lanes, .below = below, .above = below};
  // A width is priced where the wider table it is priced from holds more
  // than its anchors, whose last rows bound the steps it chooses: widths 1
  // and 2 hold 32 rows, 31 lanes' anchors and a row more.
  const Table *lower = above ? below : before, *upper = above ? above : below;
  if (!lower || lanes >= upper->points.back().last)
    return std::nullopt;
  // What a lane adds: the two widths' costs of the smaller's narrow cap's
  // last step, over the lanes between them, and no less than none, as what
  // the wide cap adds. Noise can take a measured slope below none, and taken
  // past the widest measured width it would price more lanes below fewer.
  const uint32_t block = narrowRows(lower->lanes, lower->points);
  return Basis{.lanes = lanes,
               .below = below,
               .above = upper,
               .perLane = std::max((price(*upper, block, kNarrowCap) - price(*lower, block, kNarrowCap)) /
                                       double(upper->lanes - lower->lanes),
                                   0.0)};
}

double StepCosts::price(const Table &table, uint32_t rows, uint32_t cap) {
  const std::vector<Point> &points = table.points;
  const uint32_t lanes = table.lanes, narrow = narrowRows(lanes, points);
  // What the wide cap adds at a draft's block a lane (or the most rows),
  // which a narrow class's step at the wide cap adds to its point and a wide
  // class's step at the narrow cap, of more lanes than the table's, takes
  // from it (none at one lane, whose narrow steps hold no lane past the
  // narrow cap). The wide cap runs the narrow cap's kernels over more rows a
  // lane, so it adds no less than none: a measurement below that is noise
  // (Qwen3.6-35B-A3B's three lanes, -0.4%).
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const double wider = atNarrow(kWideCap) == points.end()
                           ? 0.0
                           : std::max(atNarrow(kWideCap)->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
  // The anchors alone, a class no table measures, cost at most the lowest
  // point.
  if (rows <= lanes)
    return points.front().milliseconds;
  auto point = points.begin();
  while (point != points.end() && point->last < rows)
    ++point;
  if (point == points.end())
    throw std::invalid_argument("a step of more rows than its lane count's table");
  // A rising class's step costs the line from its first rows' point.
  const double atRows = point->rises && point != points.begin()
                            ? std::prev(point)->milliseconds +
                                  (point->milliseconds - std::prev(point)->milliseconds) *
                                      (double(rows) - std::prev(point)->last) / (point->last - std::prev(point)->last)
                            : point->milliseconds;
  return atRows + (cap > point->cap ? wider : cap < point->cap ? -wider : 0.0);
}

double StepCosts::price(const Basis &basis, uint32_t rows, uint32_t cap) {
  // The smaller table while it holds the step's rows at the step's cap: at
  // its lanes a narrow step's rows past its narrow cap's would take the wide.
  const Table &below = *basis.below;
  const uint32_t held = cap == kNarrowCap ? narrowRows(below.lanes, below.points) : below.points.back().last;
  const Table &nearer = rows <= held ? below : *basis.above;
  return price(nearer, rows, cap) + (double(basis.lanes) - nearer.lanes) * basis.perLane;
}

void StepCosts::observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                               std::span<const uint64_t> contexts, double milliseconds) {
  if (!std::isfinite(milliseconds) || milliseconds <= 0.0 || laneRows.size() != step.lanes ||
      contexts.size() != step.lanes)
    throw std::invalid_argument("invalid step sample");
  const std::optional<Basis> basis = priced(step.lanes);
  if (!basis)
    return;
  double passes = 0.0;
  for (size_t lane = 0; lane < step.lanes; ++lane)
    passes += passesOf(std::max(laneRows[lane], 1U)) * double(contexts[lane]) / 1000.0;
  // A stall counts at kMostOverPrice times the cycle's predicted cost, as
  // 1.6.2's line counted one: dropped, every cycle at a history whose passes
  // the table lacks would read as a stall from a k of none, which would never
  // learn.
  const double table = price(*basis, step.rows, step.laneCap), predicted = table + perPass_ * passes;
  const double wall = std::min(milliseconds, kMostOverPrice * predicted);
  if (const auto own = std::ranges::find(tables_, step.lanes, &Table::lanes); own != tables_.end()) {
    own->residual = kContextDecay * own->residual + (wall - predicted);
    own->cycles = kContextDecay * own->cycles + 1.0;
  }
  // k learns from the cycles of measured tables alone: a count priced from
  // others carries what their slope misses, which k would take for history.
  if (basis->below->lanes != step.lanes)
    return;
  if (adaptive_)
    refine(step.rows, passes, milliseconds);
  passesTimesExcess_ = kContextDecay * passesTimesExcess_ + passes * (wall - table);
  passesSquared_ = kContextDecay * passesSquared_ + passes * passes;
  perPass_ = passesSquared_ > 0.0 ? std::max(passesTimesExcess_ / passesSquared_, 0.0) : 0.0;
}

void StepCosts::refine(uint32_t rows, double passes, double milliseconds) {
  const std::vector<Point> &points = table(1).points;
  if (!rows || rows > kWideCap || !(singlePrices_[rows] > 0.0))
    return;
  const double base = singlePrices_[rows], excess = milliseconds - base;
  // The points its rows lie between, by its nearness to each; one where it
  // is on it, or in a class whose rows cost one.
  const auto at = static_cast<size_t>(std::ranges::lower_bound(points, rows, {}, &Point::last) - points.begin());
  const double toward = points[at].rises && at ? (double(rows) - points[at - 1].last) /
                                                     (points[at].last - points[at - 1].last)
                                               : 1.0;
  const std::array<std::pair<size_t, double>, 2> about{{{at, toward}, {at ? at - 1 : at, 1.0 - toward}}};
  // A point's first lesson starts from what every step's cycles take over
  // their prices, the first of all from its own.
  for (const auto &[point, weight] : about)
    if (Lesson &own = lessons_[point]; weight > 0.0 && !(own.cycles > 0.0)) {
      own.passes = passes;
      own.excess = slope_ * passes +
                   (learned_ ? common_ : std::clamp(excess, -kSpike * base, kSpike * base));
    }
  double known = 0.0, usual = 0.0;
  for (const auto &[point, weight] : about) {
    known += weight * lessons_[point].excess;
    usual += weight * lessons_[point].passes;
  }
  // What the cycle took past what its rows and its history tell.
  const double further = passes - usual, surprise = excess - known - slope_ * further;
  // One slow cycle is other work's; a long run of them is how this Mac
  // serves now, a history the slope has yet to learn or a slower clock.
  const bool spike = surprise > kSpike * base;
  slowed_ = spike ? slowed_ + 1 : 0;
  disturbed_ += kLearning * (double(spike) - disturbed_);
  if (spike && slowed_ <= kSlowed) {
    steady_ = 0;
    return;
  }
  ++learned_;
  ++ran_[rows];
  const double lesson = slope_ * further + std::clamp(surprise, -kClip * base, kClip * base);
  // The slope of the excess over the history about each point's own means,
  // so that nothing common to every history reads as a cost of passes.
  slopeSum_ = kSlopeDecay * slopeSum_ + further * lesson;
  slopeWeight_ = kSlopeDecay * slopeWeight_ + further * further;
  slope_ = std::max(slopeSum_ / (slopeWeight_ + kSlopePrior), 0.0);
  for (const auto &[point, weight] : about) {
    if (!(weight > 0.0))
      continue;
    Lesson &own = lessons_[point];
    own.cycles += weight;
    const double rate = weight * std::max(kLearning, 1.0 / (own.cycles + 1.0));
    own.excess += rate * lesson;
    own.passes += rate * further;
    own.latest = learned_;
  }
  // A point's excess at no history.
  const auto level = [&](const Lesson &own) { return own.excess - slope_ * own.passes; };
  double sum = 0.0, cycles = 0.0;
  for (size_t point = 0; point < points.size(); ++point) {
    const double weight = std::min(lessons_[point].cycles, 1.0 / kLearning);
    sum += weight * level(lessons_[point]);
    cycles += weight;
  }
  common_ = std::clamp(sum / cycles, -kMostCorrection * points.front().milliseconds,
                       kMostCommon * points.front().milliseconds);
  bool moved = false;
  for (size_t point = 0; point < points.size(); ++point) {
    Lesson &own = lessons_[point];
    const double most = kMostCorrection * points[point].milliseconds;
    own.correction = own.cycles > 0.0
                         ? std::clamp((level(own) - common_) * own.cycles / (own.cycles + kPriorCycles), -most, most)
                         : 0.0;
    moved = moved || std::fabs(own.correction - own.before) > 0.01 * points[point].milliseconds;
  }
  if (moved) {
    steady_ = 0;
    for (Lesson &own : lessons_) own.before = own.correction;
  } else {
    ++steady_;
  }
  for (uint32_t row = 1, point = 0; row <= std::min(points.back().last, kWideCap); ++row) {
    while (points[point].last < row) ++point;
    const double share = points[point].rises && point ? (double(row) - points[point - 1].last) /
                                                            (points[point].last - points[point - 1].last)
                                                      : 1.0;
    corrections_[row] = common_ + share * lessons_[point].correction +
                        (point ? (1.0 - share) * lessons_[point - 1].correction : 0.0);
  }
}

StepCosts::Refinement StepCosts::refinement(uint32_t rows) const noexcept {
  if (!rows || rows > kWideCap || !(singlePrices_[rows] > 0.0))
    return {};
  const Table &own = tables_.front();
  size_t step = 0;
  while (own.points[step].last < rows) ++step;
  return {.base = singlePrices_[rows],
          .correction = corrections_[rows],
          .common = common_,
          .cycles = ran_[rows],
          .retimed = own.points.size() == own.timings.size() && own.timings[step].retimed};
}

std::optional<std::string> StepCosts::refined() {
  constexpr uint64_t kSteady = 2048;
  if (!adaptive_ || replaced_ || steady_ < kSteady || disturbed_ > 0.02 || !(singlePrices_[1] > 0.0) || !doubtful(1))
    return std::nullopt;
  const Table &own = table(1);
  if (own.points.size() != own.timings.size() || common_ > kSpike * own.points.front().milliseconds)
    return std::nullopt;
  for (size_t point = 0; point < own.points.size(); ++point)
    if (own.timings[point].doubtful && lessons_[point].cycles < 2.0 / kLearning)
      return std::nullopt;
  // The kept table alone changes: this start's goes on under its corrections.
  StepCosts kept = *this;
  Table &corrected = kept.table(1);
  for (size_t point = 0; point < corrected.points.size(); ++point) {
    corrected.points[point].milliseconds += lessons_[point].correction;
    corrected.timings[point].doubtful = false;
  }
  straighten(corrected.points);
  replaced_ = true;
  return kept.record(1);
}

std::optional<double> StepCosts::residual(uint32_t lanes) const noexcept {
  const auto own = std::ranges::find(tables_, lanes, &Table::lanes);
  if (own == tables_.end() || !(own->cycles > 0.0))
    return std::nullopt;
  return own->residual / own->cycles;
}

StepCosts::Choice StepCosts::choose(std::span<const std::span<const float>> chances,
                                    std::span<const uint64_t> contexts, double cycleBoundMilliseconds) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  if (lanes == 1 && singlePrices_[1] > 0) {
    // One lane needs neither a priority merge nor a pool of candidate arrays.
    // Keep the original accumulation order and the shorter-step tie break.
    const auto bound = std::min<size_t>(stepRows(1), chances.front().size() + 1);
    const double history = contexts.empty() ? 0.0 : double(contexts.front()) / 1000.0;
    double expected = 1.0;
    Choice best{};
    // A lone lane's exploration (kExplore): the steps to try, by rows.
    const bool explores = adaptive_ && ++choices_ % kExplore == 0;
    std::array<Choice, kWideCap + 1> tries;
    for (uint32_t rows = 1; rows <= bound; ++rows) {
      if (rows > 1)
        expected += std::clamp(double(chances.front()[rows - 2]), 0.0, 1.0);
      const double base = singlePrices_[rows] + perPass_ * (passesOf(rows) * history);
      const double ms = adaptive_ && learned_ ? singlePrices_[rows] + corrections_[rows] + slope_ * passesOf(rows) * history : base;
      if (rows == 1 || (ms <= cycleBoundMilliseconds &&
                        expected / ms > best.expected / best.milliseconds))
        best = {.step = {1, rows, rows <= kNarrowCap ? kNarrowCap : kWideCap},
                .expected = expected, .milliseconds = ms};
      if (explores)
        tries[rows] = rows == 1 || ms <= cycleBoundMilliseconds
                          ? Choice{.step = {1, rows, rows <= kNarrowCap ? kNarrowCap : kWideCap},
                                   .expected = expected, .milliseconds = ms}
                          : Choice{};
    }
    if (explores) {
      const std::vector<Point> &points = tables_.front().points;
      const double enough = (1.0 - kNear) * best.expected / best.milliseconds;
      std::optional<size_t> longest;
      for (size_t point = 0; point < points.size() && points[point].last <= bound; ++point) {
        const Choice &tried = tries[points[point].last];
        if (tried.milliseconds > 0.0 && tried.expected / tried.milliseconds >= enough &&
            (!longest || lessons_[point].latest < lessons_[*longest].latest))
          longest = point;
      }
      if (longest)
        best = tries[points[*longest].last];
    }
    return best;
  }
  const std::optional<Basis> basis = priced(lanes);
  if (!basis) {
    // A draft's block a lane at the narrow cap, --verify-rows all's step, as
    // far as the lanes' chances fill it.
    const Pool block = poolOf(chances, kNarrowCap);
    const uint32_t rows = std::min(lanes - 1 + uint32_t(block.expected.size()), stepRows(lanes));
    return {.step = {lanes, rows, kNarrowCap}, .expected = block.expected[rows - lanes]};
  }
  const Pool pool = poolOf(chances, kWideCap, contexts);
  // The most rows the lanes' chances fill, of the rows its tables price.
  const auto bound = std::min({static_cast<uint32_t>(lanes - 1 + pool.expected.size()), stepRows(lanes),
                               basis->above->points.back().last});
  // A step of `rows` rows takes the wide cap where a lane of it holds more
  // than a draft's block.
  const auto capOf = [&](uint32_t rows) { return pool.widest[rows - lanes] > kNarrowCap ? kWideCap : kNarrowCap; };
  // Every step the chances fill within the cycle's time, at its price and
  // its passes over history, past the anchors, which a cycle takes whatever
  // they cost.
  Choice best{.step = {lanes, lanes, kNarrowCap},
              .expected = double(lanes),
              .milliseconds = price(*basis, lanes, kNarrowCap) + perPass_ * pool.passes[0]};
  for (uint32_t rows = lanes + 1; rows <= bound; ++rows) {
    const uint32_t cap = capOf(rows);
    const double milliseconds = price(*basis, rows, cap) + perPass_ * pool.passes[rows - lanes];
    if (milliseconds <= cycleBoundMilliseconds &&
        pool.expected[rows - lanes] / milliseconds > best.expected / best.milliseconds)
      best = {.step = {lanes, rows, cap}, .expected = pool.expected[rows - lanes], .milliseconds = milliseconds};
  }
  return best;
}

namespace {

// A cycle's cost at 1, 2, 4 and 8 rows a lane, for one to four lanes
// (every row costs 1): the mean shape of Qwen3.8-Flash-Next's cycles
// (resident and with 12 GB of experts) and Qwen3.6-35B-A3B's (resident and
// with 4 GB), 1.6.2's seed, which measured one to four lanes; more lanes
// take four lanes' shape until their own cycles move the line.
constexpr std::array<std::array<double, 4>, 4> kSeed{{
    {0.60, 0.69, 0.85, 1.0},
    {0.50, 0.58, 0.74, 1.0},
    {0.45, 0.52, 0.70, 1.0},
    {0.40, 0.47, 0.67, 1.0},
}};

} // namespace

CostLine::CostLine(uint32_t lanes, std::span<const uint32_t> classes)
    : classes_(classes.begin(), classes.end()), tables_{std::vector<Cost>(lanes), std::vector<Cost>(lanes)},
      cycles_{std::vector<uint64_t>(lanes), std::vector<uint64_t>(lanes)} {
  requireClasses(lanes, classes);
}

double CostLine::seed(uint32_t lanes, uint32_t rows) {
  if (!lanes || rows < lanes || rows > lanes * kBlockRows)
    throw std::invalid_argument("invalid cost line rows");
  const double perLane = double(rows) / lanes;
  const std::array<double, 4> knots{1.0, 2.0, 4.0, 8.0};
  const std::array<double, 4> &shape = kSeed[std::min<size_t>(lanes, kSeed.size()) - 1];
  uint32_t upper = 1;
  while (upper < 3 && perLane > knots[upper])
    ++upper;
  const double t = (perLane - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
  return shape[upper - 1] + t * (shape[upper] - shape[upper - 1]);
}

double CostLine::seedSlope(uint32_t lanes) {
  const uint32_t first = lanes, last = lanes * kBlockRows;
  return (seed(lanes, last) - seed(lanes, first)) / double(last - first);
}

const CostLine::Cost &CostLine::table(uint32_t lanes, bool constrained) const {
  if (!lanes || lanes > tables_[0].size())
    throw std::invalid_argument("invalid cost line lane count");
  return tables_[constrained ? 1 : 0][lanes - 1];
}

std::optional<std::pair<double, double>> CostLine::line(uint32_t lanes, bool constrained) const {
  const auto &[weight, rows, rowsSquared, time, rowsTime, tokens] = table(lanes, constrained).sums();
  if (weight <= 0.0)
    return std::nullopt;
  const double meanRows = rows / weight, meanTime = time / weight;
  const double spread = std::max(rowsSquared / weight - meanRows * meanRows, 0.0);
  const double covariance = rowsTime / weight - meanRows * meanTime;
  // The seed's slope at the cycles' level, worth kPriorSamples cycles whose
  // rows spread by a row a lane.
  const double priorSlope =
      seedSlope(lanes) * meanTime / seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
  const double priorSpread = double(lanes) * lanes;
  const double slope = std::max(
      (weight * covariance + Cost::kPriorSamples * priorSpread * priorSlope) /
          (weight * spread + Cost::kPriorSamples * priorSpread),
      0.0);
  return std::pair{meanTime - slope * meanRows, slope};
}

double CostLine::floor(uint32_t lanes, bool constrained) const {
  const auto &[weight, rows, rowsSquared, time, rowsTime, tokens] = table(lanes, constrained).sums();
  if (cycles_[constrained ? 1 : 0][lanes - 1] % kExploreCycles == kExploreCycles - 1)
    return 0.0;
  // Before a sample, the seed's slope at the rate of the one cycle whose
  // tokens need none: the anchors alone, a token a lane at the seed's cost of
  // a row a lane.
  const auto fit = line(lanes, constrained);
  if (!fit)
    return seedSlope(lanes) * lanes / seed(lanes, lanes);
  // A cycle of no rows costs no less than nothing, so a row costs at most the
  // cycles' time a row. A slope past that (after a stall, or a cold start at
  // many rows) would put the floor over the cycles' tokens a row, and over 1
  // where they retained every row, which leaves out a forced chain's rows,
  // estimated 1, that the target is certain to accept.
  return std::min(fit->second, time / rows) * tokens / time;
}

StepCosts::Choice CostLine::choose(std::span<const std::span<const float>> chances, std::span<const uint32_t> holds,
                                   bool constrained) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const auto floor = static_cast<float>(this->floor(lanes, constrained));
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  // Without a floor, a draft's block a lane.
  StepCosts::Choice choice{.step = StepCosts::block(holds), .floor = floor};
  if (!(floor > 0.0F))
    return choice;
  // The lanes' anchors and their chances the floor passes, no more of a lane
  // than the block gives it, or a draft's block of rows in all where they
  // are fewer, and the last rows of the class that holds them.
  uint32_t passed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto above = std::ranges::count_if(chances[lane], [&](float chance) { return chance >= floor; });
    passed += std::min({1 + static_cast<uint32_t>(above), holds[lane], kBlockRows});
  }
  passed = std::max(passed, kBlockRows);
  if (const auto next = std::ranges::upper_bound(classes_, passed); next != classes_.end())
    choice.step.rows = std::min(choice.step.rows, *next - 1);
  return choice;
}

void CostLine::observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds) {
  static_cast<void>(table(lanes, constrained));
  if (rows < lanes || rows > lanes * kBlockRows || tokens < lanes || tokens > rows || !std::isfinite(milliseconds) ||
      milliseconds <= 0.0)
    throw std::invalid_argument("invalid cost line cycle");
  const size_t policy = constrained ? 1 : 0;
  ++cycles_[policy][lanes - 1];
  Cost &cost = tables_[policy][lanes - 1];
  double counted = milliseconds;
  if (const auto fit = line(lanes, constrained)) {
    const auto &[weight, rowSum, rowsSquared, time, rowsTime, tokenSum] = cost.sums();
    counted = Cost::counted(counted, fit->first + fit->second * rows, time / weight);
  }
  const double r = rows;
  cost.add({1.0, r, r * r, counted, r * counted, double(tokens)});
}

} // namespace plouf::model
