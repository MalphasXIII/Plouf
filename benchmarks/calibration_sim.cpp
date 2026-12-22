// Offline simulator of the startup calibration (StepCosts::measure): no model,
// no Metal. It feeds 0.5.0's method and 0.5.1's the same simulated Macs and
// compares the tables, and the tokens per ms their choices would yield.
// Then it lets cycles serve under a wrong table, with and without the online
// refinement (PLOUF_ADAPTIVE).
//
// Real: the 16 stored tables of 0.4.0's quiet starts and two busy ones
// (Qwen4-35B-A3B, 12-core M6). Assumed, since only medians were stored and
// never the raw replays: the shape of the noise, the slow first cycle inside
// a measurement, the slowdowns of other work and the acceptance curves. The
// percentages below rank methods; they predict no tok/s.
#include "model/StepCosts.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

using plouf::model::StepCosts;
using Row = std::array<double, 9>;
constexpr std::array<uint32_t, 5> kClasses{1, 3, 9, 13, 16};   // the M6's points: 1 2 3 8 9 12 13 15 16
constexpr Row kTruth{22.6306, 24.0961, 24.6944, 28.4221, 29.7808, 30.6958, 31.3493, 32.1592, 32.1592};
constexpr std::array<Row, 16> kDraws{{
    {23.100833, 24.151125, 24.544042, 28.399041, 29.783792, 30.490083, 31.185333, 33.041875, 31.97825},
    {22.679375, 24.085917, 25.360291, 30.412333, 29.981292, 30.585459, 31.340834, 33.246041, 32.171084},
    {22.370709, 23.757125, 24.652583, 27.874375, 29.777833, 30.086166, 30.963792, 31.763083, 31.525083},
    {22.530416, 24.075292, 24.5695, 27.945334, 29.73175, 30.032791, 31.089584, 31.150083, 31.683084},
    {22.630333, 24.260625, 24.735792, 29.275292, 30.650833, 31.275458, 32.076417, 32.24875, 32.052042},
    {22.647167, 23.82275, 24.694459, 28.29525, 29.686667, 30.621166, 31.331833, 33.721916, 32.534667},
    {22.76025, 24.106208, 25.042167, 28.391542, 29.934875, 30.674167, 31.473959, 31.576833, 32.447959},
    {23.004292, 24.010209, 24.852334, 28.635458, 29.626083, 30.781875, 31.247416, 31.509125, 32.669042},
    {22.629542, 24.168625, 24.572041, 28.356584, 29.61275, 31.09175, 31.357709, 31.824, 32.147375},
    {22.690417, 24.54275, 24.990416, 28.525417, 29.877625, 30.672708, 31.264417, 33.290458, 32.43625},
    {22.499292, 24.428875, 25.050042, 29.128666, 29.906583, 30.907708, 31.55675, 33.57025, 32.432041},
    {22.838125, 24.125375, 24.932834, 28.347875, 29.665292, 30.819417, 31.362209, 31.530625, 32.241292},
    {22.447416, 24.136417, 24.564417, 28.445125, 29.608041, 31.007333, 31.651167, 32.43325, 31.913},
    {22.506125, 23.767875, 24.619709, 29.714625, 29.578292, 30.717375, 31.474625, 33.745042, 32.081041},
    {22.630875, 23.952042, 24.587166, 28.324875, 29.805041, 30.568375, 31.267083, 32.076917, 32.121084},
    {22.6205, 23.828375, 24.69425, 28.470125, 30.331459, 30.808666, 31.733167, 32.217125, 33.062208},
}};
constexpr std::array<Row, 2> kBusy{{
    {24.95, 26.85, 28.25, 32.74, 36.14, 37.30, 38.16, 35.47, 35.00},
    {24.11075, 26.0615, 26.517834, 32.189208, 32.184833, 33.49625, 34.443708, 36.843167, 34.85375},
}};
using Passes = std::vector<std::vector<double>>;

StepCosts empty() { return StepCosts(1, kClasses, 16, true); }
StepCosts of(const Row &row) {
  StepCosts costs = empty();
  costs.measure(1, Passes{{row.begin(), row.end()}});
  return costs;
}

// Cycles' chances: what a chain of proposals of one text's agreement yields.
std::vector<std::vector<float>> curves(uint32_t seed) {
  std::mt19937_64 random(seed);
  std::vector<std::vector<float>> all;
  for (const double agreement : {0.50, 0.65, 0.78, 0.88, 0.95})
    for (int cycle = 0; cycle < 60; ++cycle) {
      const double here = std::clamp(std::normal_distribution(agreement, 0.10)(random), 0.05, 0.995);
      std::vector<float> curve;
      double chance = 1.0;
      for (int row = 0; row < 15; ++row)
        curve.push_back(static_cast<float>(chance *= std::clamp(std::normal_distribution(here, 0.08)(random), 0.02, 1.0)));
      all.push_back(std::move(curve));
    }
  return all;
}

struct Score {
  double shape = 0, level = 0, loss = 0, rows = 0, seconds = 0, retimed = 0;
};
// A table against the true prices: its costs' error once a common factor,
// which moves no choice, is taken out; that factor; and the tokens per ms
// its choices lose against the true table's, at true prices.
Score score(const StepCosts &costs, const StepCosts &truth, const std::vector<std::vector<float>> &cycles) {
  Score out;
  const auto points = costs.points(1), real = truth.points(1);
  std::vector<double> ratios;
  for (size_t i = 0; i < points.size(); ++i) ratios.push_back(points[i].milliseconds / real[i].milliseconds);
  const double mean = std::accumulate(ratios.begin(), ratios.end(), 0.0) / double(ratios.size());
  for (const double ratio : ratios) out.shape += (ratio / mean - 1) * (ratio / mean - 1) / double(ratios.size());
  out.shape = 100 * std::sqrt(out.shape);
  out.level = 100 * (mean - 1);
  double got = 0, best = 0;
  // The true cost of a step of `rows` rows, the line between its points.
  const auto price = [&](uint32_t rows) {
    if (rows <= real.front().last) return real.front().milliseconds;
    size_t i = 0;
    while (real[i].last < rows) ++i;
    return !real[i].rises ? real[i].milliseconds
                          : real[i - 1].milliseconds + (real[i].milliseconds - real[i - 1].milliseconds) *
                                                           (rows - real[i - 1].last) / (real[i].last - real[i - 1].last);
  };
  // Tokens over time, the ratio of sums a generation measures.
  double gotMs = 0, bestMs = 0;
  for (const auto &cycle : cycles) {
    const std::array<std::span<const float>, 1> lane{cycle};
    const auto mine = costs.choose(lane), ideal = truth.choose(lane);
    got += mine.expected, gotMs += price(mine.step.rows);
    best += ideal.expected, bestMs += price(ideal.step.rows);
    out.rows += mine.step.rows / double(cycles.size());
  }
  out.loss = 100 * (1 - (got / gotMs) / (best / bestMs));
  return out;
}

// Other work on the Mac: how often it runs, how long, and what it adds.
struct World {
  const char *name;
  double share, burstMs, least, most;
};
constexpr std::array<World, 5> kWorlds{{{"calme", 0, 1, 0, 0},
                                        {"rafales courtes (30 % du temps)", 0.30, 150, 0.08, 0.30},
                                        {"rafales longues (50 % du temps)", 0.50, 900, 0.08, 0.30},
                                        {"occupe en continu, irregulier", 1.00, 60, 0.05, 0.30},
                                        {"occupe en continu, uniforme", 1.00, 1e9, 0.08, 0.30}}};
constexpr double kRouting = 0.01;
struct Mac {
  std::mt19937_64 random;
  World world;
  std::array<Row, 3> contexts{};
  bool busy = false;
  double left = 0, slow = 0;
  Mac(uint32_t seed, const World &w, const Row &truth) : random(seed), world(w) {
    // The routing of a pass's texts moves a point about its cost.
    for (Row &context : contexts)
      for (size_t i = 0; i < 9; ++i) context[i] = truth[i] * (1 + std::normal_distribution(0.0, kRouting)(random));
  }
  double run(double ms) {
    std::uniform_real_distribution unit(0.0, 1.0);
    if (left <= 0) {
      busy = unit(random) < world.share;
      left = world.burstMs * -std::log(1 - unit(random));
      slow = world.least + (world.most - world.least) * unit(random);
    }
    // Quiet noise: 0.4% either way, and a one-sided 2.5% in a cycle of three.
    double t = ms * (1 + std::normal_distribution(0.0, 0.004)(random));
    if (unit(random) < 0.33) t += ms * 0.025 * -std::log(1 - unit(random));
    if (busy) t += ms * slow;
    left -= t;
    return t;
  }
  // A pass over `which` points: 0.5.0 timed its first, cold cycle; 0.5.1
  // runs one before.
  std::vector<double> pass(std::span<const size_t> which, uint32_t number, bool lead) {
    const auto order = StepCosts::order(which.size(), number);
    std::vector<double> times(which.size());
    for (size_t i = lead ? 0 : 1; i < order.size(); ++i) {
      const double ms = run(contexts[number % 3][which[order[i]]] * (i == (lead ? 0 : 1) ? 1.17 : 1.0));
      if (i) times[order[i]] = ms;
      spent += ms;
    }
    spent += 40;   // its lanes' start and prompt, assumed
    return times;
  }
  double spent = 0;
};


struct Method {
  const char *name;
  std::function<StepCosts(Mac &)> run;
};
const std::vector<size_t> kEvery{0, 1, 2, 3, 4, 5, 6, 7, 8};
StepCosts plain(Mac &mac, uint32_t count, bool lead) {
  StepCosts costs = empty();
  Passes replays;
  for (uint32_t p = 0; p < count; ++p) replays.push_back(mac.pass(kEvery, p, lead));
  costs.measure(1, replays);
  return costs;
}
// 0.5.1's, as Runtime::calibrateLane runs it.
void settle(Mac &mac, StepCosts &costs) {
  const double started = mac.spent;
  uint32_t pass = 0;
  for (auto which = costs.suspects(1); !which.empty() && mac.spent - started < 1000 * StepCosts::kMostSeconds;
       which = costs.suspects(1))
    costs.retime(1, which, mac.pass(which, pass++, true));
  costs.finish(1);
}
StepCosts first(Mac &mac) {
  StepCosts costs = plain(mac, 3, true);
  settle(mac, costs);
  return costs;
}
// A later start: its check, and the points it times again.
StepCosts later(Mac &mac, const StepCosts &before) {
  StepCosts costs = empty();
  costs.recall(1, before.record(1));
  const auto pass = mac.pass(kEvery, 0, true);
  if (StepCosts::stale(costs.level(1, std::span(pass).last(1)))) return first(mac);
  costs.check(1, pass);
  if (!costs.suspects(1).empty()) settle(mac, costs);
  return costs;
}

// Serving under a table: every cycle its choice at true prices, 2.5 ms of
// staging and host over them, 0.1 ms a pass a thousand tokens of a history
// that grows, 3% of routing noise, and the world's other work.
struct Served {
  double loss[4]{};   // of tokens per ms, by quarter of the run, against the same rule at true costs
  double correction8 = 0;
};
Served serve(const StepCosts &start, const World &world, uint32_t seed, bool refine) {
  setenv("PLOUF_ADAPTIVE", refine ? "1" : "0", 1);
  StepCosts costs = empty(), truth = of(kTruth);
  costs.recall(1, start.record(1));
  Mac mac(seed, world, kTruth);
  const auto cycles = curves(seed);
  std::mt19937_64 random(seed);
  constexpr int kCycles = 8000;
  Served out;
  double tokens[2]{}, ms[2]{};
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    // A text's cycles follow one another, 400 at a time.
    const auto &curve = cycles[(cycle / 400 % 5) * 60 + random() % 60];
    const std::array<std::span<const float>, 1> lane{curve};
    const std::array<uint64_t, 1> history{uint64_t(500 + cycle % 2000 * 4)};
    const auto cost = [&](uint32_t rows) {
      return truth.refinement(rows).base + 2.5 + 0.1 * (rows > 8 ? 2 : 1) * double(history[0]) / 1000;
    };
    const auto mine = costs.choose(lane, history);
    // choose()'s rule at true costs: the most tokens per ms of each cycle.
    double expected = 1, best = 0, bestExpected = 0, bestMs = 1;
    for (uint32_t rows = 1; rows <= 16; ++rows) {
      if (rows > 1) expected += curve[rows - 2];
      if (expected / cost(rows) > best) best = expected / cost(rows), bestExpected = expected, bestMs = cost(rows);
    }
    const double real = cost(mine.step.rows);
    tokens[0] += mine.expected, ms[0] += real, tokens[1] += bestExpected, ms[1] += bestMs;
    const double wall = mac.run(real * (1 + std::normal_distribution(0.0, 0.03)(random)));
    const std::array<uint32_t, 1> rows{mine.step.rows};
    costs.observeContext(mine.step, rows, history, wall);
    if ((cycle + 1) % (kCycles / 4) == 0) {
      out.loss[cycle / (kCycles / 4)] = 100 * (1 - tokens[0] / ms[0] / (tokens[1] / ms[1]));
      tokens[0] = tokens[1] = ms[0] = ms[1] = 0;
    }
  }
  const auto eight = costs.refinement(8);
  out.correction8 = eight.correction - eight.common;
  return out;
}

int main() {
  unsetenv("PLOUF_ADAPTIVE");
  const StepCosts truth = of(kTruth);
  const auto cycles = curves(7);
  std::puts("1. Tables reelles contre leur mediane (prise pour verite)");
  double worst = 0, sum = 0;
  const auto shown = [&](const Row &row, const char *what) {
    const StepCosts costs = of(row);
    const Score s = score(costs, truth, cycles);
    std::printf("  %s, 8 lignes %.2f ms : forme %.2f %%, lignes/cycle %.2f, perte %.2f %%, suspects :", what, row[3], s.shape,
                s.rows, s.loss);
    // One line: what the shape alone doubts, the replays being lost.
    StepCosts kept = empty();
    kept.recall(1, costs.text(1));
    for (const size_t step : kept.suspects(1)) std::printf(" %u", kept.steps(1)[step].rows);
    std::puts("");
    return s;
  };
  for (const Row &draw : kDraws) {
    const Score s = shown(draw, "calme");
    worst = std::max(worst, s.loss), sum += s.loss;
  }
  std::printf("  16 demarrages calmes : perte moyenne %.2f %%, pire %.2f %%\n", sum / 16, worst);
  for (const Row &busy : kBusy) shown(busy, "occupe");

  const World &quiet = kWorlds[0];
  const std::vector<Method> methods{
      {"0.5.0 : 3 mesures", [](Mac &m) { return plain(m, 3, false); }},
      {"3 mesures + cycle a blanc", [](Mac &m) { return plain(m, 3, true); }},
      {"7 mesures partout, mediane", [](Mac &m) { return plain(m, 7, true); }},
      {"0.5.1 : 1er demarrage", [](Mac &m) { return first(m); }},
      {"0.5.1 : puis 1 dans ce monde", [](Mac &m) { return later(m, first(m)); }},
      {"0.5.1 : puis 1 au calme",
       [&](Mac &m) {
         const StepCosts before = first(m);
         m.world = quiet, m.left = 0, m.spent = 0;
         return later(m, before);
       }},
  };
  constexpr int kTrials = 400;
  for (const World &world : kWorlds) {
    std::printf("\n2. Mac simule : %s (bruit suppose)\n  %-30s %7s %8s %7s %7s %7s %7s %7s\n", world.name, "methode",
                "duree", "repris", "niveau", "forme", "perte", "p95", "pire");
    for (const Method &method : methods) {
      Score mean;
      std::vector<double> losses;
      for (int trial = 0; trial < kTrials; ++trial) {
        Mac mac(1000 + trial, world, kTruth);
        const StepCosts costs = method.run(mac);
        const Score s = score(costs, truth, cycles);
        mean.shape += s.shape / kTrials, mean.level += s.level / kTrials, mean.loss += s.loss / kTrials;
        mean.seconds += mac.spent / 1000 / kTrials, mean.retimed += double(costs.retimed()) / kTrials;
        losses.push_back(s.loss);
      }
      std::ranges::sort(losses);
      std::printf("  %-30s %6.2fs %8.1f %6.2f%% %6.2f%% %6.3f%% %6.3f%% %6.3f%%\n", method.name, mean.seconds, mean.retimed,
                  mean.level, mean.shape, mean.loss, losses[kTrials * 95 / 100], losses.back());
    }
  }

  // The rule itself: the best rate of each cycle is not the best rate of
  // them all, which weighs each cycle's tokens against the going rate.
  {
    const auto run = [&](double rate) {
      double tokens = 0, ms = 0;
      for (const auto &cycle : cycles) {
        double expected = 1, best = -1e9, bestTokens = 0, bestMs = 0;
        for (uint32_t rows = 1; rows <= 16; ++rows) {
          if (rows > 1) expected += cycle[rows - 2];
          const double cost = truth.refinement(rows).base + 2.75;
          const double worth = rate > 0 ? expected - rate * cost : expected / cost;
          if (worth > best) best = worth, bestTokens = expected, bestMs = cost;
        }
        tokens += bestTokens, ms += bestMs;
      }
      return tokens / ms;
    };
    const double each = run(0);
    double rate = each;
    for (int i = 0; i < 50; ++i) rate = run(rate);
    std::printf("\nPour memoire : a prix exacts, choisir au debit moyen plutot qu'au meilleur debit de chaque cycle donnerait"
                " %+.2f %% sur ces courbes supposees (textes melanges)\n", 100 * (rate / each - 1));
  }
  std::puts("\n3. En service, 8000 cycles : perte par quart, sans puis avec PLOUF_ADAPTIVE=1 (40 essais ; reference : meme regle, prix exacts, d'ou de petites valeurs negatives)");
  const std::vector<std::pair<const char *, Row>> tables{{"table juste", kTruth},
                                                         {"tirage reel a 30,41 ms", kDraws[1]},
                                                         {"demarrage occupe 1", kBusy[0]},
                                                         {"demarrage occupe 2", kBusy[1]}};
  for (const World &world : {kWorlds[0], kWorlds[1], kWorlds[2]})
    for (const auto &[name, row] : tables)
      for (const bool refine : {false, true}) {
        Served mean;
        for (uint32_t trial = 0; trial < 40; ++trial) {
          const Served one = serve(of(row), world, 300 + trial, refine);
          for (int q = 0; q < 4; ++q) mean.loss[q] += one.loss[q] / 40;
          mean.correction8 += one.correction8 / 40;
        }
        std::printf("  %-32s %-24s %s %6.2f%% %6.2f%% %6.2f%% %6.2f%%  correction 8 lignes %+.2f ms\n", world.name, name,
                    refine ? "avec" : "sans", mean.loss[0], mean.loss[1], mean.loss[2], mean.loss[3], mean.correction8);
      }
}
