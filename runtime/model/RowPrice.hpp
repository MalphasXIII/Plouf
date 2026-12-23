#pragma once

// What a row must be worth to be verified in a cycle that sorts its proposals
// (PLOUF_PRUNE): the milliseconds a row adds, at the tokens per millisecond of
// the latest cycles.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace plouf::model {

class RowPrice final {
public:
  // The latest cycle's weight in the pace: a twentieth, or that share of it
  // (PLOUF_SMOOTH), so that a cycle's luck moves the price less.
  static constexpr double kLatest = 0.05;
  // PLOUF_ADAPTIVE: the slope of the cycles' time over their verified rows
  // about their latest means, the start table's until rows have varied. One
  // slow cycle, other work's, counts for kMostSurprise at the most.
  static constexpr double kLearning = 1.0 / 512.0;
  static constexpr double kPrior = 0.5;
  static constexpr double kMostSurprise = 4.0;

  void smooth(double share) noexcept {
    decay_ = 1.0 - kLatest * share;
    tokens_ = 18.0 / share;
    milliseconds_ = 200.0 / share;
  }
  void learn() noexcept { learns_ = true; }

  void observe(double rows, double tokens, double milliseconds) noexcept {
    tokens_ = decay_ * tokens_ + tokens;
    milliseconds_ = decay_ * milliseconds_ + milliseconds;
    if (!learns_ || !(milliseconds > 0.0) || !std::isfinite(milliseconds))
      return;
    if (!cycles_) {
      rows_ = rows;
      time_ = milliseconds;
    }
    ++cycles_;
    const double slope = varied_ > 0.0 ? together_ / varied_ : 0.0;
    const double across = rows - rows_, expected = time_ + slope * across;
    // The first cycles tell too little to call one slow.
    const double time = cycles_ > 32 ? std::clamp(milliseconds, expected - kMostSurprise, expected + kMostSurprise)
                                     : milliseconds;
    const double rate = std::max(kLearning, 1.0 / double(cycles_));
    const double over = time - time_;
    rows_ += rate * across;
    time_ += rate * over;
    varied_ = (1.0 - rate) * (varied_ + rate * across * across);
    together_ = (1.0 - rate) * (together_ + rate * across * over);
  }

  // A row's milliseconds, `table` as the start measured it: within half and
  // twice that.
  [[nodiscard]] double row(double table) const noexcept {
    return learns_ && cycles_ ? std::clamp(learned(table), 0.5 * table, 2.0 * table) : table;
  }
  // What the cycles alone tell.
  [[nodiscard]] double learned(double table) const noexcept {
    const double prior = kPrior * std::min(1.0, 64.0 / double(std::max<uint64_t>(cycles_, 1)));
    return (together_ + prior * table) / (varied_ + prior);
  }
  // The least chance a row is verified at.
  [[nodiscard]] double floor(double table) const noexcept {
    return std::clamp(row(table) * tokens_ / milliseconds_, 0.01, 0.5);
  }
  [[nodiscard]] uint64_t cycles() const noexcept { return cycles_; }

private:
  double decay_ = 1.0 - kLatest;
  // Decayed sums, from a usual rate worth a few cycles.
  double tokens_ = 18.0, milliseconds_ = 200.0;
  bool learns_ = false;
  uint64_t cycles_ = 0;
  double rows_ = 0.0, time_ = 0.0, varied_ = 0.0, together_ = 0.0;
};

} // namespace plouf::model
