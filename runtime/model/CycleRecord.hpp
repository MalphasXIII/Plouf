#pragma once

// PLOUF_RECORD=<file>: one JSON line a decode cycle of a lone lane, for
// replaying how its proposals are chosen (benchmarks/replay.py): the draft's
// candidates, the tree and what each verified row's target gave, which
// takes a pass over its logits on the host, so that a recorded cycle's time
// is not a served one's. The file holds the text's token ids, and stays on
// this Mac.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace plouf::model {

class CycleRecord final {
public:
  static constexpr uint32_t kTop = 20;
  // A verified row's target distribution at the request's temperature (1 for
  // a greedy one): its likeliest tokens with their probabilities, best first,
  // and its entropy in nats.
  struct Row final {
    std::vector<std::pair<uint32_t, float>> top;
    float entropy = 0.0F;
  };

  explicit CycleRecord(const char *path) : file_(std::fopen(path, "a"), &std::fclose) {
    if (!file_)
      throw std::runtime_error(std::string("PLOUF_RECORD: cannot write ") + path);
  }

  [[nodiscard]] static Row row(std::span<const float> logits, float temperature) {
    const float scale = temperature > 0.0F ? 1.0F / temperature : 1.0F;
    std::vector<std::pair<uint32_t, float>> top;
    const auto better = [](const auto &a, const auto &b) {
      return a.second > b.second || (a.second == b.second && a.first < b.first);
    };
    // A heap of the best so far, its worst first.
    for (uint32_t token = 0; token < logits.size(); ++token) {
      const std::pair<uint32_t, float> entry{token, logits[token]};
      if (!std::isfinite(entry.second) || (top.size() == kTop && !better(entry, top.front())))
        continue;
      if (top.size() == kTop) {
        std::pop_heap(top.begin(), top.end(), better);
        top.pop_back();
      }
      top.push_back(entry);
      std::push_heap(top.begin(), top.end(), better);
    }
    if (top.empty())
      return {};
    std::sort_heap(top.begin(), top.end(), better);
    const float most = top.front().second;
    double mass = 0.0, weighted = 0.0;
    for (const float logit : logits) {
      if (!std::isfinite(logit))
        continue;
      const float x = (logit - most) * scale;
      // Below, a token adds nothing a float holds.
      if (x < -30.0F)
        continue;
      const float p = std::exp(x);
      mass += p;
      weighted += double(p) * x;
    }
    for (auto &[token, value] : top)
      value = static_cast<float>(std::exp((value - most) * scale) / mass);
    return {std::move(top), static_cast<float>(std::log(mass) - weighted / mass)};
  }

  std::vector<Row> &rows() noexcept { return rows_; }
  // The rows the costs chose for the cycle, and the chances they weighed.
  void choose(uint32_t rows, const std::vector<float> &chances) {
    chosen_ = rows;
    chances_ = chances;
  }
  [[nodiscard]] uint32_t chosen() const noexcept { return chosen_; }
  [[nodiscard]] const std::vector<float> &chances() const noexcept { return chances_; }

  void write(const std::string &line) {
    if (std::fprintf(file_.get(), "%s\n", line.c_str()) < 0 || std::fflush(file_.get()))
      throw std::runtime_error("PLOUF_RECORD: the file takes no more");
  }

  template<class Values, class Get>
  static void list(std::ostream &out, const char *name, const Values &values, Get get) {
    out << ",\"" << name << "\":[";
    bool first = true;
    for (const auto &value : values) {
      out << (first ? "" : ",") << get(value);
      first = false;
    }
    out << ']';
  }

private:
  std::unique_ptr<std::FILE, int (*)(std::FILE *)> file_;
  std::vector<Row> rows_;
  uint32_t chosen_ = 0;
  std::vector<float> chances_;
};

} // namespace plouf::model
