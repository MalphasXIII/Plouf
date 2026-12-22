#include "model/StepCosts.hpp"
#include <cassert>
#include <cstdlib>

using splash::model::StepCosts;

int main() {
  const std::array<uint32_t, 1> classes{1}, rows{3};
  const std::array<uint64_t, 1> context{0};
  const std::array<float, 2> chances{0.9F, 0.04F};
  const std::array<std::span<const float>, 1> curves{chances};
  for (const bool rising : {false, true}) {
    for (const char *mode : {"0", "1"}) {
      setenv("PLOUF_ADAPTIVE", mode, 1);
      StepCosts costs(1, classes, 3, rising);
      const std::array replay{std::vector<double>(costs.steps(1).size(), 10.0)};
      costs.measure(1, replay);
      const auto step = costs.choose(curves).step;
      assert(step.rows == 3);
      for (int i = 0; i < 7; ++i)
        costs.observeContext(step, rows, context, 1000);
      assert(costs.choose(curves).step.rows == 3);
      costs.observeContext(step, rows, context, 1000);
      const bool active = rising && *mode == '1';
      assert(costs.choose(curves).step.rows == (active ? 2U : 3U));
      for (int i = 0; i < 100; ++i)
        costs.observeContext(step, rows, context, 1);
      assert(costs.choose(curves).milliseconds == (active ? 9.5 : 10.0));
      assert(costs.choose(curves, context, 9.9).step.rows == 1);
      costs.forget();
      costs.measure(1, replay);
      assert(costs.choose(curves).milliseconds == 10.0);
    }
  }
}
