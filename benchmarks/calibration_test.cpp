#include "model/StepCosts.hpp"
#include <cassert>
#include <stdexcept>
using plouf::model::StepCosts;
int main() {
  StepCosts costs(1, std::array<uint32_t, 3>{1, 5, 9}, 16, true);
  std::vector samples(3, std::vector<double>(costs.steps(1).size(), 28.4));
  samples[1].back() = 27.9;
  assert(!StepCosts::needsMoreReplays(samples));
  samples[1].back() = samples[2].back() = 30.4;
  assert(StepCosts::needsMoreReplays(samples));
  costs.measure(1, samples);
  assert(costs.points(1).back().milliseconds == 30.4);
  samples.resize(7, samples.front());
  assert(!StepCosts::needsMoreReplays(samples));
  costs.measure(1, samples);
  assert(costs.points(1).back().milliseconds == 28.4);
  samples.resize(3);
  samples.front().clear();
  try { StepCosts::needsMoreReplays(samples); assert(false); }
  catch (const std::invalid_argument &) {}
}
