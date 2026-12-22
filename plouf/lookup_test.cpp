#include "model/LookupProposals.hpp"
#include <cassert>
#include <initializer_list>
#include <algorithm>
using splash::model::LookupIndex;

int main() {
  auto check = [](std::initializer_list<uint32_t> input, std::initializer_list<uint32_t> expected) {
    LookupIndex index;
    index.enableConsensus();
    index.append(input);
    const auto chosen = index.consensus(expected.size());
    assert(std::equal(chosen.begin(), chosen.end(), expected.begin(), expected.end()));
    assert(index.consensus(0).empty());
  };
  check({1, 2}, {});
  check({1,2,3,7,1,2,3,8,1,2,3}, {8});
  check({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3}, {7});
  check({1,2,3,7,9,1,2,3,7,9,1,2,3,7,8,1,2,3}, {7,9});
  check({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3,8,1,2,3}, {8});
  check({9,1,2,3,7,1,2,3,8,1,2,3,8,9,1,2,3}, {7});
}
