#include "model/LookupProposals.hpp"
#include <cassert>
#include <initializer_list>
#include <algorithm>
using plouf::model::LookupIndex;

int main() {
  auto check = [](std::initializer_list<uint32_t> input, std::initializer_list<uint32_t> expected) {
    LookupIndex index;
    index.enableConsensus();
    index.append(input);
    const auto chosen = index.consensus(expected.size());
    assert(std::equal(chosen.begin(), chosen.end(), expected.begin(), expected.end()));
    assert(index.consensus(0).empty());
  };
  // The second continuation: its tokens and where it leaves the latest.
  auto second = [](std::initializer_list<uint32_t> input, uint32_t count, std::initializer_list<uint32_t> expected, uint32_t fork, bool voted = false) {
    LookupIndex index;
    index.enableConsensus();
    index.append(input);
    const auto other = index.alternative(count, voted);
    assert(std::equal(other.tokens.begin(), other.tokens.end(), expected.begin(), expected.end()) && other.fork == fork);
  };
  second({1, 2}, 2, {}, 0);
  second({1,2,3,7,1,2,3}, 2, {}, 0);
  second({1,2,3,7,1,2,3,8,1,2,3}, 1, {7}, 0);
  second({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3}, 1, {7}, 0);
  second({1,2,3,7,5,1,2,3,7,6,1,2,3}, 2, {7,5}, 1);
  second({1,2,3,7,5,1,2,3,7,6,1,2,3}, 1, {}, 0);
  second({1,2,3,7,1,2,3,7,1,2,3,9,1,2,3,8,1,2,3}, 1, {7}, 0);
  second({1,2,3,7,1,2,3,8,1,2,3}, 0, {}, 0);
  // Beside the voted one.
  second({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3}, 1, {8}, 0, true);
  second({1,2,3,7,9,1,2,3,7,9,1,2,3,7,8,1,2,3}, 2, {7,8}, 1, true);
  second({1,2,3,7,1,2,3,8,1,2,3}, 1, {7}, 0, true);
  second({1,2,3,7,1,2,3,7,1,2,3}, 1, {}, 0, true);
  second({1, 2}, 2, {}, 0, true);
  check({1, 2}, {});
  check({1,2,3,7,1,2,3,8,1,2,3}, {8});
  check({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3}, {7});
  check({1,2,3,7,9,1,2,3,7,9,1,2,3,7,8,1,2,3}, {7,9});
  check({1,2,3,7,1,2,3,7,1,2,3,8,1,2,3,8,1,2,3}, {8});
  check({9,1,2,3,7,1,2,3,8,1,2,3,8,9,1,2,3}, {7});
}
