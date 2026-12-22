#include "model/PloufStats.hpp"
#include <cassert>

int main() {
  using Stats = splash::model::PloufStats;
  Stats s;
  struct Row { unsigned parent; };
  Row tree[] = {{0}, {0}, {0}, {1}, {2}};
  uint32_t tokens[]{0, 7, 8, 9, 10}, order[]{0, 1, 3, 2}, lookup[]{7, 9};
  float scores[]{1, 0, .9, 0, .1, 0, -1, 0, .1, 0};
  s.observe(tree, tokens, scores, 5, lookup, false, false, 1, 4, order, 7, 3, 31.4);
  assert(s.sources[Stats::Both][1].accepted == 1);
  assert(s.sources[Stats::Lookup][2].accepted == 1);
  assert(s.sources[Stats::Draft][1].accepted == 0);
  assert(s.sources[Stats::Draft][2].proposed == 1 && !s.sources[Stats::Draft][2].verified);
  assert(s.histogram[32] == 1 && s.phases[1].retained == 3 && s.widths[4].count == 1);
  for (bool cutoff : {false, true})
    s.observe(tree, tokens, scores, 2, {}, true, cutoff, 2, 2, order, 3, 2, 370);
  assert(s.histogram[256] == 2 && s.sources[Stats::Grammar][1].accepted == 1);
  assert(s.sources[Stats::Cutoff][1].accepted == 1);
}
