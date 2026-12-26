#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string_view>

namespace plouf::model {

// A token a cycle proposed, in its tree: under which other, from where, how
// likely it was to be kept, and what came of it. Not which token it was.
struct ProposedToken {
  enum State : uint8_t { LeftOut, Refused, Accepted };
  uint8_t parent = 0, source = 0, state = 0;
  // The estimate that the least-chance setting is held against, in thousandths.
  uint16_t chance = 0;
};

// The latest decode cycles, one after another, for the Live screens: when each
// ended, how long it took, the tokens it proposed, the rows it verified and the
// tokens it kept, over every lane. No token, text or request identifier is held.
struct CycleLog {
  static constexpr unsigned capacity = 128, nodes = 16;
  struct Entry {
    float wall = 0, gpu = 0;
    uint16_t rows = 0, kept = 0, lanes = 0, proposed = 0;
    // Milliseconds since 1970, as the cycle's results were read.
    double ended = 0;
    // The tree of a lone lane while statistics are on: `size` rows, the first
    // the token the cycle starts from.
    uint8_t size = 0;
    std::array<ProposedToken, nodes> tree{};
  };
  // The cycles since the model loaded; the latest `capacity` are in `entries`,
  // cycle n at n % capacity.
  uint64_t total = 0;
  std::array<Entry, capacity> entries{};

  void add(const Entry &entry) noexcept { entries[total++ % capacity] = entry; }

  template<class Visit>
  void visit(Visit visit) const {
    for (uint64_t n = total - std::min<uint64_t>(total, capacity); n < total; ++n)
      visit(entries[n % capacity]);
  }
};

// Per-model single-lane counters. No tokens or request identifiers survive observe().
struct PloufStats {
  static constexpr unsigned limit = 16;
  struct Bin {
    uint64_t proposed = 0, verified = 0, accepted = 0;
  };
  enum Source { Draft, Lookup, Both, Grammar, Cutoff, Unknown, Second, Sources };
  static constexpr std::string_view names[] = {"draft", "lookup", "both", "grammar", "cutoff", "unknown", "second"};
  std::array<std::array<Bin, limit>, Sources> sources{};
  // The tree observed last.
  std::array<ProposedToken, limit> tree{};
  uint8_t treeSize = 0;
  struct Cycle {
    uint64_t count = 0, retained = 0;
    double ms = 0;
  };
  std::array<Cycle, limit + 1> widths{};
  std::array<Cycle, 4> phases{};
  std::array<uint64_t, 257> histogram{};
  bool enabled = false;
  bool adaptive = false;
  // PLOUF_MULTI: 1 votes among the lookup's matches, 2 proposes two of them.
  bool multi = false, second = false;
  uint64_t lookupAttempts = 0, lookupChanges = 0;
  // Cycles of a second continuation, and of them those whose target left the
  // first where the second does, and took the second's token.
  uint64_t seconds = 0, secondLabels = 0, secondHits = 0;
  // The lone lane's step costs by rows (StepCosts::refinement), in
  // milliseconds, as they are now: not counters.
  struct Price {
    double base = 0, correction = 0;
    uint64_t cycles = 0;
    bool retimed = false;
  };
  std::array<Price, limit + 1> prices{};
  double commonCorrection = 0, disturbed = 0;
  uint32_t retimedPoints = 0, doubtfulPoints = 0;

  template<class Row>
  void observe(const Row *tree, const uint32_t *tokens, const float *scores, uint32_t size,
               std::span<const uint32_t> lookup, bool forced, bool cutoff, unsigned phase,
               unsigned width, const uint32_t *order, uint32_t mask, unsigned retained, double ms,
               std::span<const uint32_t> second = {}) {
    if (!width || width > limit || !size || phase >= phases.size() || !std::isfinite(ms) || ms < 0)
      return;
    for (Cycle *c : {&widths[width], &phases[phase]}) {
      ++c->count;
      c->retained += retained;
      c->ms += ms;
    }
    ++histogram[static_cast<unsigned>(std::min(256.0, std::ceil(ms)))];
    std::array<unsigned, limit> depths{};
    std::array<bool, limit> matches{}, seconds{};
    // Metal packs paths in traversal order. Retention bits index the packed rows.
    uint32_t verified = 0, accepted = 0;
    for (unsigned j = 0; j < width; ++j) {
      if (order[j] >= limit)
        continue;
      verified |= 1u << order[j];
      accepted |= ((mask >> j) & 1u) << order[j];
    }
    matches[0] = seconds[0] = true;
    this->tree[0] = {.source = Unknown, .state = ProposedToken::Accepted, .chance = 1000};
    treeSize = static_cast<uint8_t>(std::min(size, limit));
    for (unsigned i = 1; i < std::min(size, limit); ++i) {
      const unsigned parent = tree[i].parent;
      this->tree[i] = {.source = Unknown};
      if (parent >= i)
        continue;
      const unsigned depth = depths[i] = depths[parent] + 1;
      const bool copied = matches[i] = matches[parent] && depth <= lookup.size() &&
                                       lookup[depth - 1] == tokens[i];
      const bool other = seconds[i] = seconds[parent] && depth <= second.size() && second[depth - 1] == tokens[i];
      const bool draft = scores[2*i] >= 0 && scores[2*i] <= 1;
      const Source source = forced ? (cutoff ? Cutoff : Grammar)
                            : copied ? (draft ? Both : Lookup) : draft ? Draft : other ? Second : Unknown;
      Bin &bin = sources[source][depth];
      ++bin.proposed;
      if (verified & (1u << i)) {
        ++bin.verified;
        bin.accepted += (accepted >> i) & 1u;
      }
      const float chance = scores[2*i+1];
      this->tree[i] = {.parent = static_cast<uint8_t>(parent),
                       .source = static_cast<uint8_t>(source),
                       .state = static_cast<uint8_t>(!(verified & (1u << i)) ? ProposedToken::LeftOut
                                                     : accepted & (1u << i) ? ProposedToken::Accepted
                                                                            : ProposedToken::Refused),
                       .chance = static_cast<uint16_t>(chance > 0 ? std::min(1.0F, chance) * 1000.0F : 0.0F)};
    }
  }
};
} // namespace plouf::model
