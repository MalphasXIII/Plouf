#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace plouf::model {
namespace {

// The table's first size in slots, 2 KB a request. A 128K-token prompt of
// this repository's sources doubles it 9 times, in about 14% of the time
// its append took on an M5 Pro; the 5 doublings from 4096 slots took as
// long.
constexpr size_t kInitialSlots = 256;

} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitialSlots) {}

// The root consumes the minimum match in one step. Verify every token
// of the key at the child's latest end, including on a hash collision.
size_t LookupIndex::locate(uint32_t parent, uint32_t pos) const noexcept {
  static_assert(kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const uint32_t token = tokens_[pos - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{tokens_[pos - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{tokens_[pos - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return at;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == tokens_[pos - 1] && tokens_[prev - 2] == tokens_[pos - 2])))
      return at;
  }
}

void LookupIndex::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, latest(e.child))] = e;
}

void LookupIndex::enableConsensus() {
  if (!tokens_.empty())
    throw std::logic_error("enable consensus before indexing");
  previous_.resize(kWindow);
}

void LookupIndex::extend(uint32_t pos) {
  // Each token adds at most one table entry. Splitting an existing
  // edge keeps both new branches inline.
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    auto &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.token == token)
      link = &node.first.child;
    else if (parent && node.second.token == token)
      link = &node.second.child;
    else {
      auto &edge = table_[locate(parent, pos)];
      if (!parent && !previous_.empty()) {
        // The root edge still points to the latest *previous* trigram.
        const uint32_t distance = edge.child ? pos - latest(edge.child) : 0;
        previous_[pos % kWindow] = distance < kWindow ? static_cast<uint16_t>(distance) : 0;
      }
      if (!edge.child) {
        edge = {parent, kLeaf | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latest(child);
    const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
    uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
    while (common < depth && tokens_[pos - common] == tokens_[old - common])
      ++common;
    // The latest end under this edge wins a tie anywhere along it.
    // Descending further can only improve the match.
    match_ = {common, old};
    if ((child & kLeaf) && common == depth) {
      // Even when the earlier occurrence reaches the start of the
      // request, the newer leaf wins every match the old one could.
      *link = kLeaf | pos;
      return;
    }
    if (common < depth) {
      // Replace the link before push_back can invalidate it.
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, {tokens_[old - common], child}, {tokens_[pos - common], kLeaf | pos}});
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::append(std::span<const uint32_t> tokens) {
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a lookup index holds at most 2^31 tokens");
  const auto begin = static_cast<uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  for (uint32_t pos = std::max(begin, kMinimumMatch - 1); pos < tokens_.size(); ++pos)
    extend(pos);
}

std::span<const uint32_t> LookupIndex::proposals(uint32_t count) const noexcept {
  if (!match_.length)
    return {};
  const size_t begin = size_t{match_.end} + 1;
  return std::span(tokens_).subspan(begin, std::min<size_t>(count, tokens_.size() - begin));
}

size_t LookupIndex::continuations(uint32_t count, std::array<std::span<const uint32_t>, 4> &paths) const noexcept {
  paths[0] = proposals(count);
  if (paths[0].empty() || previous_.empty())
    return !paths[0].empty();
  size_t used = 1;
  const auto history = tokens();
  const auto suffix = history.last(match_.length);
  // Search backwards from the trie winner. Cap work independently of context.
  const size_t first = history.size() > kWindow ? history.size() - kWindow : 0;
  for (size_t end = match_.end; end > first && end >= suffix.size() && used < paths.size();) {
    const auto distance = previous_[end % kWindow];
    if (!distance || distance > end - first)
      break;
    end -= distance;
    if (end + 1 < suffix.size())
      break;
    if (!std::equal(suffix.begin(), suffix.end(), history.begin() + (end + 1 - suffix.size())))
      continue;
    paths[used++] = history.subspan(end + 1, std::min<size_t>(count, history.size() - end - 1));
  }
  return used;
}

LookupIndex::Alternative LookupIndex::alternative(uint32_t count, bool voted) const noexcept {
  std::array<std::span<const uint32_t>, 4> paths;
  const size_t used = continuations(count, paths);
  if (voted) {
    // The voted one first, the others still the latest first.
    const auto *chosen = consensus(count).data();
    const auto at = std::ranges::find(paths, chosen, [](const auto &path) { return path.data(); });
    if (at != paths.end())
      std::rotate(paths.begin(), at, at + 1);
  }
  const auto latest = paths[0];
  // Where each leaves the first, past its end for one that does not.
  std::array<size_t, 4> forks{};
  for (size_t i = 1; i < used; ++i) {
    const size_t shared = std::min(latest.size(), paths[i].size());
    while (forks[i] < shared && latest[forks[i]] == paths[i][forks[i]]) ++forks[i];
    if (forks[i] == shared)
      forks[i] = count;
  }
  size_t winner = 0, best = 0;
  for (size_t i = 1; i < used; ++i) {
    if (forks[i] >= count)
      continue;
    size_t votes = 0;
    for (size_t j = 1; j < used; ++j)
      votes += forks[j] == forks[i] && paths[j][forks[j]] == paths[i][forks[i]];
    if (votes > best) {
      best = votes;
      winner = i;
    }
  }
  if (!winner)
    return {};
  return {paths[winner], static_cast<uint32_t>(forks[winner])};
}

std::span<const uint32_t> LookupIndex::consensus(uint32_t count) const noexcept {
  std::array<std::span<const uint32_t>, 4> paths;
  size_t used = continuations(count, paths);
  const auto latest = paths[0];
  if (used < 3)
    return latest;
  // Majority at the earliest differing position wins. Break ties by recency,
  // then restrict subsequent votes to the winning prefix.
  for (size_t depth = 0; depth < count && used > 1; ++depth) {
    size_t winner = 0, best = 0;
    for (size_t i = 0; i < used; ++i) {
      if (paths[i].size() <= depth)
        continue;
      size_t votes = 0;
      for (size_t j = 0; j < used; ++j)
        votes += paths[j].size() > depth && paths[j][depth] == paths[i][depth];
      if (votes > best) {
        best = votes;
        winner = i;
      }
    }
    if (best < 2)
      break;
    const auto token = paths[winner][depth];
    size_t kept = 0;
    for (size_t i = 0; i < used; ++i)
      if (paths[i].size() > depth && paths[i][depth] == token)
        paths[kept++] = paths[i];
    used = kept;
  }
  return paths[0];
}

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < LookupIndex::kMinimumMatch)
    throw std::invalid_argument("invalid lookup match length");
  return std::min(static_cast<uint32_t>(std::bit_width(length)) - 2, kLengthBuckets - 1);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) noexcept {
  return std::min(static_cast<uint32_t>(std::bit_width(depth)), kDepthBuckets - 1);
}

float LookupAcceptance::rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t l = lengthBucket(length), d = depthBucket(depth);
  const auto a = static_cast<uint32_t>(agreement);
  const Count &count = counts_[samples][l][d][a];
  return static_cast<float>((count.accepted + kPriorLabels * kPrior[l][d][a]) / (count.labels + kPriorLabels));
}

void LookupAcceptance::observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified,
                               uint32_t accepted) {
  const uint32_t l = lengthBucket(length);
  if (accepted > verified.size())
    throw std::invalid_argument("invalid lookup outcome");
  const size_t labels = std::min<size_t>(accepted + 1, verified.size());
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  Counts &counts = counts_[samples];
  for (auto &depths : counts)
    for (auto &agreements : depths)
      for (Count &count : agreements) {
        count.accepted *= decay;
        count.labels *= decay;
      }
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? 1.0 : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += 1.0;
    };
    add(verified[depth]);
    if (verified[depth] != LookupAgreement::Unknown)
      add(LookupAgreement::Unknown);
  }
}

LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates) {
  constexpr uint32_t kCandidates = PLOUF_DRAFT_CANDIDATES;
  if ((uint64_t{depth} + 1) * kCandidates > candidates.size())
    return LookupAgreement::Unknown;
  const std::span<const uint32_t> at = candidates.subspan(uint64_t{depth} * kCandidates, kCandidates);
  if (at.front() == token)
    return LookupAgreement::Top;
  return std::ranges::find(at, token) != at.end() ? LookupAgreement::Candidate : LookupAgreement::Absent;
}

LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                            std::span<const ops::TreeRow> tree, uint32_t verifyRows, std::span<const uint32_t> retained,
                            std::span<const uint32_t> candidates) {
  if (verifyRows > treeTokens.size() || verifyRows > tree.size())
    throw std::invalid_argument("invalid lookup outcome tree");
  LookupOutcome outcome;
  uint32_t row = 0;
  for (uint32_t depth = 0; depth < chain.size() && depth < retained.size(); ++depth) {
    uint32_t child = 0;
    for (uint32_t at = row + 1; at < verifyRows && !child; ++at)
      child = tree[at].parent == row && treeTokens[at] == chain[depth] ? at : 0;
    if (!child)
      break;
    outcome.verified.push_back(lookupAgreement(chain[depth], depth, candidates));
    if (retained[depth] != chain[depth])
      break;
    ++outcome.accepted;
    row = child;
  }
  return outcome;
}

} // namespace plouf::model
