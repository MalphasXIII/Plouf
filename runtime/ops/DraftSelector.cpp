#include "ops/DraftSelector.hpp"

#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace plouf::ops {
namespace {

constexpr uint32_t kMostShards = PLOUF_DRAFT_SAMPLING_MOST_SHARDS;
constexpr uint32_t kPositions = PLOUF_DRAFT_PROPOSAL_TOKENS;
// Each position's group scores its 16 x 16 edge table eight edges per
// simdgroup task; eight simdgroups balance the seven-group B1 dispatch
// against the 28 groups of B4 (wider groups speed up B1 and slow down B4).
constexpr uint32_t kEdgeThreads = 256;

} // namespace

void DraftLogits::add(std::span<const Projection::RowRange> tokens, uint32_t stride, uint32_t lanes, uint64_t first) {
  for (const Projection::RowRange range : tokens) {
    if (!range.count) continue;
    if (count == runs.size()) throw std::invalid_argument("a draft's logits hold at most PLOUF_DRAFT_TOKEN_RUNS runs");
    if (first > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("a draft's logits exceed the kernel ABI");
    runs[count++] = {range.first, range.count, static_cast<uint32_t>(first), stride, lanes};
    first += range.count;
  }
}

DraftLogits DraftLogits::of(DraftVocabulary subset, uint32_t vocabulary, uint32_t stride, uint32_t lanes) {
  if (subset.leading > subset.trailing || subset.trailing > vocabulary)
    throw std::invalid_argument("a draft's tokens lie in its vocabulary");
  DraftLogits result;
  result.add(subset.rows(vocabulary), stride, lanes, 0);
  std::iota(result.places.begin(), result.places.end(), uint8_t{0});
  return result;
}

DraftSelector::DraftSelector(uint32_t vocabulary, StopTokens stopTokens)
    : vocabulary_(vocabulary), stopTokens_(stopTokens) {
  if (!vocabulary)
    throw std::invalid_argument("invalid draft selector vocabulary");
}

DraftSelectorWorkspace DraftSelector::workspace(uint32_t positions) {
  if (!positions)
    throw std::invalid_argument("invalid draft selector workspace position count");
  const uint64_t candidates = uint64_t{positions} * PLOUF_DRAFT_CANDIDATES;
  // Room for the most shards' partial values, then each position's 16 x 16
  // edge table.
  return {candidates * kMostShards * sizeof(uint32_t),
          candidates * (kMostShards + PLOUF_DRAFT_CANDIDATES) * sizeof(float),
          candidates * sizeof(uint32_t), candidates * sizeof(float)};
}

uint32_t DraftSelector::shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores) {
  if (!lanes || lanes > PLOUF_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (!cores)
    throw std::invalid_argument("a draft selector's shards are of a GPU's cores");
  if (threadgroupsPerFourCores == kNever)
    return kMostShards;
  // The rows' share x = resident / rows; the power of two p nearest it in
  // ratio, p / sqrt(2) <= x < p sqrt(2), doubles while x^2 >= 2 p^2.
  const uint64_t resident = uint64_t{threadgroupsPerFourCores} * cores;
  const uint64_t rows = uint64_t{4} * kPositions * lanes;
  uint32_t shards = 2;
  while (shards < kMostShards && resident * resident >= 2 * uint64_t{shards} * shards * rows * rows)
    shards *= 2;
  return shards;
}

void DraftSelector::add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                        const DraftCodebooks &codebooks, const DraftLogits &logits,
                        std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap,
                        const MtpSelection *mtp) const {
  if (lanes.empty() || lanes.size() > PLOUF_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (!(softcap >= 0.0F && std::isfinite(softcap)))
    throw std::invalid_argument("invalid draft selector softcap");
  const uint32_t count = static_cast<uint32_t>(lanes.size());
  if (mtp && (count != 1 || softcap != 0.0F)) throw std::invalid_argument("an MTP word joins one lane's draft");
  // The word takes a second lane's first row.
  const uint32_t places = mtp ? 2 : count;
  const uint64_t proposalRows = uint64_t{count} * kPositions;
  const std::span<const DraftTokenRun> runs = std::span(logits.runs).first(logits.count);
  if (runs.empty() || runs.front().lanes != places)
    throw std::invalid_argument("a draft's first logits hold every lane");
  uint64_t logitFloats = 0;
  for (size_t run = 0; run < runs.size(); ++run) {
    const DraftTokenRun &r = runs[run];
    if (uint64_t{r.token} + r.tokens > vocabulary_ && (r.token != vocabulary_ || r.tokens > logits.mapped))
      throw std::invalid_argument("a draft's tokens lie in its vocabulary");
    if (r.stride < r.tokens)
      throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
    if (!r.lanes || (run && r.lanes > runs[run - 1].lanes))
      throw std::invalid_argument("a draft's later logits hold no more lanes");
    logitFloats = std::max(logitFloats, r.logits + (mtp ? uint64_t{kPositions} + mtp->words - 1 : uint64_t{r.lanes} * kPositions - 1) * r.stride + r.tokens);
  }
  SelectorBatchParams params{};
  params.lanes = places;
  if (mtp) params.place[1] = 1;
  params.vocabulary = vocabulary_;
  params.shards = shards;
  params.runs = logits.count;
  std::ranges::copy(runs, params.run);
  std::bitset<PLOUF_MAXIMUM_BATCH_WIDTH> taken;
  DraftTreeParams tree{};
  tree.lanes = places;
  tree.mtp = mtp ? mtp->tempered ? 2 : 1 : 0;
  tree.softcap = softcap;
  std::ranges::copy(stopTokens_.ids, tree.stop_tokens);
  for (uint32_t lane = 0; lane < count; ++lane) {
    const DraftTreeLane &l = lanes[lane];
    // A tree's rows hold its anchor and every row's path below it, a verify
    // block's rows.
    if (l.depth >= PLOUF_TARGET_VERIFY_ROWS || l.chain > PLOUF_TREE_CHAIN_TOKENS ||
        l.children > PLOUF_TREE_CHILDREN)
      throw std::invalid_argument("invalid draft tree lane");
    if (!std::isfinite(l.calibration.slope) || !std::isfinite(l.calibration.capSlope) ||
        !std::ranges::all_of(l.calibration.intercepts, [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("invalid draft tree calibration");
    if (!(l.temperature >= 0.0F && std::isfinite(l.temperature)))
      throw std::invalid_argument("invalid draft tree temperature");
    const uint8_t place = logits.places[lane];
    if (place >= count || taken[place])
      throw std::invalid_argument("a draft's lanes each have a place of their own");
    taken.set(place);
    params.place[lane] = place;
    params.anchor[lane] = tree.anchor[lane] = l.anchor;
    tree.depth[lane] = l.depth;
    tree.chain[lane] = l.chain;
    tree.children[lane] = l.children;
    tree.slope[lane] = l.calibration.slope;
    if (l.temperature > 0.0F)
      tree.cap_slope = l.calibration.capSlope;
    std::ranges::copy(l.calibration.intercepts, tree.intercept[lane]);
    tree.temperature[lane] = l.temperature;
    tree.noise[lane][0] = static_cast<uint32_t>(l.noise);
    tree.noise[lane][1] = static_cast<uint32_t>(l.noise >> 32);
  }
  // A lane's proposal positions each take a row of the logits and the selector
  // hidden rows; its tree takes a verify block's rows.
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(count * kPositions),
                               partial = DraftSelector::workspace(places * kPositions);
  const uint64_t codebook = uint64_t{vocabulary_} * PLOUF_DRAFT_SELECTOR_RANK * 2;
  const uint64_t treeRows = uint64_t{count} * PLOUF_TARGET_VERIFY_ROWS;
  requireBytes(buffers.logits, logitFloats * sizeof(float), "draft logits");
  requireBytes(buffers.partialIds, partial.partialIdsBytes, "draft selector partial id");
  requireBytes(buffers.partialValues, partial.partialValuesBytes, "draft selector partial value");
  requireBytes(buffers.candidates, workspace.candidatesBytes, "draft candidate");
  requireBytes(buffers.unary, workspace.unaryBytes, "draft candidate score");
  requireBytes(buffers.selectorHidden, proposalRows * PLOUF_DRAFT_SELECTOR_RANK * 2, "draft selector hidden");
  requireBytes(codebooks.predecessor, codebook, "draft predecessor codebook");
  requireBytes(codebooks.successor, codebook, "draft successor codebook");
  requireBytes(buffers.chainTokens, uint64_t{count} * PLOUF_TREE_CHAIN_WORDS * sizeof(uint32_t),
               "draft tree chain token");
  requireBytes(buffers.chainRates,
               uint64_t{count} * PLOUF_TREE_CHAIN_TOKENS * PLOUF_TREE_AGREEMENTS * sizeof(float),
               "draft tree chain rate");
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{count} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.treeDraws, treeRows * PLOUF_TREE_CHILDREN, "draft tree draw");
  requireBytes(buffers.treeNext, treeRows * PLOUF_DRAFT_CANDIDATES * sizeof(float), "draft tree next");
  requireBytes(buffers.treeCaps, treeRows * sizeof(float), "draft tree cap");
  graph.add("draft_select_top16_sharded",
            {buffers.logits, buffers.partialIds, buffers.partialValues, logits.mapped ? logits.map : buffers.logits},
            params, {(uint64_t{count} * kPositions + (mtp ? mtp->words : 0)) * shards, 1, 1});
  MtpSelectParams word{.shards = shards,
                             .words = mtp ? mtp->words : 0,
                             .position = 0,
                             .table = places * kPositions * kMostShards * PLOUF_DRAFT_CANDIDATES,
                             .way = mtp ? mtp->way : 0,
                             .inject = mtp ? mtp->way == PLOUF_MTP_WORD ? 1 : mtp->inject : 0,
                             .inject_sure = mtp ? mtp->way == PLOUF_MTP_WORD ? 1 : mtp->injectSure.value_or(mtp->inject) : 0,
                             .outside_sure = mtp ? mtp->outsideSure.value_or(mtp->outside[0]) : 0.0F,
                             .place = mtp ? mtp->place : 0,
                             .selective = mtp && mtp->selective,
                             .allocate = mtp ? mtp->allocate : 0,
                             .entropy = mtp && mtp->entropy,
                             .a = {},
                             .b = {},
                             .outside = {},
                             .least = mtp ? mtp->least : 0.0F};
  if (mtp) {
    std::ranges::copy(mtp->a, word.a);
    std::ranges::copy(mtp->b, word.b);
    std::ranges::copy(mtp->outside, word.outside);
  }
  const auto edges = [&] {
    graph.add("draft_select_edges",
              {buffers.partialIds, buffers.partialValues, buffers.candidates, buffers.unary, buffers.selectorHidden,
               codebooks.predecessor, codebooks.successor},
              params, {uint64_t{count} * kPositions, 1, 1}, {kEdgeThreads, 1, 1});
  };
  const auto growShadow = [&](uint32_t mixed) {
    const DraftShadowTree &shadow = *mtp->shadow;
    DraftTreeParams own = tree;
    own.mtp = mixed;
    own.temperature[0] = shadow.temperature;
    own.slope[0] = shadow.calibration.slope;
    if (lanes[0].temperature > 0.0F) own.cap_slope = shadow.calibration.capSlope;
    std::ranges::copy(shadow.calibration.intercepts, own.intercept[0]);
    graph.add("draft_select_tree",
              {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
               shadow.tokens, shadow.trees, shadow.scores, shadow.sizes, shadow.draws, shadow.next, shadow.caps},
              own, {count, 1, 1}, {kPositions * PLOUF_DRAFT_CANDIDATES, 1, 1});
  };
  if (mtp && mtp->shadow && !mtp->shadow->layer) {
    edges();
    growShadow(0);
  }
  for (uint32_t position = 0; mtp && position < mtp->words; ++position) {
    word.position = position;
    graph.add("draft_mtp_inject", {buffers.partialIds, buffers.partialValues, mtp->word}, word, {1, 1, 1}, {32, 1, 1});
  }
  if (mtp && mtp->shadow && mtp->shadow->layer) {
    edges();
    MtpSelectParams alone = word;
    std::ranges::fill(alone.a, 0.0F);
    std::ranges::fill(alone.b, 0.0F);
    std::ranges::fill(alone.outside, 0.0F);
    alone.b[0] = 1.0F;
    graph.add("draft_mtp_mix", {buffers.candidates, buffers.unary, buffers.partialValues, mtp->word}, alone, {1, 1, 1},
              {32, 1, 1});
    growShadow(2);
  }
  graph.add("draft_select_edges",
            {buffers.partialIds, buffers.partialValues, buffers.candidates,
             buffers.unary, buffers.selectorHidden, codebooks.predecessor,
             codebooks.successor},
            params, {uint64_t{count} * kPositions, 1, 1},
            {kEdgeThreads, 1, 1});
  if (mtp)
    graph.add("draft_mtp_mix", {buffers.candidates, buffers.unary, buffers.partialValues, mtp->word}, word, {1, 1, 1},
              {32, 1, 1});
  // A group's threads take the lattice's rows, one a position and
  // predecessor, before its first thread grows the tree.
  graph.add("draft_select_tree",
            {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
             buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
             buffers.treeNext, buffers.treeCaps},
            tree, {count, 1, 1}, {kPositions * PLOUF_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::addMtpWord(metal::CommandGraph &graph, metal::MetalBuffer logits, metal::MetalBuffer token,
                               uint32_t count) {
  requireBytes(logits, uint64_t{count} * sizeof(float), "MTP logits");
  requireBytes(token, sizeof(uint32_t), "MTP token");
  graph.add("draft_mtp_word", {std::move(logits), std::move(token)}, count, {1, 1, 1}, {256, 1, 1});
}

void DraftSelector::addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                  const StepRows &step, float floor, const DraftShadowTree *shadow,
                                  const DraftRowWorth *worth) {
  requireStepRows(step);
  if (!(floor >= 0.0F && std::isfinite(floor)))
    throw std::invalid_argument("invalid verify rows floor");
  VerifyRowsParams params{.lanes = step.lanes, .rows = step.rows, .lane_cap = step.laneCap, .floor = floor,
                                .shadow = shadow ? 1U : 0U, .weighs = worth && worth->weighs ? 1U : 0U,
                          .most = worth ? worth->most : 0U, .chance = {}, .price = {}};
  if (worth) {
    std::ranges::copy(worth->chance, params.chance);
    std::ranges::copy(worth->price, params.price);
  }
  // It reads each lane's tree and writes the step's rows, in a thread a row
  // of the lanes' trees.
  const uint64_t treeRows = uint64_t{step.lanes} * PLOUF_TARGET_VERIFY_ROWS;
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{step.lanes} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.inputTokens, uint64_t{step.rows} * sizeof(uint32_t), "verify input token");
  requireBytes(buffers.treeRows, uint64_t{step.rows} * sizeof(TreeRow), "verify tree row");
  requireBytes(buffers.laneRows, uint64_t{step.lanes} * sizeof(LaneRows), "verify lane rows");
  requireBytes(buffers.verifySources, uint64_t{step.rows} * sizeof(uint32_t), "verify source");
  graph.add("draft_verify_rows",
            {buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.inputTokens,
             buffers.treeRows, buffers.laneRows, buffers.verifySources,
             shadow ? shadow->scores : buffers.treeScores, shadow ? shadow->sizes : buffers.treeSizes},
            params, {1, 1, 1}, {treeRows, 1, 1});
}

} // namespace plouf::ops
