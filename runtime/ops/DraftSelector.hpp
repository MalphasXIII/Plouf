#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/LaneRows.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Weights.hpp"

#include <optional>
#include <array>
#include <cstdint>
#include <span>

namespace plouf::ops {

struct DraftSelectorWorkspace final {
  uint64_t partialIdsBytes = 0;
  uint64_t partialValuesBytes = 0;
  uint64_t candidatesBytes = 0;
  uint64_t unaryBytes = 0;
};

struct DraftSelectorBuffers final {
  // fp32, where the step's DraftLogits lay them: a row of each proposal
  // position of a lane, none of its anchor's, whose query row proposes
  // nothing.
  metal::MetalBuffer logits;
  metal::MetalBuffer partialIds;
  metal::MetalBuffer partialValues;
  metal::MetalBuffer candidates;
  metal::MetalBuffer unary;
  // bf16 [places][PLOUF_DRAFT_PROPOSAL_TOKENS][PLOUF_DRAFT_SELECTOR_RANK],
  // at the lanes' places (DraftLogits).
  metal::MetalBuffer selectorHidden;
  // Each lane's host chain (DraftTreeParams in metal/abi/Sampling.h): uint32
  // [lanes][PLOUF_TREE_CHAIN_WORDS] tokens (PLOUF_TREE_SECOND_FORK), and fp32
  // [lanes][PLOUF_TREE_CHAIN_TOKENS][PLOUF_TREE_AGREEMENTS] estimates.
  metal::MetalBuffer chainTokens;
  metal::MetalBuffer chainRates;
  // Each lane's tree (DraftTreeParams), up to PLOUF_TARGET_VERIFY_ROWS rows
  // from row lane x PLOUF_TARGET_VERIFY_ROWS in the order the selector took
  // them, best first: each row's token, its tree row (metal/abi/VerifyTree.h)
  // and its scores, fp32 pairs of its draft probability (-1 for a row a host
  // chain token made) and its estimate, the chance that the target accepts
  // it, which a later step's choice of rows reads; uint32 [lanes], the rows
  // each tree holds; and of each row the candidate indices of the children
  // it drew, in the order drawn (uint8 [PLOUF_TREE_CHILDREN], 0xff past
  // them), and its next position's candidates' probabilities (fp32
  // [PLOUF_DRAFT_CANDIDATES]), which a sampled verify row's selection tests
  // (metal/abi/Sampling.h); and each row's cap (fp32), at most which the
  // draft step to it estimated it (DraftTreeParams; 1 for a row of no draft
  // probability).
  metal::MetalBuffer treeTokens;
  metal::MetalBuffer trees;
  metal::MetalBuffer treeScores;
  metal::MetalBuffer treeSizes;
  metal::MetalBuffer treeDraws;
  metal::MetalBuffer treeNext;
  metal::MetalBuffer treeCaps;
  // A decode step's rows (ops::StepRows) as addVerifyRows lays them out from
  // the trees: each row's token, its verify input, its tree row, and its
  // source, the row of its lane's tree it is (uint32, PLOUF_NO_TOKEN for a
  // row of no lane), packed in lane order; and each lane's rows
  // (PloufLaneRows).
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer treeRows;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer verifySources;
};

// The estimate of a draft step of probability q at proposal position p:
// logit(estimate) = slope * logit(q) + capSlope * log(cap) + intercepts[p]
// (DraftTreeParams).
struct DraftCalibration final {
  float slope = 1.0F;
  std::array<float, PLOUF_DRAFT_PROPOSAL_TOKENS> intercepts{};
  float capSlope = 0.0F;
};

// How one lane's tree grows (DraftTreeParams): from its anchor, over a
// verify block's rows, no row deeper than `depth` (the tokens it may retain
// less one) nor more rows than depth + 1, with the first `chain` tokens of
// its host chain and up to
// `children` children a draft row (none: its rows are its host chain's), its
// draft steps estimated by `calibration`. A greedy lane (temperature 0) takes
// a row's most likely candidates; a sampled lane draws them without
// replacement at its temperature, with the cycle's `noise`.
struct DraftTreeLane final {
  uint32_t anchor = 0;
  uint32_t depth = 0;
  uint32_t chain = 0;
  uint32_t children = PLOUF_TREE_CHILDREN;
  DraftCalibration calibration{};
  float temperature = 0.0F;
  uint64_t noise = 0;
};

// The tokens a draft proposes from: the vocabulary's first `leading`, then its
// tokens from `trailing` to its end. The default holds every token.
struct DraftVocabulary final {
  uint32_t leading = 0;
  uint32_t trailing = 0;

  // Its tokens in a vocabulary of `vocabulary` tokens.
  [[nodiscard]] constexpr uint32_t columns(uint32_t vocabulary) const noexcept {
    return leading + (vocabulary - trailing);
  }
  [[nodiscard]] constexpr bool holds(uint32_t token) const noexcept { return token < leading || token >= trailing; }
  // The rows of a vocabulary head of `vocabulary` rows that write its tokens'
  // logits, in order (Projection::rows): the head's view over it.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rows(uint32_t vocabulary) const noexcept {
    return {{{0, leading}, {trailing, vocabulary - trailing}}};
  }
  // The same of the tokens it holds and `within`, a part of it, does not.
  [[nodiscard]] constexpr std::array<Projection::RowRange, 2> rowsPast(DraftVocabulary within) const noexcept {
    const uint32_t lead = *this == DraftVocabulary{} ? within.trailing : leading,
                   trail = *this == DraftVocabulary{} ? within.trailing : trailing;
    return {{{within.leading, lead - within.leading}, {trail, within.trailing - trail}}};
  }
  bool operator==(const DraftVocabulary &) const = default;
};

// Where a draft step's logits lie (DraftTokenRun in metal/abi/Sampling.h), in
// blocks of a head's outputs each, and each lane's place in them: its
// proposal rows' in every block and its selector hidden rows'.
struct DraftLogits final {
  std::array<DraftTokenRun, PLOUF_DRAFT_TOKEN_RUNS> runs{};
  uint32_t count = 0;
  std::array<uint8_t, PLOUF_MAXIMUM_BATCH_WIDTH> places{};
  // The tokens of a run that starts at the vocabulary's size, in order: u32s.
  metal::MetalBuffer map;
  uint32_t mapped = 0;

  // Adds the block of the lanes at places 0 to `lanes` - 1, whose rows hold
  // the tokens of `tokens` in order, `stride` floats apart from float `first`
  // of the logits on.
  void add(std::span<const Projection::RowRange> tokens, uint32_t stride, uint32_t lanes, uint64_t first);
  // `lanes` lanes at their own places, all proposing from `subset` of a
  // vocabulary of `vocabulary` tokens, in one block.
  [[nodiscard]] static DraftLogits of(DraftVocabulary subset, uint32_t vocabulary, uint32_t stride, uint32_t lanes);
};

// The draft's selector codebooks, which score the edge from a proposal
// position's predecessor candidate to each of its candidates.
struct DraftCodebooks final {
  metal::MetalBuffer predecessor;
  metal::MetalBuffer successor;
};

// The DFlash draft's proposal policy (draft_select_* in
// metal/kernels/decode/sampling.metal): each lane keeps the
// PLOUF_DRAFT_CANDIDATES most likely draft tokens of every proposal
// position, scores each candidate with its edge from the previous position's
// candidate, and grows its verify block's rows into a tree over them and its
// host chain, best first by the estimate that the target accepts each row's
// path (DraftTreeParams), a greedy lane's rows its most likely candidates
// and a sampled lane's its draws, which its verify rows' rejection sampling
// tests, no row past a stop token of its target's and a greedy lane's of
// none. A greedy tree of one child a row and no chain is the draft's most
// likely chain.
// The MTP layer's word beside one lane's draft (MtpSelectParams), whose logits
// lie in the row after the lane's positions: the selector's partial buffers
// hold two lanes' then.
// The tree the draft alone would have grown, of which nothing is verified: it
// tells how many rows the cycle verifies.
struct DraftShadowTree final {
  metal::MetalBuffer tokens, trees, scores, sizes, draws, next, caps;
  DraftCalibration calibration{};
  // The lane's own, which the draft draws at without PLOUF_SHARP.
  float temperature = 0.0F;
  // Whether its first position takes the MTP layer's probabilities alone, the
  // later ones, which the layer does not predict, the draft's.
  bool layer = false;
};

struct MtpSelection final {
  std::optional<DraftShadowTree> shadow;
  metal::MetalBuffer word;
  uint32_t way = PLOUF_MTP_MIX;
  // 1, or 2 with the word after its first, in the next row.
  uint32_t words = 1;
  // Fitted on 20 answers of Qwen4-35B-A3B at temperature 1.
  uint32_t inject = 4, allocate = 0, place = 0;
  bool selective = false, tempered = false;
  // Of a sure draft, where they differ.
  std::optional<uint32_t> injectSure;
  std::optional<float> outsideSure;
  bool entropy = false;
  std::array<float, 4> a{0.337F}, b{0.416F}, outside{-1.826F};
  float least = 0.05F;
};

// PLOUF_LEAF: what a row of a lane's tree must be worth to be verified, and
// the most of the plan's rows (VerifyRowsParams).
struct DraftRowWorth final {
  bool weighs = false;
  uint32_t most = 0;
  std::array<float, PLOUF_ROW_FEATURES> chance{}, price{};
};

class DraftSelector final {
public:
  // The token of the largest of `count` fp32 logits (draft_mtp_word).
  static void addMtpWord(metal::CommandGraph &graph, metal::MetalBuffer logits, metal::MetalBuffer token,
                         uint32_t count);
  // Over a target's `vocabulary`, whose sequences `stopTokens` end.
  explicit DraftSelector(uint32_t vocabulary, StopTokens stopTokens = {});

  // Exact scratch/output bytes for that many proposal positions, at the
  // most shards a row (PLOUF_DRAFT_SAMPLING_MOST_SHARDS).
  [[nodiscard]] static DraftSelectorWorkspace workspace(uint32_t positions);
  // The shards of each proposal row's top-16 in a step of `lanes` lanes on
  // `cores` GPU cores, every four of which keep `threadgroupsPerFourCores`
  // of its threadgroups resident (KernelCalibration::draft): the power of
  // two from 2 to PLOUF_DRAFT_SAMPLING_MOST_SHARDS nearest in ratio to the
  // rows' share of them; the most where no share binds (kNever).
  [[nodiscard]] static uint32_t shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores);

  // Each lane's proposals from the tokens of the blocks that hold its place in
  // `logits`, the first of which holds every lane (a padded head's columns of
  // no token lie in no run), each row's top-16 over `shards` shards of them
  // (shards), each candidate's score after its edge softcapped at `softcap`
  // (DraftTreeParams; 0: none).
  void add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const DraftCodebooks &codebooks,
           const DraftLogits &logits, std::span<const DraftTreeLane> lanes, uint32_t shards,
           float softcap = 0.0F, const MtpSelection *mtp = nullptr) const;
  // After add: the rows of a decode step of `step.lanes` lanes
  // (VerifyRowsParams), the trees' best rows that the step's rows and its
  // lane cap hold, none past an anchor estimated below `floor`, each lane's
  // numbered in preorder, and the step's rows past them of no lane.
  static void addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, const StepRows &step,
                            float floor = 0.0F, const DraftShadowTree *shadow = nullptr,
                            const DraftRowWorth *worth = nullptr);

private:
  uint32_t vocabulary_ = 0;
  StopTokens stopTokens_;
};

} // namespace plouf::ops
