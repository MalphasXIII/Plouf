#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_group_routes.h"
#include "metal/kernels/common/split_reduce.h"

// Row `row`'s selection as moe_route_selection makes it for a softmax router
// with one gated shared slice (shared/moe.metal), on one simdgroup: the same
// partial sums of the gate, in the same order, and the same ranking.
template <uint Slots, typename Scores>
inline void moe_route_select_simdgroup(Scores scores, device const bfloat *input, device const float *shared_gate,
                                       device uint *selected, device float *routing_weights,
                                       constant MoeRouteParams &params, uint row, uint lane) {
  constexpr uint PerLane = Slots / 32;
  float lane_scores[PerLane];
  for (uint slot = 0; slot < PerLane; ++slot) {
    const uint expert = lane + 32 * slot;
    lane_scores[slot] =
        expert < params.experts ? scores[ulong(row) * Slots + expert] : -numeric_limits<float>::infinity();
  }
  device const bfloat *row_input = input + ulong(row) * params.input_size;
  float total = 0.0f;
  for (uint partial = 0; partial < Slots / 32; ++partial) {
    float scalar = 0.0f;
    for (uint dimension = partial * 32 + lane; dimension < params.input_size; dimension += Slots)
      scalar += float(row_input[dimension]) * shared_gate[dimension];
    total += simd_sum(scalar);
  }
  const ulong row_routes = ulong(row) * (params.top_k + 1);
  if (lane == 0) {
    selected[row_routes + params.top_k] = params.experts;
    routing_weights[row_routes + params.top_k] = plouf_sigmoid(total);
  }
  // Every lane holds the ranked scores.
  float ordered[MOE_ROUTE_FUSED_TOP_K];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < PerLane; ++slot)
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
        best_slot = slot;
      }
    const float row_best = simd_max(best);
    const uint candidate = best == row_best ? lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner) lane_scores[best_slot] = -numeric_limits<float>::infinity();
    ordered[rank] = row_best;
    if (lane == 0) selected[row_routes + rank] = winner;
  }
  if (lane < params.top_k) {
    float denominator = 0.0f;
    for (uint other = 0; other < params.top_k; ++other)
      denominator += fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
    routing_weights[row_routes + lane] = fast::exp2((ordered[lane] - ordered[0]) * 1.44269504089f) / denominator;
  }
}

// Last: its floating-point pragma holds to the end of the file.
#include "metal/kernels/common/gguf_float_project.h"

static_assert(GGUF_FLOAT_THREADS == PLOUF_MOE_EXPERT_SLOTS, "a router tile's threads group the routes");

// A decode step's routing in one dispatch: the router's scores
// (gguf_float_bf16_f32), a threadgroup per column tile of at most
// GGUF_FLOAT_ROWS rows; the last of them to finish (split_reduce.h, `counter`
// zero before and after) selects each row's experts, a simdgroup a row, and
// groups the routes (moe_group_routes_verified).
kernel void moe_route_fused_bf16(
    device const bfloat *input [[buffer(0)]], device const uchar *router [[buffer(1)]],
    device coherent(device) float *scores [[buffer(2)]], device const float *shared_gate [[buffer(3)]],
    device uint *selected [[buffer(4)]], device float *routing_weights [[buffer(5)]],
    device MoeTileDescriptor *tiles [[buffer(6)]], device MoeTileCount *tile_count [[buffer(7)]],
    device uint *grouped_routes [[buffer(8)]], device uint *route_rows [[buffer(9)]],
    device const uint *slots [[buffer(10)]], device uint *expert_slots [[buffer(11)]],
    device const PloufLaneRows *lane_rows [[buffer(12)]], device atomic_uint *counter [[buffer(13)]],
    constant MoeRouteFusedParams &p [[buffer(14)]], uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[GGUF_FLOAT_SPLITS * gguf_float::kFragments * 32];
  threadgroup uint arrival[1];
  threadgroup atomic_uint counts[PLOUF_MOE_EXPERT_SLOTS];
  threadgroup atomic_uint cursors[PLOUF_MOE_EXPERT_SLOTS];
  threadgroup uint first_rows[PLOUF_MOE_EXPERT_SLOTS];
  threadgroup uint4 simd_totals[PLOUF_MOE_EXPERT_SLOTS / 32];
  typedef device coherent(device) float *Scores;
  gguf_float::project<bfloat, float>(
      input,
      FloatProjection<float, Scores>{router, scores, p.router.output_size[0], p.router.out_stride[0],
                                     p.router.out_offset[0], tile},
      p.router, 0, sg, lane, parts);
  if (!split_arrive_last(counter, p.router.output_size[0] / GGUF_FLOAT_COLUMNS, tid, arrival)) return;
  for (uint row = sg; row < p.route.rows; row += GGUF_FLOAT_SPLITS)
    moe_route_select_simdgroup<PLOUF_MOE_EXPERT_SLOTS>(scores, input, shared_gate, selected, routing_weights,
                                                       p.route, row, lane);
  threadgroup_barrier(mem_flags::mem_device);
  moe_group_routes_phase<PLOUF_MOE_EXPERT_SLOTS, 1, true, false>(
      selected, tiles, tile_count, grouped_routes, route_rows, slots, expert_slots, lane_rows, p.group, tid, lane,
      sg, counts, cursors, first_rows, simd_totals);
  split_release(counter, tid);
}
