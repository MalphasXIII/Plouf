#pragma once
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/moe_expert_slab.h"

// Whether a verified grouping leaves routed route `route` out: its row lies
// past the last lane's rows, so in no lane's, which no lane verifies
// (MoeGroupParams).
template <uint Shared, bool Verified>
inline bool moe_unverified_route(device const PloufLaneRows *lane_rows, constant MoeGroupParams &params,
                                 uint route) {
  if (!Verified)
    return false;
  const PloufLaneRows last = lane_rows[params.lanes - 1];
  return route / (params.top_k + Shared) >= last.first + last.rows;
}

// Sorts one command's routes by expert into tiles of at most tile_rows routes
// of one expert, a grouped row per route, each tile's rows following the tile
// before it's (MoeTileDescriptor). One threadgroup covers all routes and
// thread e owns expert e's count, tiles and first grouped row. The tiles of
// experts the slot table holds come first, then the shared slices', slice
// after slice, each slice's holding every row in order, then those of
// experts it marks MOE_SLOT_ABSENT. It writes the tile count with the expert
// passes' grids (MoeTileCount), for chained passes zeroes their counters, and
// copies a streamed block's slot table into expert_slots
// (ops::MoeScratch::expertSlots). Slots threads, one per expert slot. A
// Verified grouping routes its lanes' rows alone (MoeGroupParams).
template <uint Slots, uint Shared, bool Verified, bool LastOnly>
inline void moe_group_routes_phase(
    device const uint *selected, device MoeTileDescriptor *tiles, device MoeTileCount *tile_count,
    device uint *grouped_routes, device uint *route_rows, device const uint *slots, device uint *expert_slots,
    device const PloufLaneRows *lane_rows,
    constant MoeGroupParams &params, uint thread_index, uint simd_lane, uint simd_group,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors, threadgroup uint *first_rows,
    threadgroup uint4 *simd_totals) {
  const uint routes_per_row = params.top_k + Shared;
  const uint routes = params.rows * routes_per_row;
  // A streamed grouping's slot, loaded before the counting: copied for the
  // passes beside the load, its absent bit parked in first_rows until the
  // counts are in.
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  first_rows[thread_index] = slot & MOE_SLOT_ABSENT;
  atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) >= Shared &&
        !moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
  if constexpr (LastOnly) {
    // Keep the whole group of each expert the last row reads: reducing
    // its count can change moe_column_tile and the rounding of its sum.
    bool keep = false;
    for (uint i = 0; i < params.top_k; ++i)
      keep |= selected[routes - routes_per_row + i] == thread_index;
    if (!keep) count = 0;
  }
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const bool absent = first_rows[thread_index];
  // The tiles and rows of the experts before this one: the resident
  // experts' (x, z) and the absent ones' (y, w).
  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31)
    simd_totals[simd_group] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 total = 0;
  for (uint group = 0; group < Slots / 32; ++group) {
    if (group < simd_group)
      prefix += simd_totals[group];
    total += simd_totals[group];
  }
  const uint shared_tiles =
      (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint resident = total.x + Shared * shared_tiles;
  // The shared slices' rows follow the resident experts', and the absent
  // experts' theirs.
  const uint shared_first_row = total.z;
  // PLOUF essai de nuit : hors flux, les tuiles de l'expert partage passent en tete, ou un prechargement les trouve.
  const bool shared_ahead = params.shared_ahead && !params.streamed;
  const uint tile_offset = absent ? resident + prefix.y : prefix.x + (shared_ahead ? Shared * shared_tiles : 0);
  const uint first_row = absent ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
  first_rows[thread_index] = LastOnly && !count ? ~0u : first_row;
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) < Shared)
      continue;
    if (moe_unverified_route<Shared, Verified>(lane_rows, params, route)) {
      route_rows[route] = ~0u;
      continue;
    }
    const uint expert = selected[route];
    if (LastOnly && first_rows[expert] == ~0u) {
      route_rows[route] = ~0u;
      continue;
    }
    const uint row = first_rows[expert] +
                     atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }

  // Slice s's tiles and grouped rows follow slice s - 1's.
  for (uint tile = thread_index; tile < shared_tiles; tile += Slots) {
    for (uint slice = 0; slice < Shared; ++slice)
      tiles[(shared_ahead ? 0 : total.x) + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
  }
  for (uint row = thread_index; row < params.rows; row += Slots) {
    for (uint slice = 0; slice < Shared; ++slice) {
      const uint route = row * routes_per_row + params.top_k + slice;
      const uint grouped = shared_first_row + slice * params.rows + row;
      grouped_routes[grouped] = route;
      route_rows[route] = grouped;
    }
  }
  const uint live = resident + total.y;
  if (thread_index == 0) {
    *tile_count = MoeTileCount{live, resident,
                               {params.gate_up_columns, live, 1}, {params.down_columns, live, 1},
                               {params.gate_up_columns, resident, 1}, {params.down_columns, resident, 1},
                               {params.gate_up_columns, total.y, 1},
                               {params.down_columns, total.y, 1},
                               {live * (params.gate_up_columns + params.down_columns), 1, 1}};
  }
  if (params.chained) {
    device uint *counters = reinterpret_cast<device uint *>(tile_count + 1);
    for (uint word = thread_index; word < live * moe_chained_tile_words(params.down_columns); word += Slots)
      counters[word] = 0;
  }
}
