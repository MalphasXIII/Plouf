#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/lane_table.h"
#include <metal_stdlib>

using namespace metal;

// The dispatch sequence (PloufAttentionParams) that holds the dispatch's
// tile `tile`, as the host lists it. A sequence's place among them, offset by
// first_sequence, names its page table (plouf_attention_page_table) and its
// entry of the command's layout. The lookup is one read, the same at any
// width: a tile whose sequence a loop to params.sequences found ran its page
// loop up to a quarter slower (the 64-fused-row tiles of two KV heads), and a
// search of halving steps, each read waiting for the one before, ran the
// reduce slower at four and eight sequences. A select over every entry's
// first tile, whose count grows with the width, ran the reduce of one
// sequence with a short history faster.
inline uint plouf_attention_sequence_of_tile(constant PloufAttentionParams &params, uint tile) {
  return params.tile_sequence[tile];
}

// Which of its part's history splits place `p` of a dense dispatch is
// (PloufAttentionSplits). It is read through a float, which hides from the
// compiler that it is a byte: compiled with its range known, the page loops of
// 64 fused rows over bf16 queries (the 35B's and the 122B's tiles) took 1-5%
// longer on a 32-core M5 Max.
inline uint plouf_attention_split_index(constant PloufAttentionSplits &splits, uint p) {
  return uint(float(splits.index[p]) + 0.5f);
}

// Dispatch sequence s's page table: entry first_sequence + s of the
// command's page tables, a lane table of a page table a sequence
// (ops::PagedAttention), one table for all of a plan's dispatches.
inline device const PloufKvPage *plouf_attention_page_table(constant ulong *page_tables,
                                                              constant PloufAttentionParams &params, uint s) {
  return plouf_lane_buffer<const PloufKvPage>(page_tables, params.first_sequence + s);
}

// Whether a sequence's row bound, staging and pages, and the layer the
// dispatch's pages hold, are within the kernels' bounds, as the host checks
// them (ops::PagedAttention): the store's contract, and with its split count
// the page loop's.
inline bool plouf_attention_rows_valid(constant PloufAttentionParams &params, constant PloufAttentionSequence &s) {
  return s.row_bound > 0 && s.row_bound <= PLOUF_PREFILL_TOKEN_BUDGET && s.chunk_stride >= s.row_bound &&
         s.chunk_stride <= PLOUF_PREFILL_TOKEN_BUDGET && s.chunk_stride % PLOUF_TARGET_KV_BLOCK_TOKENS == 0 &&
         ulong(s.committed_tokens) + s.row_bound <= ulong(PLOUF_MAXIMUM_PHYSICAL_KV_TOKENS) &&
         s.page_table_entries >= (s.committed_tokens + s.row_bound + PloufKvPageTokens - 1) / PloufKvPageTokens &&
         params.kv.extent_pages > 0;
}

// Dispatch sequence s's rows of the command (ops::AttentionRows): its first
// packed row and its rows, from its layout entry's row layout_row on. An
// entry past the sequence's row bound or the command's rows holds none.
struct PloufAttentionRows {
  uint first;
  uint rows;
};

inline PloufAttentionRows plouf_attention_rows(device const PloufLaneRows *layout,
                                                 constant PloufAttentionParams &params, uint s) {
  const PloufLaneRows entry = layout[params.first_sequence + s];
  constant PloufAttentionSequence &sequence = params.sequence[s];
  const uint rows = entry.rows - min(entry.rows, sequence.layout_row);
  if (rows > sequence.row_bound || ulong(entry.first) + entry.rows > params.rows)
    return {0, 0};
  return {entry.first + sequence.layout_row, rows};
}

// Where a reduce writes row `row` of dispatch sequence s (counted from its
// rows' first, PloufAttentionRows): its packed row, the output row it
// writes, its packed row or, with last_rows (PloufAttentionParams), its
// sequence's place among the command's for the sequence's last row alone,
// and whether it writes: a row the sequence holds, and with last_rows its
// last.
struct PloufAttentionOutput {
  ulong packed;
  ulong output;
  bool writes;
};

inline PloufAttentionOutput plouf_attention_output(constant PloufAttentionParams &params, uint s,
                                                     PloufAttentionRows rows, uint row) {
  const ulong packed = ulong(rows.first) + row;
  return {packed, params.last_rows ? ulong(params.first_sequence) + s : packed,
          row < rows.rows && (!params.last_rows || row + 1 == rows.rows)};
}
