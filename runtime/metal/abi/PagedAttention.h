#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"

// One full-attention layer's paged KV. Every current row is written directly
// into a page slot before attention, and every row reads its visible history
// from the same paged representation. A decode step's rows sit at the slots
// of their rows of the lane's block; acceptance moves the accepted path's rows
// to the slots of their depths (PloufKvPathCommitParams), nothing for a
// chain's, and advances committed_tokens; the next command overwrites the
// slots past them.
// Page tables hold one PloufKvPage per logical page, and kv places the layer
// in the pool's extents; the host sets it for each layer it encodes.

// The parts a dense paged-attention tile of a GQA group of `group` query heads
// per KV head runs in (kernels/common/paged_attention_tile.h
// plouf_attention_tile_part): the fewest that divide its eight rows and leave
// each at most 64 fused rows, the 256-thread tile's. A group of up to eight
// is one part, and one of up to sixteen, the largest a dense tile is compiled
// for (kernels/shared/paged_attention.metal), two: PLOUF_ATTENTION_DENSE_PARTS.
// Two 64-row parts of a group of sixteen run long prefill and verify 20-40%
// faster than one 128-row tile of 512 threads: both parts read the same pages,
// the second mostly from cache, and the smaller threadgroups keep more of the
// GPU busy. More parts are slower again at long histories.
static_assert(PLOUF_ATTENTION_TILE_ROWS == 8, "a tile's parts divide its eight rows");
#define PLOUF_ATTENTION_TILE_PARTS(group) ((group) <= 8u ? 1u : 2u)

// The geometries the dense split and reduce kernels are compiled for, a
// decode step's and a prompt chunk's (kernels/shared/paged_attention.metal,
// kernels/prefill/chunk_attention.metal), as X(suffix, KV heads, group, head
// dimension, window, output): the suffix ends the names of its kernels; a
// row reads only the `window` keys before it where that is nonzero
// (ops::PagedAttention's compiled geometries hold the last two as one, of a
// window); and its reduce multiplies each query head's rows by the head's
// output gate, which a projection row holds after the head's queries, GATED,
// or after every query head's queries, in the heads' order,
// GATES_AFTER_QUERIES (Muse Glimmer's), or adds the layer's learned sink of
// each query head, SINKS, a reduce whose name then ends in _sinks.
#define PLOUF_ATTENTION_DENSE_GEOMETRIES(X)               \
  X(, 4, 6, 256, 0, GATED)                                 \
  X(_kv2_g8, 2, 8, 256, 0, GATED)                          \
  X(_kv2_g16, 2, 16, 256, 0, GATED)                        \
  X(_kv4_g8_d128, 4, 8, 128, 0, SINKS)                     \
  X(_kv4_g8_d128_w512, 4, 8, 128, 512, SINKS)              \
  X(_kv2_g16_d128, 2, 16, 128, 0, GATES_AFTER_QUERIES)     \
  X(_kv2_g16_d128_w2047, 2, 16, 128, 2047, GATES_AFTER_QUERIES)

// A prompt chunk's attention over every page of its history
// (kernels/common/chunk_attention_tile.h): a sequence's fused rows, a row of
// each query head of a KV head's group after another, run in parts of
// PLOUF_ATTENTION_CHUNK_PART_ROWS, a threadgroup of the split each, wherever
// its rows' bounds fall, so that one shape, which the accelerator's products
// set, serves every geometry and only a sequence's last part holds fewer.
#define PLOUF_ATTENTION_CHUNK_PART_ROWS 32u
#define PLOUF_ATTENTION_CHUNK_PARTS(rows, group) \
  (((rows) * (group) + PLOUF_ATTENTION_CHUNK_PART_ROWS - 1u) / PLOUF_ATTENTION_CHUNK_PART_ROWS)

// Sparse attention (kernels/shared/sparse_attention.metal,
// ops::AttentionBlocks): a query row attends only to the blocks of
// PLOUF_ATTENTION_BLOCK_TOKENS tokens its block mask names, within its causal
// history; the mask is per row a bitmap over the history's blocks, block b at
// bit b % 32 of word b / 32. A sparse split runs each tile in
// PLOUF_SPARSE_PARTS parts, a threadgroup each over its own
// PLOUF_ATTENTION_LIST_ROWS rows' block list: in ascending order each block
// of the part's history that some row of it attends, as
// block << PLOUF_ATTENTION_BLOCK_ROW_BITS | a bit per row of the part that
// attends it, in lists of block_stride entries with their counts apart. A
// sequence's tile t's part p reads list block_list + t * PLOUF_SPARSE_PARTS
// + p; without a stride a tile attends to every block of its history. A list
// of a whole tile's rows held, on prompt text, 2.4-2.9x the blocks of one
// row's, most of what its tile computed masked away (Qwen3.8-Flash-Next's
// sparse prefill split ran 41-44% faster on lists of half a tile's rows, an
// 80-core M3 Ultra at 32K-128K tokens); each part's rows' sums are those of
// their tile, and the smaller threadgroup memory and accumulator keep more
// parts resident.
#define PLOUF_ATTENTION_BLOCK_TOKENS 4u
#define PLOUF_SPARSE_PARTS 2u
#define PLOUF_ATTENTION_LIST_ROWS (PLOUF_ATTENTION_TILE_ROWS / PLOUF_SPARSE_PARTS)
static_assert(PLOUF_ATTENTION_TILE_ROWS % PLOUF_SPARSE_PARTS == 0, "a sparse tile's parts are whole rows");
#define PLOUF_ATTENTION_BLOCK_ROW_BITS PLOUF_ATTENTION_TILE_ROWS
// A sparse split takes at least PLOUF_SPARSE_SPLIT_BLOCKS entries of its
// part's list, and a list spreads over at least PLOUF_SPARSE_MINIMUM_SPLITS
// splits while it gives each a partition unit, so that a lane's split count
// follows its own list, not its history, up to the splits its dispatch
// takes (ops::PagedAttention::plan).
#define PLOUF_SPARSE_PARTITION_BLOCKS 8u
#define PLOUF_SPARSE_SPLIT_BLOCKS 48u
#define PLOUF_SPARSE_MINIMUM_SPLITS 32u

static_assert(PLOUF_MAXIMUM_PHYSICAL_KV_TOKENS / PLOUF_ATTENTION_BLOCK_TOKENS <
                  1u << (32 - PLOUF_ATTENTION_BLOCK_ROW_BITS),
              "A list entry's bits above its rows' hold any block");

// A list's blocks may sit outside the tile's page table (ops::AttentionBlocks
// locations, the blocks a spilled request's hot block cache holds), which the
// located split reads: a location per entry, in an array of the lists'
// shape, names a page of the locations' own page table (location >>
// PLOUF_ATTENTION_LOCATION_BLOCK_BITS) and the block's place in it (the low
// bits), or is PLOUF_ATTENTION_PAGED for a block whose page the page table
// holds, at its own place. The locations' pages hold the layer where the
// dispatch's `kv` places it, as the pool's do.
#define PLOUF_ATTENTION_PAGED 0xffffffffu
#define PLOUF_ATTENTION_LOCATION_BLOCK_BITS 3u

static_assert(PLOUF_TARGET_KV_BLOCK_TOKENS / PLOUF_ATTENTION_BLOCK_TOKENS ==
                  1u << PLOUF_ATTENTION_LOCATION_BLOCK_BITS,
              "A location's low bits hold a block's place in its page");

// A command's rows (ops::AttentionRows): `rows` packed rows, sequence s's
// rows entry s of the command's layout (PloufLaneRows: its first row and its
// rows), which a prompt's host writes and a decode step's selector writes on
// the device. Every attention kernel reads a sequence's rows there, and an
// entry past its sequence's row bound or the command's rows holds none, so
// that its sequence runs nothing, as the host checks a layout it writes.

// The block lists of up to PLOUF_MAXIMUM_BATCH_WIDTH sequences of a
// command's `rows` rows, a list per PLOUF_ATTENTION_LIST_ROWS rows (a
// tile's part): sequence s's rows, entry `sequence` of the command's layout,
// at most row_bound of them, whose block masks are the masks' rows of its
// packed rows, `mask_words` words each, the first at position
// `first_position`, its last list holding the rest; the entries of its list
// i, its rows from i * PLOUF_ATTENTION_LIST_ROWS, go to list `list` + i,
// `stride` entries each, and every list of its bound's tiles past its rows
// lists nothing. A threadgroup of PLOUF_ATTENTION_BLOCK_LIST_THREADS
// threads makes one list.
#define PLOUF_ATTENTION_BLOCK_LIST_THREADS 256u
struct PloufAttentionBlockListSequence {
  uint32_t sequence;
  uint32_t row_bound;
  uint32_t first_position;
  uint32_t list;
};

struct PloufAttentionBlockListParams {
  uint32_t mask_words;
  uint32_t stride;
  uint32_t sequences;
  uint32_t rows;
  PloufAttentionBlockListSequence sequence[PLOUF_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(PloufAttentionBlockListParams) == 16 + 16 * PLOUF_MAXIMUM_BATCH_WIDTH,
              "Block list parameters are the same size on both sides");

// One sequence of an attention layer's dispatches (ops::PagedAttention): at
// most row_bound rows, at positions from committed_tokens, its entry of the
// command's layout from row layout_row of it on (0, or the first row of its
// last tile, ops::PagedAttention::lastTiles); staged from row stage_row on of
// each staging, a KV head's rows chunk_stride apart (queries and attention
// rows [KV head][row][query head in group][dimension], keys [KV head][row]
// [dimension], values [KV head][dimension][row]), and reading its history
// through its page table, page_table_entries long. Its bound's tiles of
// PLOUF_ATTENTION_TILE_ROWS rows are the dispatch's from first_tile on, and
// a tile past its rows writes nothing; each splits its pages into
// split_count balanced runs, whose partials take the slots from first_slot
// (in a tile's parts) on, but for a dense one's, which its dispatch's
// PloufAttentionSplits say; and a sparse one, tile t of the sequence, attends
// through the lists from block_list + t * PLOUF_SPARSE_PARTS on, a part's
// each, of block_stride entries. Split and reduce use the same count and
// partition rule. The bound sizes everything the host lays out for a
// sequence (its staging, page table, tiles, partial slots and lists), so
// that rows the device chooses within it need nothing else.
struct PloufAttentionSequence {
  uint32_t committed_tokens;
  uint32_t row_bound;
  uint32_t layout_row;
  uint32_t stage_row;
  uint32_t chunk_stride;
  uint32_t page_table_entries;
  uint32_t split_count;
  uint32_t first_tile;
  uint32_t first_slot;
  uint32_t block_stride;
  uint32_t block_list;
};

static_assert(sizeof(PloufAttentionSequence) == 44,
              "Attention sequences are 44 bytes on both sides");

// A dispatch's most tiles: any one sequence's, whose rows are at most a
// prompt chunk's (ops::groupDispatches starts a dispatch before its tiles
// pass them).
#define PLOUF_ATTENTION_DISPATCH_TILES (PLOUF_PREFILL_TOKEN_BUDGET / PLOUF_ATTENTION_TILE_ROWS)

// The most tile splits a dense dispatch runs, as many as any one sequence's
// tiles take (ops::kAttentionSequenceSplits) and a decode step's lanes
// (ops::PagedAttention::stepSlots); the most parts of a dense tile, each a
// threadgroup of a split of its own; and so the most splits of parts.
#define PLOUF_ATTENTION_DISPATCH_SPLITS 256u
#define PLOUF_ATTENTION_DENSE_PARTS 2u
#define PLOUF_ATTENTION_LISTED_SPLITS (PLOUF_ATTENTION_DISPATCH_SPLITS * PLOUF_ATTENTION_DENSE_PARTS)

// The splits a dense dispatch runs, which its split and its reduce bind after
// their PloufAttentionParams. Place p of the list is split index[p] of part
// part[p] (its tiles' parts counted through) of the dispatch's sequence
// sequence[p], and `threadgroups` is the split's grid: every place's KV heads.
// The tiles of sequence s take split_count[s] splits each, whose partials lie
// from slot first_slot[s] on as a tile's do (plouf_attention_tile).
// A host lists its sequences' splits where it knows their rows (a prompt
// chunk's, ops::listSplits) and those of a lane alone in its step, and binds
// them inline. A decode step's several lanes hold the rows its selector gives
// them on the device, so the device lists theirs, once a step for every layer
// (kernels/shared/attention_splits.metal): the splits of the parts that hold
// rows and no others, as many of each as take the least time over them.
// Places run every part's first split, then the second of every part that
// takes two, and so on.
// A grid of every tile by the most splits of any launched threadgroups that
// read nothing, for lanes of shorter histories and for tiles past a lane's
// rows, and they took their places on the GPU all the same. Without those of
// shorter histories ten steps of 2 to 24 lanes after 512 to 65,536 tokens each,
// of the 27B and the 35B, took 10-76% less time on a 32-core M5 Max and 2-61%
// less on a 12-core M6. Planned as if every tile held rows, 36 steps of 2 to 24
// lanes of 1 to 16 rows at a cap of 16 took up to 50% longer on the M5 Max than
// at each lane's own splits; by the tiles that hold them, 6-42% less.
// The split counts are words for the kernels' sake: as bytes, whose range the
// compiler knows, they took the 35B's tiles of four lanes 1% longer on a
// 10-core M4 (plouf_attention_split_index).
struct PloufAttentionSplits {
  uint32_t threadgroups[3];
  uint32_t first_slot[PLOUF_MAXIMUM_BATCH_WIDTH];
  uint32_t split_count[PLOUF_MAXIMUM_BATCH_WIDTH];
  uint16_t part[PLOUF_ATTENTION_LISTED_SPLITS];
  uint8_t sequence[PLOUF_ATTENTION_LISTED_SPLITS];
  uint8_t index[PLOUF_ATTENTION_LISTED_SPLITS];
};

static_assert(PLOUF_MAXIMUM_BATCH_WIDTH <= 256 && PLOUF_ATTENTION_MAXIMUM_SPLITS <= 256 &&
                  PLOUF_ATTENTION_DISPATCH_TILES * PLOUF_ATTENTION_DENSE_PARTS <= 65536,
              "a place's sequence and split are bytes, and its part two");
static_assert(sizeof(PloufAttentionSplits) ==
                  12 + 8 * PLOUF_MAXIMUM_BATCH_WIDTH + 4 * PLOUF_ATTENTION_LISTED_SPLITS,
              "Attention splits are the same size on both sides");

// What a decode step's splits are picked by on the device
// (kernels/shared/attention_splits.metal, ops::PagedAttention::addStepSplits):
// the dense tile's costs on the GPU (ops::DecodeTileCosts), its `cores` and
// the `resident` threadgroups of the tile they keep at once; the step's
// `lanes` of at most `lane_cap` rows each, their command's `rows` at most, and
// the `slots` tile splits its workspace holds; the KV heads and parts of a
// tile; and lane l's pages and the splits its tiles take at most.
struct PloufAttentionTileCosts {
  uint32_t cores;
  uint32_t resident;
  uint32_t split_ns;
  uint32_t page_ns;
  uint32_t core_page_ns;
  uint32_t queue_pages;
};

struct PloufAttentionStepParams {
  PloufAttentionTileCosts tile;
  uint32_t lanes;
  uint32_t lane_cap;
  uint32_t rows;
  uint32_t slots;
  uint32_t kv_heads;
  uint32_t parts;
  uint32_t pages[PLOUF_MAXIMUM_BATCH_WIDTH];
  uint8_t most_splits[PLOUF_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(PloufAttentionStepParams) == 48 + 5 * PLOUF_MAXIMUM_BATCH_WIDTH,
              "Attention step parameters are the same size on both sides");

// A dispatch's sequences of a command of `rows` packed rows, in tile order,
// the command's from first_sequence on (its sequence s is entry
// first_sequence + s of the command's layout and of its page tables, a lane
// table after the parameters, kernels/common/attention_sequence.h): `tiles`,
// their tiles' sum, sizes the reduce grid and a sparse split's, whose tile t
// is sequence tile_sequence[t]'s, and the per-row kernels (q/k projection,
// store, gate) take a grid of (head or element group, row in sequence,
// sequence), each threadgroup reading its sequence's layout entry once. A
// threadgroup of a row past its sequence's rows returns. Their pages hold the
// layer where `kv` places it in their extents, the same for every sequence of
// a dispatch, which the GPU reads once for the whole dispatch: with a
// placement per sequence, the prompt tiles of two KV heads ran up to 7%
// slower (M5 Max).
// With `trees` nonzero each sequence is a decode lane's block of rows from
// its anchor, at committed_tokens, a tree (metal/abi/VerifyTree.h) whose
// row r's place is the tree rows' entry of its packed row: its K/V sit at the
// slot of its row, as a chain's, and its position is the anchor's plus its
// depth, so it attends the history of that position's window and, of the
// block's rows, its ancestors and itself; a tree's tiles read their pages
// from the anchor's window. Without, rows attend causally.
// The reduce writes each row as the out-projection's input row: with
// `last_rows` nonzero one row a sequence, its last (ops::AttentionOutput::
// Last), the command's sequence first_sequence + s's as output row
// first_sequence + s; without, every row as its packed row.
struct PloufAttentionParams {
  uint32_t sequences;
  uint32_t first_sequence;
  uint32_t rows;
  uint32_t tiles;
  uint32_t trees;
  uint32_t last_rows;
  PloufKvLayer kv;
  PloufAttentionSequence sequence[PLOUF_MAXIMUM_BATCH_WIDTH];
  uint8_t tile_sequence[PLOUF_ATTENTION_DISPATCH_TILES];
};

static_assert(PLOUF_MAXIMUM_BATCH_WIDTH <= 256, "a tile's sequence is a byte");
static_assert(sizeof(PloufAttentionParams) ==
                  32 + 44 * PLOUF_MAXIMUM_BATCH_WIDTH + PLOUF_ATTENTION_DISPATCH_TILES,
              "Attention parameters are the same size on both sides");

// A prompt chunk's dispatches (PLOUF_ATTENTION_CHUNK_PARTS): `attention`,
// whose `tiles` counts the dispatch's places, below, which no kernel reads.
// The split's grid is one-dimensional. A sequence has a threadgroup of every
// KV head for each of its places, its parts times its splits, from place
// first_tile on, where the sequence before it ends: the first splits of its
// parts of a KV head, then of the next head's, then every head's second
// splits, and so on (plouf_attention_chunk_phase). So the grid
// holds no threadgroup that reads nothing: the GPU gives a dispatch's
// threadgroups to its cores partly by their place, and empty ones among them
// left cores idle (with a sequence's places rounded up to eight, 16 sequences
// of 5 rows of the 35B's after 8K tokens took a 32-core M5 Max 1.12 ms against
// 0.49). place_sequence names the sequence of every place, or of every 1 <<
// entry_shift where the dispatch holds more than
// PLOUF_ATTENTION_CHUNK_ENTRIES, whose sequences then begin at an entry's
// first place each. A sequence of one split writes its output rows itself; the
// others' splits leave partials, which a reduce of its own combines for each
// sequence, `sequence` of the dispatch. first_slot counts the INT8 query codes
// of a part, which take a quarter of its partials' bytes: all a part that
// writes its rows takes of the workspace. It is a multiple of
// PLOUF_ATTENTION_CHUNK_CODE_SLOTS, a slot of partials.
// A sequence of one split may read its history in passes, passes[s] of them, 1
// for all of it at once, a dispatch of the split each, `pass` of them: pass p
// reads the pages from p * pass_pages on, pass_pages of them or, its last,
// every one left. A part leaves its state in its partials' slot for the next
// pass, and its rows with the pass that reads their last pages.
#define PLOUF_ATTENTION_CHUNK_ENTRIES 896u
#define PLOUF_ATTENTION_CHUNK_CODE_SLOTS 4u
// Through block lists (kernels/common/sparse_chunk_tile.h) a part is the rows of
// one list, part i those of the sequence's list block_list + i. It scores no
// INT8 queries, so first_slot counts its partials, of which one split leaves
// none; it reads its history in one pass; and its splits share its list out in
// whole steps of this many blocks, four a simdgroup.
#define PLOUF_ATTENTION_CHUNK_LIST_STEP 32u
struct PloufAttentionChunkParams {
  PloufAttentionParams attention;
  uint32_t sequence;
  uint32_t entry_shift;
  uint32_t pass;
  uint32_t pass_pages;
  uint8_t passes[PLOUF_MAXIMUM_BATCH_WIDTH];
  uint8_t place_sequence[PLOUF_ATTENTION_CHUNK_ENTRIES];
};

static_assert(sizeof(PloufAttentionChunkParams) == sizeof(PloufAttentionParams) + 16 + PLOUF_MAXIMUM_BATCH_WIDTH +
                                                        PLOUF_ATTENTION_CHUNK_ENTRIES,
              "Chunk attention parameters are the same size on both sides");
static_assert(sizeof(PloufAttentionChunkParams) <= 4096, "a dispatch binds its parameters inline");

// The commit of each lane's accepted path after a decode step
// (ops::PagedAttention::addPathCommit): a step stores a lane's rows at the
// slots of their rows of its block, committed_tokens[lane] plus the row, so
// that siblings never collide, and the path's row at depth k then moves to
// the slot of its depth, committed_tokens[lane] plus k, in each of the
// pool's `regions` layer regions in extents of extent_pages pages.
struct PloufKvPathCommitParams {
  uint32_t extent_pages;
  uint32_t regions;
  uint32_t committed_tokens[PLOUF_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(PloufKvPathCommitParams) == 8 + 4 * PLOUF_MAXIMUM_BATCH_WIDTH,
              "Path commit parameters are the same size on both sides");

// A prefill whose history has pages that hold only their index reads one
// layer's history staged (kernels/shared/kv_stage.metal, ops::PagedAttention::
// addStageLayer): pages of the pool's layer from first_page on, a threadgroup
// each, reached through a page table, copied to the same pages of a staging
// table, whose storage holds that one layer; a pool entry that is
// PLOUF_KV_PAGE_ABSENT is left to the reads that fill it. data_bytes and
// scale_bytes are a page's bytes of one tensor of the layer (zero scale bytes
// for BF16).
struct PloufKvStageParams {
  PloufKvLayer pool;
  PloufKvLayer staged;
  uint32_t first_page;
  uint32_t data_bytes;
  uint32_t scale_bytes;
};

static_assert(sizeof(PloufKvStageParams) == 28,
              "KV stage parameters are 28 bytes on both sides");
