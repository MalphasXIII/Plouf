// For measurements alone (decode-profile's PLOUF_TRELLIS_LAB): gguf_matrix_trellis_a_m16 with parts of its work taken
// out, on the same bindings and grids. Mode 0 is the kernel itself; 1 decodes and multiplies nothing; 2 loads the words
// and decodes nothing; 3 multiplies words taken as they are; 4 drops the fold's barriers (its values are wrong); 5
// walks no unit; 6 multiplies eight rows, not sixteen. Cached, every strip's words come from the same 1.5 MiB.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/row_walk.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/trellis_tile.h"

namespace trellis_lab {

// The words trellis_bytes loads for (row, quad), folded together and not decoded.
template <class Tile> inline uint4 lab_words(Tile tile, uint code, uint row, uint quad) {
  const uint step = 4 * row + quad, words = trellis_ring_words(code), last = (step + 1) * (words / 2) - 1, word = last / 32;
  uint4 v = tile[word] ^ tile[word ? word - 1 : words - 1];
  const auto fine = tile + words;
  if (code == TrellisT5) {
    const uint slot = step % 8;
    const auto group = fine + 3 * (step / 8);
    v ^= slot < 6 ? group[slot / 2] : slot == 6 ? group[0] ^ group[1] : group[1] ^ group[2];
  } else if (code == TrellisT6) v ^= fine[step / 2];
  else if (code > TrellisT3) v ^= fine[row];
  return v;
}

template <int Mode, class Fold>
inline void lab_strip(device const bfloat *x, uint input_size, device const uint *strip, uint code, uint u_begin,
                      uint u_end, uint stride, ushort lane, Fold fold) {
  constexpr ushort kUnit = 64, kColumns = 16, kRows = Mode == 6 ? 8 : 16;
  constexpr auto descriptor = matmul2d_descriptor(kRows, kColumns, kUnit, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  device bfloat *rows = const_cast<device bfloat *>(x);
  const array<int, 2> strides{1, int(input_size)};
  const auto unit_rows = [&](uint input) __attribute__((always_inline)) {
    return tensor(rows + input, extents<int, kUnit, kRows>(), strides);
  };
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice = unit_rows(0);
  auto sums = op.template get_destination_cooperative_tensor<decltype(slice), decltype(right), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
  const uint words = trellis_words(code);
  const half centre = trellis_staged_centre(code);
  half4 kept = 0.0h;
  uint4 seen = 0;
  if (Mode == 5) u_end = u_begin;
  for (uint u = u_begin; u < u_end; u += stride) {
    const auto unit = reinterpret_cast<device const uint4 *>(strip + ulong(u) * 4 * words);
    const ushort2 coord = MatmulLaneQuads::at(lane);
    const ushort quad = coord.x / 4;
#pragma unroll
    for (ushort j = 0; j < 2; ++j) {
      if constexpr (Mode == 2) seen ^= lab_words(unit, code, coord.y + 8 * j, quad);
      else {
        uint4 bytes;
        if constexpr (Mode == 3) bytes = lab_words(unit, code, coord.y + 8 * j, quad) & 0x3fffu;
        else bytes = trellis_bytes(unit, code, coord.y + 8 * j, quad);
#pragma unroll
        for (ushort t = 0; t < 4; ++t) {
          half4 values;
          if constexpr (Mode == 3) values = half4(as_type<half2>(bytes[t]), as_type<half2>(bytes[t]));
          else values = trellis_half4(bytes[t], centre);
          if constexpr (Mode == 1) kept += values;
          else
#pragma unroll
            for (ushort i = 0; i < 4; ++i) right[4 * (2 * t + j) + i] = values[i];
        }
      }
    }
    if constexpr (Mode != 1 && Mode != 2) {
      auto a = unit_rows(u * kUnit);
      op.run(a, right, sums);
    }
  }
  if constexpr (Mode == 1) sums[0] = float(kept.x + kept.y + kept.z + kept.w);
  if constexpr (Mode == 2) sums[0] = float((seen.x ^ seen.y ^ seen.z ^ seen.w) & 0xffu);
  fold(ushort(0), [&](auto write) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
      if (!sums.is_valid_element(e)) continue;
      const auto index = sums.get_multidimensional_index(e);
      write(uint(index[1]), uint(index[0]), float(sums[e]));
    }
  });
}

template <bool Staged> struct TrellisShared {
  float parts[trellis_tile_parts(Staged)][GGUF_FRAGMENT_ROWS][TRELLIS_OUTPUT_BLOCK];
  alignas(half4) half stage[Staged ? TRELLIS_TILE_STRIPS : 1][Staged ? 16 * 64 : 1];
  uint arrival;
};
static_assert(alignof(TrellisShared<true>) % alignof(half4) == 0 &&
                  __builtin_offsetof(TrellisShared<true>, stage) % alignof(half4) == 0,
              "the lanes store half4 into the stage");

template <ushort Rows, class Out, bool Residual, bool Staged, int Mode, bool Cached>
inline void lab_project(device const bfloat *input, device const uint *tiles, device const uint *signs,
                            device const float *scales, device const bfloat *residual, device Out *output,
                            device coherent(device) float *partials, device atomic_uint *counters,
                            constant GgufTrellisParams &p, uint segment, uint block, uint split, uint sg, uint lane,
                            threadgroup TrellisShared<Staged> &shared) {
  constexpr uint kParts = trellis_tile_parts(Staged), kThreads = trellis_tile_threads(Staged),
                 kSimdgroups = kThreads / 32;
  const uint tid = sg * 32 + lane, K = p.input_size, units = K / 64;
  const uint live = min(p.rows, uint(Rows));
  const uint strip = sg % TRELLIS_TILE_STRIPS, part = sg / TRELLIS_TILE_STRIPS;
  const uint begin = split * units / p.splits, end = (split + 1) * units / p.splits;
  const uint local0 = block * TRELLIS_OUTPUT_BLOCK, block0 = p.offset[segment] + local0, tensor_code = p.code[segment];
  device const float *sums =
      reinterpret_cast<device const float *>(reinterpret_cast<device const uchar *>(input) + p.sums_offset);
  device const uint *output_signs = signs + K / 32;
  const uint blocks = K / p.block;
  const auto correction = [&](uint row) { return trellis_correction(tensor_code, sums + ulong(row) * blocks, blocks); };
  const auto partial = [&](uint s, uint row, uint column) { return (ulong(s) * p.rows + row) * p.out_stride + column; };
  trellis_codes()(tensor_code, [&](uint code) {
    const uint strip_words = K / 16 * trellis_words(code);
    // An fp32 destination's rows carry their low parts (trellis_rotate_block Split).
    const uint index = local0 / 16 + strip, held = max(1u, 1572864u / (strip_words * 4) / 8 * 8);
    lab_strip<Mode>(input, K, tiles + ulong(Cached ? index % held : index) * strip_words, code, begin + part, end, kParts,
        ushort(lane),
        [&](ushort fi, auto elements) __attribute__((always_inline)) {
          const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                     rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
          if (Mode != 4) threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < rows) shared.parts[part][row][strip * 16 + column] = v;
          });
          if (Mode != 4) threadgroup_barrier(mem_flags::mem_threadgroup);
          if (p.splits == 1) {
            for (uint r = sg; r < rows; r += kSimdgroups) {
              float4 v;
#pragma unroll
              for (uint j = 0; j < 4; ++j) {
                const uint c = j * 32 + lane;
                float total = 0.0f;
                for (uint q = 0; q < kParts; ++q) total += shared.parts[q][r][c];
                v[j] = total;
              }
              const uint row = first + r;
              trellis_store_row<Out, Residual>(v, correction(row), scales, output_signs, local0, residual, output,
                                               ulong(row) * p.out_stride + block0, lane);
            }
          } else {
            for (uint i = tid; i < rows * TRELLIS_OUTPUT_BLOCK; i += kThreads) {
              const uint r = i / TRELLIS_OUTPUT_BLOCK, c = i % TRELLIS_OUTPUT_BLOCK;
              float total = 0.0f;
              for (uint q = 0; q < kParts; ++q) total += shared.parts[q][r][c];
              partials[partial(split, first + r, block0 + c)] = total;
            }
          }
        });
  });
  if (p.splits == 1) return;
  // One counter per output block, which every partition reaches.
  device atomic_uint *counter = counters + block0 / TRELLIS_OUTPUT_BLOCK;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
  for (uint row = sg; row < live; row += kSimdgroups) {
    float4 v;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      float total = 0.0f;
      for (uint s = 0; s < p.splits; ++s) total += partials[partial(s, row, block0 + j * 32 + lane)];
      v[j] = total;
    }
    trellis_store_row<Out, Residual>(v, correction(row), scales, output_signs, local0, residual, output,
                                     ulong(row) * p.out_stride + block0, lane);
  }
  split_release(counter, tid);
}

} // namespace trellis_lab

#define LAB(Name, Mode, Cached)                                                                                \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   device const bfloat *residual [[buffer(11)]], device coherent(device) float *partials [[buffer(12)]], \
                   device atomic_uint *counters [[buffer(13)]], constant GgufTrellisParams &p [[buffer(14)]],  \
                   uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
                   uint lane [[thread_index_in_simdgroup]]) {                                                  \
    threadgroup trellis_lab::TrellisShared<false> shared;                                                      \
    GGUF_SEGMENT_OF(group.x, p.cols, TRELLIS_OUTPUT_BLOCK);                                                    \
    trellis_lab::lab_project<16, bfloat, false, false, Mode, Cached>(                                          \
        input, reinterpret_cast<device const uint *>(w0), reinterpret_cast<device const uint *>(w1),          \
        reinterpret_cast<device const float *>(meta), residual, output, partials, counters, p, s, local, group.y, \
        sg, lane, shared);                                                                                     \
  }
LAB(trellis_lab_0, 0, false)
LAB(trellis_lab_cached_0, 0, true)
LAB(trellis_lab_1, 1, false)
LAB(trellis_lab_cached_1, 1, true)
LAB(trellis_lab_2, 2, false)
LAB(trellis_lab_cached_2, 2, true)
LAB(trellis_lab_3, 3, false)
LAB(trellis_lab_cached_3, 3, true)
LAB(trellis_lab_4, 4, false)
LAB(trellis_lab_cached_4, 4, true)
LAB(trellis_lab_5, 5, false)
LAB(trellis_lab_cached_5, 5, true)
LAB(trellis_lab_6, 6, false)
LAB(trellis_lab_cached_6, 6, true)

// Reads the threadgroups' 64 KiB of `x` and keeps nothing: the pure read the variants are held against.
kernel void trellis_lab_touch(device const uint4 *x [[buffer(0)]], device uint *sink [[buffer(1)]],
                              uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
  uint4 s = 0;
  device const uint4 *p = x + ulong(g) * 4096 + i;
  for (uint k = 0; k < 4096; k += 1024) s ^= p[k] ^ p[k + 256] ^ p[k + 512] ^ p[k + 768];
  if ((s.x ^ s.y ^ s.z ^ s.w) == 0x9E3779B9u) sink[1] = s.x;
}
