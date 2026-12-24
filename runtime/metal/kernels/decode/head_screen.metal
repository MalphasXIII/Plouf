// Tete de vocabulaire en deux temps, voir metal/abi/HeadScreen.h.
#include "metal/abi/HeadScreen.h"
#include "metal/abi/VerifyTree.h"
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged.h"
#include <metal_stdlib>
using namespace metal;

inline uint screen_bin(float v) {
  return uint(clamp((v - float(PLOUF_SCREEN_LOWEST)) * float(PLOUF_SCREEN_STEPS), 0.0f, float(PLOUF_SCREEN_BINS - 1)));
}

// Un eclat du vocabulaire d'une ligne : histogramme des logits du crible.
kernel void head_screen_count(device const float *logits [[buffer(0)]], device atomic_uint *bins [[buffer(1)]],
                              device const half *bounds [[buffer(2)]], constant PloufScreenParams &p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint own[PLOUF_SCREEN_BINS];
  for (uint b = thread_index; b < PLOUF_SCREEN_BINS; b += 256) atomic_store_explicit(&own[b], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint first = group.x * (p.vocabulary / PLOUF_SCREEN_SHARDS), end = first + p.vocabulary / PLOUF_SCREEN_SHARDS;
  device const float *row = logits + ulong(group.y) * p.vocabulary;
  // Sous 0, ou presque tout le vocabulaire se trouve, rien n'est compte : le seuil n'y descend pas.
  for (uint t = first + thread_index; t < end; t += 256) {
    const float v = p.bounded ? row[t] + float(bounds[t]) : row[t];
    if (v > 0.0f) atomic_fetch_add_explicit(&own[screen_bin(v)], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = thread_index; b < PLOUF_SCREEN_BINS; b += 256) {
    const uint n = atomic_load_explicit(&own[b], memory_order_relaxed);
    if (n) atomic_fetch_add_explicit(&bins[group.y * PLOUF_SCREEN_BINS + b], n, memory_order_relaxed);
  }
}

// Le seuil d'une ligne : le plus bas bord de bac dont les logits au-dessus tiennent dans la capacite.
kernel void head_screen_threshold(device uint *bins [[buffer(0)]], device PloufScreenRow *rows [[buffer(1)]],
                                  device uint *grid [[buffer(2)]], constant PloufScreenParams &p [[buffer(3)]],
                                  uint row [[thread_position_in_grid]]) {
  // Les grilles du repli : la tete entiere, puis les masses et la recherche sur tout le vocabulaire.
  if (row == 0) {
    grid[0] = 0, grid[1] = p.rows, grid[2] = 1;
    grid[4] = grid[8] = 0, grid[5] = grid[6] = grid[9] = grid[10] = 1;
  }
  device uint *own = bins + row * PLOUF_SCREEN_BINS;
  uint total = 0, edge = PLOUF_SCREEN_BINS;
  for (uint b = PLOUF_SCREEN_BINS; b-- > 0;) {
    if (edge == b + 1 && total + own[b] <= p.capacity) total += own[b], edge = b;
    own[b] = 0;
  }
  rows[row].count = 0;
  rows[row].threshold = max(0.0f, float(edge) / float(PLOUF_SCREEN_STEPS) + float(PLOUF_SCREEN_LOWEST));
}

kernel void head_screen_gather(device const float *logits [[buffer(0)]], device PloufScreenRow *rows [[buffer(1)]],
                               device uint *ids [[buffer(2)]], device const half *bounds [[buffer(3)]],
                               constant PloufScreenParams &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint first = group.x * (p.vocabulary / PLOUF_SCREEN_SHARDS), end = first + p.vocabulary / PLOUF_SCREEN_SHARDS;
  device const float *row = logits + ulong(group.y) * p.vocabulary;
  const float threshold = rows[group.y].threshold;
  device atomic_uint *count = reinterpret_cast<device atomic_uint *>(&rows[group.y].count);
  for (uint t = first + simd_group * 32 + lane; t < first + (end - first + 255) / 256 * 256; t += 256) {
    const float v = t < end ? p.bounded ? row[t] + float(bounds[t]) : row[t] : -1.0f;
    const bool kept = v > 0.0f && v >= threshold;
    const uint n = simd_sum(uint(kept));
    if (!n) continue;
    const uint before = simd_prefix_exclusive_sum(uint(kept));
    uint at = 0;
    if (simd_is_first()) at = atomic_fetch_add_explicit(count, n, memory_order_relaxed);
    at = simd_broadcast_first(at) + before;
    if (kept && at < p.capacity) ids[group.y * PLOUF_SCREEN_MOST + at] = t;
  }
}

// La part d'un fil dans la valeur exacte d'un mot, sur la copie contigue de la tete a 6 bits.
inline float screen_exact(device uchar *own, device const bfloat *x, uint lane) {
  typedef FmtAffine<6, 2> F;
  float sum = 0.0f;
#pragma unroll
  for (uint k = 0; k < 2; ++k) {
    const uint g = 2 * lane + k;
    const QuantCoef coef = F::coef(F::loadMeta(own + 1536 + g / 2 * 4), ushort(g % 2));
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      half4 lo, hi;
      dequant_chunk<F>(F::loadChunk(own + g * 16, own + 1024 + g * 8, c), coef, (threadgroup half2 *)nullptr, lo, hi);
      const uint e = g * 32 + 4 * c;
      sum += dot(float4(lo), float4(x[e], x[e + 1], x[e + 2], x[e + 3])) +
             dot(float4(hi), float4(x[e + 16], x[e + 17], x[e + 18], x[e + 19]));
    }
  }
  return sum;
}

// La valeur exacte d'un candidat par groupe SIMD, sur la copie contigue de la tete a 6 bits.
kernel void head_screen_refine(device const bfloat *hidden [[buffer(0)]], device uchar *head [[buffer(1)]],
                               device const PloufScreenRow *rows [[buffer(2)]], device const uint *ids [[buffer(3)]],
                               device float *logits [[buffer(4)]], device float2 *values [[buffer(5)]],
                               constant uint *map [[buffer(6)]], constant PloufScreenParams &p [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint count = min(rows[group.y].count, p.capacity);
  device const bfloat *x = hidden + group.y * 2048;
  for (uint at = group.x * 32 + simd_group; at < min(count, (group.x + 1) * 32); at += 8) {
    const uint token = ids[group.y * PLOUF_SCREEN_MOST + at];
    float sum = screen_exact(head + ulong(p.mapped ? map[token] : token) * PLOUF_SCREEN_ROW_BYTES, x, lane);
    sum = simd_sum(sum);
    if (lane == 0) {
      device float &logit = logits[ulong(group.y) * p.vocabulary + token];
      values[group.y * PLOUF_SCREEN_MOST + at] = float2(sum, logit);
      logit = sum;
    }
  }
}

// Le controle : la top-ieme valeur exacte doit depasser le seuil du crible de `margin` ecarts types.
kernel void head_screen_check(device const float2 *values [[buffer(0)]], device PloufScreenRow *rows [[buffer(1)]],
                              device uint *grid [[buffer(2)]], device const PloufLaneRows *lane_rows [[buffer(3)]],
                              constant PloufScreenParams &p [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint own[PLOUF_SCREEN_BINS];
  threadgroup float3 sums[8];
  for (uint b = thread_index; b < PLOUF_SCREEN_BINS; b += 256) atomic_store_explicit(&own[b], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = min(rows[row].count, p.capacity);
  float3 sum = 0.0f;
  for (uint i = thread_index; i < count; i += 256) {
    const float2 v = values[row * PLOUF_SCREEN_MOST + i];
    atomic_fetch_add_explicit(&own[screen_bin(v.x)], 1, memory_order_relaxed);
    const float d = v.x - v.y;
    sum += float3(1.0f, d, d * d);
  }
  sums[simd_group] = float3(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index) return;
  float3 all = 0.0f;
  for (uint s = 0; s < 8; ++s) all += sums[s];
  uint above = 0, b = PLOUF_SCREEN_BINS;
  while (b > 0 && above < p.top) above += atomic_load_explicit(&own[--b], memory_order_relaxed);
  // Le bord bas du bac de la top-ieme valeur : une borne prudente.
  const float least = above >= p.top ? float(b) / float(PLOUF_SCREEN_STEPS) + float(PLOUF_SCREEN_LOWEST) : -INFINITY;
  const float mean = all.y / max(all.x, 1.0f), deviation = sqrt(max(all.z / max(all.x, 1.0f) - mean * mean, 0.0f));
  // Une place au-dela des lignes de la derniere file est vide : rien ne la lit.
  const bool present = !p.lanes || row < lane_rows[p.lanes - 1].first + lane_rows[p.lanes - 1].rows;
  const bool failed = present && !(least >= rows[row].threshold + (p.bounded ? 0.0f : p.margin * deviation));
  rows[row].least = least;
  rows[row].deviation = deviation;
  rows[row].failed = failed;
  rows[row].total += present;
  rows[row].failures += failed;
  if (failed) atomic_store_explicit(reinterpret_cast<device atomic_uint *>(grid), p.vocabulary / 64, memory_order_relaxed);
}

// Le repli : tous les logits exacts des seules lignes dont la marge est insuffisante. Sa grille est nulle sinon.
kernel void head_screen_full(device const bfloat *hidden [[buffer(0)]], device uchar *head [[buffer(1)]],
                             device const PloufScreenRow *rows [[buffer(2)]], device float *logits [[buffer(3)]],
                             constant PloufScreenParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                             uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (!rows[group.y].failed) return;
  for (uint token = group.x * 64 + simd_group; token < (group.x + 1) * 64; token += 8) {
    const float sum = simd_sum(screen_exact(head + ulong(token) * PLOUF_SCREEN_ROW_BYTES, hidden + group.y * 2048, lane));
    if (lane == 0) logits[ulong(group.y) * p.vocabulary + token] = sum;
  }
}
