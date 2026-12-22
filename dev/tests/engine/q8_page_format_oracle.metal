#include <metal_stdlib>
#include "metal/abi/ExecutionGeometry.h"
using namespace metal;

// Native Metal oracle for the persistent Q8 page format. Production writes
// pages directly from its prefill and verify kernels and does not link these
// conversion or gather symbols.
constant uint PloufQ8PageTokens = PLOUF_TARGET_KV_BLOCK_TOKENS;
constant uint PloufQ8KVHeads = 4;
constant uint PloufQ8HeadDimension = 256;
constant uint PloufQ8ElementsPerLayerPage = 32768;
constant uint PloufQ8ScalesPerLayerPage = 128;

struct PloufQ8KVPageParams {
    uint source_page;
    uint destination_page;
    uint valid_tokens;
    uint reserved;
};

inline ulong plouf_q8_key_data_index(
    uint page, uint head, uint token, uint dimension)
{
    return ulong(page) * PloufQ8ElementsPerLayerPage +
        (ulong(head) * PloufQ8PageTokens + token) *
            PloufQ8HeadDimension + dimension;
}

inline ulong plouf_q8_key_scale_index(
    uint page, uint head, uint token)
{
    return ulong(page) * PloufQ8ScalesPerLayerPage +
        ulong(head) * PloufQ8PageTokens + token;
}

inline ulong plouf_q8_value_data_index(
    uint page, uint head, uint token, uint dimension)
{
    return ulong(page) * PloufQ8ElementsPerLayerPage +
        (ulong(head) * PloufQ8HeadDimension + dimension) *
            PloufQ8PageTokens + token;
}

inline ulong plouf_q8_value_scale_index(
    uint page, uint head, uint token)
{
    return ulong(page) * PloufQ8ScalesPerLayerPage +
        ulong(head) * PloufQ8PageTokens + token;
}

inline float plouf_q8_load_key(
    device const char *keys,
    device const float *scales,
    uint page, uint head, uint token, uint dimension)
{
    float scale = scales[plouf_q8_key_scale_index(page, head, token)];
    return float(keys[plouf_q8_key_data_index(
        page, head, token, dimension)]) * scale;
}

inline float plouf_q8_load_value(
    device const char *values,
    device const float *scales,
    uint page, uint head, uint token, uint dimension)
{
    float scale = scales[plouf_q8_value_scale_index(page, head, token)];
    return float(values[plouf_q8_value_data_index(
        page, head, token, dimension)]) * scale;
}

// Converts one BF16 cache page for one attention layer into per-token/head
// symmetric Q8. Dispatch 256 threadgroups of 256 threads: 128 K rows followed
// by 128 V rows. Each row has exactly one FP32 scale.
kernel void plouf_q8_quantize_kv_page(
    device const bfloat *source_keys [[buffer(0)]],
    device const bfloat *source_values [[buffer(1)]],
    device char *destination_keys [[buffer(2)]],
    device float *destination_key_scales [[buffer(3)]],
    device char *destination_values [[buffer(4)]],
    device float *destination_value_scales [[buffer(5)]],
    constant PloufQ8KVPageParams &params [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]])
{
    if (group >= 2 * PloufQ8ScalesPerLayerPage ||
        thread_index >= PloufQ8HeadDimension) {
        return;
    }
    bool value_group = group >= PloufQ8ScalesPerLayerPage;
    uint local_group = value_group
        ? group - PloufQ8ScalesPerLayerPage : group;
    uint token = local_group % PloufQ8PageTokens;
    uint head = local_group / PloufQ8PageTokens;
    uint dimension = thread_index;
    bool valid = token < min(params.valid_tokens, PloufQ8PageTokens);
    ulong source_index = value_group
        ? plouf_q8_value_data_index(
              params.source_page, head, token, dimension)
        : plouf_q8_key_data_index(
              params.source_page, head, token, dimension);
    ulong destination_index = value_group
        ? plouf_q8_value_data_index(
              params.destination_page, head, token, dimension)
        : plouf_q8_key_data_index(
              params.destination_page, head, token, dimension);
    ulong scale_index = value_group
        ? plouf_q8_value_scale_index(params.destination_page, head, token)
        : plouf_q8_key_scale_index(params.destination_page, head, token);

    float value = valid ? float(
        value_group ? source_values[source_index] : source_keys[source_index])
        : 0.0f;
    float local_maximum = simd_max(abs(value));
    threadgroup float maxima[8];
    if (simd_lane == 0) maxima[simd_group] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        for (uint offset = 4; offset != 0; offset >>= 1) {
            if (simd_lane < offset) {
                maxima[simd_lane] = max(
                    maxima[simd_lane], maxima[simd_lane + offset]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = maxima[0] == 0.0f ? 0.0f : maxima[0] / 127.0f;
    int quantized = valid && maxima[0] != 0.0f
        ? int(rint(value * 127.0f / maxima[0])) : 0;
    quantized = clamp(quantized, -127, 127);
    if (value_group) {
        destination_values[destination_index] = char(quantized);
        if (thread_index == 0) destination_value_scales[scale_index] = scale;
    } else {
        destination_keys[destination_index] = char(quantized);
        if (thread_index == 0) destination_key_scales[scale_index] = scale;
    }
}

// Native-oracle conversion back into BF16 physical layouts. This symbol is
// absent from the production metallib.
kernel void plouf_q8_dequantize_kv_page(
    device const char *source_keys [[buffer(0)]],
    device const float *source_key_scales [[buffer(1)]],
    device const char *source_values [[buffer(2)]],
    device const float *source_value_scales [[buffer(3)]],
    device bfloat *destination_keys [[buffer(4)]],
    device bfloat *destination_values [[buffer(5)]],
    constant PloufQ8KVPageParams &params [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= 2 * PloufQ8ElementsPerLayerPage) return;
    bool value = index >= PloufQ8ElementsPerLayerPage;
    uint local = value ? index - PloufQ8ElementsPerLayerPage : index;
    uint head;
    uint token;
    uint dimension;
    if (!value) {
        dimension = local % PloufQ8HeadDimension;
        uint row = local / PloufQ8HeadDimension;
        token = row % PloufQ8PageTokens;
        head = row / PloufQ8PageTokens;
        ulong destination = plouf_q8_key_data_index(
            params.destination_page, head, token, dimension);
        destination_keys[destination] = token < params.valid_tokens
            ? bfloat(plouf_q8_load_key(
                  source_keys, source_key_scales, params.source_page,
                  head, token, dimension)) : bfloat(0.0f);
    } else {
        token = local % PloufQ8PageTokens;
        uint column = local / PloufQ8PageTokens;
        dimension = column % PloufQ8HeadDimension;
        head = column / PloufQ8HeadDimension;
        ulong destination = plouf_q8_value_data_index(
            params.destination_page, head, token, dimension);
        destination_values[destination] = token < params.valid_tokens
            ? bfloat(plouf_q8_load_value(
                  source_values, source_value_scales, params.source_page,
                  head, token, dimension)) : bfloat(0.0f);
    }
}

// Native-oracle logical gather. This symbol is absent from production.
kernel void plouf_q8_gather_logical_kv_page(
    device const char *source_keys [[buffer(0)]],
    device const float *source_key_scales [[buffer(1)]],
    device const char *source_values [[buffer(2)]],
    device const float *source_value_scales [[buffer(3)]],
    device bfloat *logical_keys [[buffer(4)]],
    device bfloat *logical_values [[buffer(5)]],
    constant PloufQ8KVPageParams &params [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= PloufQ8ElementsPerLayerPage) return;
    uint dimension = index % PloufQ8HeadDimension;
    uint row = index / PloufQ8HeadDimension;
    uint head = row % PloufQ8KVHeads;
    uint token = row / PloufQ8KVHeads;
    bool valid = token < min(params.valid_tokens, PloufQ8PageTokens);
    logical_keys[index] = valid ? bfloat(plouf_q8_load_key(
        source_keys, source_key_scales, params.source_page,
        head, token, dimension)) : bfloat(0.0f);
    logical_values[index] = valid ? bfloat(plouf_q8_load_value(
        source_values, source_value_scales, params.source_page,
        head, token, dimension)) : bfloat(0.0f);
}
