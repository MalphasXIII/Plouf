#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// Kernels reach a KV page through its entry (abi/KvExtent.h): the GPU address
// of the extent that holds it, with the page's index in the low bits. Every
// kernel that touches KV pages forms the pointers to one KV head's slab of
// each of a page's tensors in one layer the same way, with
// PloufKvAddressing: plouf_kv_offset places the layer's regions in the
// extent, whose 64-bit offsets it adds to the extent's address, and the page
// index functions of kv_paging.h place the page and the head in each region.

inline uint plouf_kv_page_index(PloufKvPage page) {
  return uint(page) & PLOUF_KV_PAGE_INDEX_MASK;
}

inline device uchar *plouf_kv_extent(PloufKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// One page's bytes of keys (or values) and of their scales in one layer, and
// a (KV head, token)'s (kv_paging.h PloufKvFormat).
template <uint KVHeads, uint HeadDim, typename CacheElement> struct PloufKvPageBytes {
  static constexpr constant uint TokenData = plouf_kv_data_bytes<CacheElement, HeadDim>();
  static constexpr constant uint TokenScale = plouf_kv_scale_bytes<CacheElement, HeadDim>();
  static constexpr constant uint Data = KVHeads * PloufKvPageTokens * TokenData;
  static constexpr constant uint Scale = KVHeads * PloufKvPageTokens * TokenScale;
};

// One KV head's slab of each tensor of a page, its format's stored elements
// and scales; a format without scales has none.
template <typename CacheElement> struct PloufKvPageTensors {
  device typename PloufKvFormat<CacheElement>::Stored *keys;
  device typename PloufKvFormat<CacheElement>::Stored *values;
  device typename PloufKvFormat<CacheElement>::Scale *key_scales;
  device typename PloufKvFormat<CacheElement>::Scale *value_scales;
};

// A page's slabs, by bytes of the format's: a head's slab of a tensor starts
// at its page's bytes and the heads' before it, a slab holding the head's
// rows of every token of the page, its scales likewise.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct PloufKvAddressing {
  using Bytes = PloufKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = PloufKvFormat<CacheElement>;
  uint index_mask;
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  PloufKvAddressing(PloufKvLayer kv, uint kv_head)
      : index_mask(kv.extent_pages == 1 ? 0u : PLOUF_KV_PAGE_INDEX_MASK),
        layer_offset(kv.offset), head(kv_head),
        key_scales_offset(plouf_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                           0, PLOUF_KV_KEY_SCALES, 0)),
        values_offset(plouf_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                       0, PLOUF_KV_VALUES, 0)),
        value_scales_offset(plouf_kv_offset(kv.extent_pages, Bytes::Data,
                                             Bytes::Scale, 0,
                                             PLOUF_KV_VALUE_SCALES, 0)) {}

  // A format of one element a dimension (INT8, BF16) places its slabs by
  // the element index functions (kv_paging.h), whose elements are its bytes
  // a (KV head, token) over its element's; any other by those bytes.
  PloufKvPageTensors<CacheElement> page(PloufKvPage entry) const {
    using Stored = typename Format::Stored;
    using Scale = typename Format::Scale;
    // A single-page layout carries the page address itself, including its low bits.
    const uint index = uint(entry) & index_mask;
    device uchar *region = plouf_kv_extent(entry, index) + layer_offset;
    PloufKvPageTensors<CacheElement> tensors{};
    if constexpr (plouf_kv_element_per_dimension<CacheElement>()) {
      static_assert(Bytes::TokenData == HeadDim * sizeof(Stored) &&
                        (!Format::TokenScales || Bytes::TokenScale == sizeof(Scale)),
                    "an element a dimension and a scale a (KV head, token)");
      tensors.keys = reinterpret_cast<device Stored *>(region) + plouf_kv_key_index<KVHeads, HeadDim>(index, head, 0, 0);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset) +
                       plouf_kv_value_index<KVHeads, HeadDim>(index, head, 0, 0);
      if constexpr (Format::TokenScales) {
        const ulong scale_index = plouf_q8_scale_index<KVHeads>(index, head, 0);
        tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset) + scale_index;
        tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset) + scale_index;
      }
    } else {
      const ulong data = ulong(index) * Bytes::Data + ulong(head) * PloufKvPageTokens * Bytes::TokenData;
      const ulong scale = ulong(index) * Bytes::Scale + ulong(head) * PloufKvPageTokens * Bytes::TokenScale;
      tensors.keys = reinterpret_cast<device Stored *>(region + data);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset + data);
      tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset + scale);
      tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset + scale);
    }
    return tensors;
  }
};
