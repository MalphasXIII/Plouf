#pragma once

#include <cstdint>
#include <cstdlib>

namespace plouf::ops {

// The fused decode dispatches, a sum of their bits in PLOUF_FUSE; MoeNorm by
// default. MoeRoute writes the same bits and took 0.8% longer a cycle on a
// 12-core M6 (3 alternated runs of 60 cycles).
enum class Fusion : uint32_t {
  MoeNorm = 1,  // the MoE's combine in the next mix's norm (HyperConnection::addNorm)
  MoeRoute = 2, // the router's projection, selection and grouping (MoE::addRouting)
};
inline bool fuses(Fusion fusion) {
  static const uint32_t enabled = [] {
    const char *value = std::getenv("PLOUF_FUSE");
    return value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : static_cast<uint32_t>(Fusion::MoeNorm);
  }();
  return (enabled & static_cast<uint32_t>(fusion)) != 0;
}

} // namespace plouf::ops
