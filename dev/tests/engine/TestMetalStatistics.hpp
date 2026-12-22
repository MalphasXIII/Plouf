#pragma once

#include "metal/MetalBackend.hpp"

namespace plouf::test {

// The memory statistics the stand-in backend (TestMetalMemory.hpp) reports.
[[nodiscard]] inline metal::MetalMemoryStats &metalStatistics() noexcept {
  static metal::MetalMemoryStats statistics;
  return statistics;
}

} // namespace plouf::test
