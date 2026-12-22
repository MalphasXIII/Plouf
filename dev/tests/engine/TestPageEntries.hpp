#pragma once

#include "ops/PageStorage.hpp"

#include <array>
#include <cstdint>

namespace plouf::test {

// The entry kernels reach a page by, as PageStorage writes it into a
// one-entry GPU table.
inline PloufKvPage entryOf(const kv::PageStorage &storage, uint32_t page,
                            const metal::MetalBuffer &table) {
    storage.writeEntries(std::array<uint32_t, 1>{page}, 0, table);
    return *static_cast<const PloufKvPage *>(table.contents());
}

}  // namespace plouf::test
