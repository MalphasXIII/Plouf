#pragma once

// Folio: a copy of a streamed table with each row whole, on one page. An MLX checkpoint keeps a
// row's codes, scales and biases in three planes, so a row is three random
// reads of the SSD; in the copy it is one, of one 4 KiB block. The bytes the
// engine gets are the same, and the checkpoint is never written.
//
// A copy is made once, on the first start that has none, in the directory
// PLOUF_FOLIO_DIR names, and only where it leaves kFolioSpareBytes
// free. Its name and its header hold a digest of the table's shape and of
// rows spread over it, so that another version of a model never reads it.
// Whatever is wrong with it, the engine says so and reads the checkpoint.

#include "model/SparseRowStore.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

namespace plouf::model {

inline constexpr uint64_t kFolioBlockBytes = 4096;
inline constexpr uint64_t kFolioSpareBytes = 20ull << 30;
// The rows its digest takes, evenly spread, the first and the last included.
inline constexpr uint64_t kFolioWitnesses = 2048;

// Writes rows [first, first + count) of the table, back to back, into `to`;
// called from several threads at once.
using TableRows = std::function<void(uint64_t first, uint64_t count, uint8_t *to)>;

// A reader of `table`'s copy in `directory`, made from `rows` first when it
// has none; none when there can be no sound copy, for the reason it prints.
[[nodiscard]] std::unique_ptr<RowReader> openFolio(const std::filesystem::path &directory,
                                                       const SparseRowTable &table, const TableRows &rows,
                                                       uint64_t spareBytes = kFolioSpareBytes);

} // namespace plouf::model
