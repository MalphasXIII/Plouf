#include "AwakeClock.hpp"
#include "model/Folio.hpp"

#include "model/WeightSource.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace plouf::model {
namespace {

constexpr uint64_t kBlock = kFolioBlockBytes;
constexpr char kMagic[16] = "PLOUF-FOLIO-1";

// The file's first block; the rows' blocks follow.
struct Header final {
  char magic[16];
  uint64_t rows;
  uint32_t rowBytes;
  uint32_t blockBytes;
  uint8_t digest[CC_SHA256_DIGEST_LENGTH];
};
static_assert(sizeof(Header) == 64 && sizeof(Header) <= kBlock);

struct Shape final {
  explicit Shape(const SparseRowTable &table)
      : rows(table.rows), rowBytes(table.rowBytes), perBlock(rowBytes ? kBlock / rowBytes : 0) {
    if (!rows || !perBlock) throw std::invalid_argument("its rows do not fit a block");
  }
  [[nodiscard]] uint64_t at(uint64_t row) const { return kBlock + row / perBlock * kBlock + row % perBlock * rowBytes; }
  [[nodiscard]] uint64_t blocks(uint64_t count) const { return (count + perBlock - 1) / perBlock; }
  [[nodiscard]] uint64_t bytes() const { return kBlock + blocks(rows) * kBlock; }

  uint64_t rows, rowBytes, perBlock;
};

// Runs piece(first, count) over [0, total) in steps, on a few threads.
void inPieces(uint64_t total, uint64_t step, const std::function<void(uint64_t, uint64_t)> &piece) {
  std::atomic<uint64_t> next{0};
  std::mutex mutex;
  std::exception_ptr failure;
  const auto work = [&] {
    try {
      for (uint64_t first; (first = next.fetch_add(step)) < total;) piece(first, std::min(step, total - first));
    } catch (...) {
      const std::lock_guard lock(mutex);
      if (!failure) failure = std::current_exception();
      next = total;
    }
  };
  {
    std::vector<std::jthread> threads;
    for (int thread = 0; thread < 4; ++thread) threads.emplace_back(work);
  }
  if (failure) std::rethrow_exception(failure);
}

// Rows spread over the table, by which a copy is known to be its own.
struct Witnesses final {
  Witnesses(const Shape &shape, const TableRows &rows)
      : count(std::min(shape.rows, kFolioWitnesses)), last(shape.rows - 1), bytes(count * shape.rowBytes) {
    inPieces(count, 32, [&](uint64_t first, uint64_t some) {
      for (uint64_t index = first; index < first + some; ++index)
        rows(row(index), 1, bytes.data() + index * shape.rowBytes);
    });
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    const uint64_t form[3] = {shape.rows, shape.rowBytes, kBlock};
    CC_SHA256_Update(&hash, form, sizeof form);
    CC_SHA256_Update(&hash, bytes.data(), CC_LONG(bytes.size()));
    CC_SHA256_Final(digest.data(), &hash);
  }
  [[nodiscard]] uint64_t row(uint64_t index) const { return count > 1 ? index * last / (count - 1) : 0; }
  [[nodiscard]] std::string name() const {
    std::string text;
    char two[3];
    for (size_t index = 0; index < 12; ++index) text += (std::snprintf(two, sizeof two, "%02x", digest[index]), two);
    return text + ".folio";
  }

  uint64_t count, last;
  std::vector<uint8_t> bytes;
  std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
};

Header headerOf(const Shape &shape, const Witnesses &witnesses) {
  Header header{};
  std::memcpy(header.magic, kMagic, sizeof kMagic);
  header.rows = shape.rows;
  header.rowBytes = uint32_t(shape.rowBytes);
  header.blockBytes = uint32_t(kBlock);
  std::memcpy(header.digest, witnesses.digest.data(), sizeof header.digest);
  return header;
}

class CopyReader final : public RowReader {
public:
  CopyReader(const std::filesystem::path &path, const Shape &shape, const Witnesses &witnesses)
      : source_(path), shape_(shape) {
    if (source_.bytes() != shape.bytes()) throw std::runtime_error("it is not whole");
    Header header{};
    source_.readFile(0, {reinterpret_cast<uint8_t *>(&header), sizeof header});
    const Header own = headerOf(shape, witnesses);
    if (std::memcmp(&header, &own, sizeof own)) throw std::runtime_error("it is another table's");
    inPieces(witnesses.count, 32, [&](uint64_t first, uint64_t some) {
      std::vector<uint8_t> row(shape_.rowBytes);
      for (uint64_t index = first; index < first + some; ++index) {
        source_.readFile(shape_.at(witnesses.row(index)), row, SourceRead::Blocks);
        if (std::memcmp(row.data(), witnesses.bytes.data() + index * shape_.rowBytes, row.size()))
          throw std::runtime_error("its rows are not the checkpoint's");
      }
    });
  }
  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % shape_.rowBytes || bytes.size() % shape_.rowBytes)
      throw SparseRowError("a table's copy is read by whole rows");
    for (uint64_t row = offset / shape_.rowBytes; !bytes.empty(); ++row, bytes = bytes.subspan(shape_.rowBytes))
      source_.readFile(shape_.at(row), bytes.first(shape_.rowBytes), SourceRead::Blocks);
    return WeightReads::Uncached;
  }
  void checkUnchanged() override {
    try {
      source_.checkUnchanged();
    } catch (const std::exception &error) {
      throw SparseRowError(error.what());
    }
  }
  [[nodiscard]] uint64_t size() const override { return shape_.rows * shape_.rowBytes; }

private:
  WeightSource source_;
  Shape shape_;
};

// The file a copy is written to, held by one engine at a time and gone unless
// it was kept: one an engine left as it was killed is written over.
class Draft final {
public:
  explicit Draft(std::filesystem::path path) : path_(std::move(path)) {
    file_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (file_ < 0) fail("cannot create it");
    // Locked, it must still be the file of that name: another engine may have
    // finished it, and named it the copy, since it was opened.
    struct stat held {}, named {};
    if (::flock(file_, LOCK_EX | LOCK_NB) || ::fstat(file_, &held) || ::stat(path_.c_str(), &named) ||
        held.st_ino != named.st_ino) {
      ::close(file_);
      throw std::runtime_error("another engine is writing it");
    }
    if (::ftruncate(file_, 0) || ::fcntl(file_, F_NOCACHE, 1) < 0) {
      const int error = errno;
      drop();
      errno = error;
      fail("cannot write it");
    }
  }
  ~Draft() { if (file_ >= 0) drop(); }
  Draft(const Draft &) = delete;
  Draft &operator=(const Draft &) = delete;

  void write(uint64_t offset, std::span<const uint8_t> bytes) const {
    while (!bytes.empty()) {
      const ssize_t count = ::pwrite(file_, bytes.data(), bytes.size(), off_t(offset));
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) fail("cannot write it");
      offset += uint64_t(count);
      bytes = bytes.subspan(size_t(count));
    }
  }
  void read(uint64_t offset, std::span<uint8_t> bytes) const { readWeightBytes(file_, offset, bytes); }
  void sync() const {
    if (::fcntl(file_, F_FULLFSYNC) < 0) fail("cannot sync it");
  }
  void keep(const std::filesystem::path &path) {
    std::filesystem::rename(path_, path);
    ::close(std::exchange(file_, -1));
  }

private:
  [[noreturn]] static void fail(const char *what) { throw std::system_error(errno, std::generic_category(), what); }
  void drop() {
    ::unlink(path_.c_str());
    ::close(std::exchange(file_, -1));
  }

  std::filesystem::path path_;
  int file_ = -1;
};

// Page-aligned: a write around the file cache needs it.
struct Pages final {
  explicit Pages(uint64_t size) : bytes(static_cast<uint8_t *>(std::aligned_alloc(16384, (size + 16383) / 16384 * 16384))), size(size) {
    if (!bytes) throw std::bad_alloc();
  }
  ~Pages() { std::free(bytes); }
  Pages(const Pages &) = delete;
  Pages &operator=(const Pages &) = delete;
  [[nodiscard]] std::span<uint8_t> first(uint64_t count) const { return {bytes, count}; }

  uint8_t *bytes;
  uint64_t size;
};

// Writes the copy and reads each piece back from the drive. The header goes
// last, and the name once everything is on the drive.
void writeCopy(const std::filesystem::path &path, const Shape &shape, const Witnesses &witnesses, const TableRows &rows) {
  Draft draft(path.string() + ".partial");
  constexpr uint64_t kPieceBlocks = 2048;
  inPieces(shape.rows, shape.perBlock * kPieceBlocks, [&](uint64_t first, uint64_t count) {
    std::vector<uint8_t> packed(count * shape.rowBytes);
    rows(first, count, packed.data());
    const uint64_t bytes = shape.blocks(count) * kBlock;
    const Pages blocks(bytes), found(bytes);
    std::memset(blocks.bytes, 0, bytes);
    for (uint64_t row = 0; row < count; ++row)
      std::memcpy(blocks.bytes + shape.at(row) - kBlock, packed.data() + row * shape.rowBytes, shape.rowBytes);
    const uint64_t at = shape.at(first);
    draft.write(at, blocks.first(bytes));
    draft.read(at, found.first(bytes));
    if (std::memcmp(blocks.bytes, found.bytes, bytes)) throw std::runtime_error("the drive gave back other bytes");
  });
  const Pages header(kBlock);
  std::memset(header.bytes, 0, kBlock);
  const Header own = headerOf(shape, witnesses);
  std::memcpy(header.bytes, &own, sizeof own);
  draft.sync();
  draft.write(0, header.first(kBlock));
  draft.sync();
  draft.keep(path);
}

} // namespace

std::unique_ptr<RowReader> openFolio(const std::filesystem::path &directory, const SparseRowTable &table,
                                         const TableRows &rows, uint64_t spareBytes) {
  const auto without = [&](const char *why) {
    std::fprintf(stderr, "folio: %s; %s is read from the checkpoint\n", why, table.name.c_str());
    return nullptr;
  };
  try {
    const Shape shape(table);
    const Witnesses witnesses(shape, rows);
    const std::filesystem::path path = directory / witnesses.name();
    if (std::filesystem::exists(path)) {
      try {
        return std::make_unique<CopyReader>(path, shape, witnesses);
      } catch (const std::exception &error) {
        // One that is unsound is made again below.
        std::fprintf(stderr, "folio: %s: %s; making it again\n", path.c_str(), error.what());
        std::filesystem::remove(path);
      }
    }
    std::filesystem::create_directories(directory);
    if (std::filesystem::space(directory).available < shape.bytes() + spareBytes)
      return without("too little free space to make one");
    std::fprintf(stderr, "folio: making one of %.1f GB, once\n", double(shape.bytes()) / 1e9);
    const auto started = AwakeClock::now();
    writeCopy(path, shape, witnesses, rows);
    std::fprintf(stderr, "folio: made in %.0f s\n",
                 std::chrono::duration<double>(AwakeClock::now() - started).count());
    return std::make_unique<CopyReader>(path, shape, witnesses);
  } catch (const std::exception &error) {
    return without(error.what());
  }
}

} // namespace plouf::model
