// A streamed table's copy holds exactly its rows, is made once, and is read
// again by the next engine; one that is cut short, another table's, or whose
// rows changed is made again; and with too little space, with a source that
// fails or while another engine writes it, there is none and nothing is left
// behind.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/Folio.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

using namespace plouf::model;
using plouf::test::rejects;
using plouf::test::require;
namespace fs = std::filesystem;

namespace {

struct Source final {
  Source(uint64_t rows, uint32_t rowBytes, uint32_t seed) : table{"table", rows, rowBytes, 0}, bytes(rows * rowBytes) {
    std::mt19937 random(seed);
    for (uint8_t &byte : bytes) byte = uint8_t(random());
  }
  [[nodiscard]] TableRows rows() {
    return [this](uint64_t first, uint64_t count, uint8_t *to) {
      if (count > 1 && fails) throw std::runtime_error("the source fails");
      if (count > 1) ++pieces;
      std::memcpy(to, bytes.data() + first * table.rowBytes, count * table.rowBytes);
    };
  }
  SparseRowTable table;
  std::vector<uint8_t> bytes;
  std::atomic<uint32_t> pieces{0};
  bool fails = false;
};

std::vector<fs::path> files(const fs::path &directory) {
  std::vector<fs::path> found;
  if (fs::exists(directory))
    for (const auto &entry : fs::directory_iterator(directory)) found.push_back(entry.path());
  return found;
}

void holds(RowReader *reader, const Source &source) {
  require(reader != nullptr, "there is a copy");
  require(reader->size() == source.bytes.size(), "a copy is as long as its rows");
  const uint32_t width = source.table.rowBytes;
  std::vector<uint8_t> row(width);
  for (uint64_t at = 0; at < source.bytes.size(); at += width) {
    require(reader->read(at, row) == WeightReads::Uncached, "a copy reads uncached");
    require(!std::memcmp(row.data(), source.bytes.data() + at, width), "a copy holds the source's rows");
  }
  std::vector<uint8_t> run(3 * width);
  static_cast<void>(reader->read(50 * width, run));
  require(!std::memcmp(run.data(), source.bytes.data() + 50 * width, run.size()), "rows across blocks read in order");
  rejects([&] { static_cast<void>(reader->read(1, row)); }, "whole rows", "a part of a row is refused");
}

void testRows(uint32_t rowBytes) {
  plouf::test::TemporaryDirectory temporary("folio");
  const fs::path directory = temporary.path() / "tables";
  Source source(250'001, rowBytes, 1);
  holds(openFolio(directory, source.table, source.rows(), 0).get(), source);
  require(source.pieces > 1, "the table was read in pieces");
  const std::vector<fs::path> made = files(directory);
  require(made.size() == 1 && made[0].extension() == ".folio", "one copy, and no draft of it");
  // The next engine reads it as it is.
  source.pieces = 0;
  holds(openFolio(directory, source.table, source.rows(), 0).get(), source);
  require(source.pieces == 0, "a sound copy is not made again");
  // Another version of the table has its own.
  Source other(250'001, rowBytes, 2);
  holds(openFolio(directory, other.table, other.rows(), 0).get(), other);
  require(files(directory).size() == 2, "each table has its copy");

  const auto remade = [&](const char *what, auto harm) {
    harm(made[0]);
    source.pieces = 0;
    holds(openFolio(directory, source.table, source.rows(), 0).get(), source);
    require(source.pieces > 1, what);
  };
  remade("a copy cut short is made again", [](const fs::path &path) { fs::resize_file(path, fs::file_size(path) - 4096); });
  const auto flip = [](uint64_t offset) {
    return [offset](const fs::path &path) {
      const int file = ::open(path.c_str(), O_RDWR);
      uint8_t byte = 0;
      require(::pread(file, &byte, 1, off_t(offset)) == 1, "the copy reads");
      byte ^= 1;
      require(::pwrite(file, &byte, 1, off_t(offset)) == 1, "the copy is written");
      ::close(file);
    };
  };
  remade("a copy under another header is made again", flip(40));
  remade("a copy of other rows is made again", flip(4096));

  // A write to a copy in use is seen.
  const std::unique_ptr<RowReader> reader = openFolio(directory, source.table, source.rows(), 0);
  reader->checkUnchanged();
  usleep(10'000);
  flip(8192)(made[0]);
  rejects([&] { reader->checkUnchanged(); }, "", "a write to the open copy is a change");
}

void testNone() {
  plouf::test::TemporaryDirectory temporary("folio-none");
  Source source(60'000, 80, 3);
  const fs::path full = temporary.path() / "full";
  require(!openFolio(full, source.table, source.rows(), uint64_t{1} << 60), "no copy without space");
  require(files(full).empty() && !source.pieces, "nothing is written without space");
  const fs::path broken = temporary.path() / "broken";
  source.fails = true;
  require(!openFolio(broken, source.table, source.rows(), 0), "no copy of a source that fails");
  require(files(broken).empty(), "a copy that failed leaves nothing");
  source.fails = false;
  Source wide(10, 5000, 4);
  require(!openFolio(broken, wide.table, wide.rows(), 0), "no copy of rows wider than a block");
  plouf::test::writeFile(temporary.path() / "file", "not a directory");
  require(!openFolio(temporary.path() / "file", source.table, source.rows(), 0), "no copy where there is no directory");

  // A draft another engine writes is left to it; one it left behind is not.
  const fs::path shared = temporary.path() / "shared";
  holds(openFolio(shared, source.table, source.rows(), 0).get(), source);
  const fs::path copy = files(shared).at(0), draft = copy.string() + ".partial";
  fs::remove(copy);
  plouf::test::writeFile(draft, "left by an engine that was killed");
  const int held = ::open(draft.c_str(), O_RDWR);
  require(held >= 0 && !::flock(held, LOCK_EX), "the draft is held");
  require(!openFolio(shared, source.table, source.rows(), 0), "one engine writes at a time");
  require(fs::exists(draft), "a held draft stays");
  ::close(held);
  holds(openFolio(shared, source.table, source.rows(), 0).get(), source);
  require(files(shared).size() == 1, "a draft left behind is written over");
}

} // namespace

int main() {
  try {
    for (const uint32_t rowBytes : {80u, 90u, 170u, 512u}) testRows(rowBytes);
    testNone();
  } catch (const std::exception &error) {
    std::cerr << "folio_test: " << error.what() << "\n";
    return 1;
  }
  std::cout << "folio_test: ok\n";
}
