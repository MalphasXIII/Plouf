#include "ops/HeadScreen.hpp"
#include "metal/abi/HeadScreen.h"
#include "metal/abi/VerifyTree.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace plouf::ops {
namespace {
float bf16(uint32_t bits) { return std::bit_cast<float>(bits << 16); }
uint32_t toBf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return std::min<uint32_t>((bits + 0x7FFF + (bits >> 16 & 1)) >> 16, 0xFFFF);
}
}  // namespace

std::unique_ptr<HeadScreen> HeadScreen::make(metal::MetalBackend &backend, const Projection &head) {
  const char *text = std::getenv("PLOUF_HEAD_SCREEN");
  if (!text || !*text || std::string_view(text) == "0") return nullptr;
  auto screen = std::make_unique<HeadScreen>();
  unsigned group = 128;
  std::sscanf(text, "%u:%u:%f", &screen->capacity_, &group, &screen->margin_);
  const QuantizedSegment &from = head.blocks().segments.front();
  const uint32_t rows = head.outputSize, inputs = head.inputSize, tile = QUANT_TILE_ROWS;
  if (head.blocks().segments.size() != 1 || from.formatId != quant_affine_format_of(6, 64) || inputs != 2048 ||
      rows % 256 || !screen->capacity_ || screen->capacity_ > PLOUF_SCREEN_MOST || (group != 64 && group != 128) ||
      head.rotation || !from.plane0.contents())
    throw std::invalid_argument("PLOUF_HEAD_SCREEN: la tete doit etre a 6 bits par groupes de 64, sur 2048 entrees");
  std::vector<float> energy(inputs, 1.0F);
  if (const char *path = std::getenv("PLOUF_HEAD_ENERGY")) {
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(energy.data()), std::streamsize(inputs * sizeof(float))))
      throw std::runtime_error("PLOUF_HEAD_ENERGY: fichier illisible");
  }
  const auto shared = [&](uint64_t bytes, const char *name) {
    metal::MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
    std::memset(buffer.contents(), 0, bytes);
    return buffer;
  };
  const uint32_t groups = inputs / 32, units = inputs / group;
  metal::MetalBuffer plane = shared(uint64_t{rows} * groups * 8, "head-screen-plane"), meta = shared(uint64_t{rows} * units * 4, "head-screen-meta");
  screen->contiguous_ = shared(uint64_t{rows} * PLOUF_SCREEN_ROW_BYTES, "head-screen-rows");
  const auto *p0 = static_cast<const uint8_t *>(from.plane0.contents()), *p1 = static_cast<const uint8_t *>(from.plane1.contents()),
             *pm = static_cast<const uint8_t *>(from.meta.contents());
  auto *out = static_cast<uint8_t *>(plane.contents()), *outMeta = static_cast<uint8_t *>(meta.contents()),
       *whole = static_cast<uint8_t *>(screen->contiguous_.contents());
  const auto work = [&](uint32_t begin, uint32_t end) {
    std::array<float, 2048> w;
    for (uint32_t row = begin; row < end; ++row) {
      const uint64_t t = row / tile, r = row % tile;
      uint8_t *own = whole + uint64_t{row} * PLOUF_SCREEN_ROW_BYTES;
      for (uint32_t g = 0; g < groups; ++g) {
        std::memcpy(own + g * 16, p0 + ((t * groups + g) * tile + r) * 16, 16);
        std::memcpy(own + 1024 + g * 8, p1 + ((t * groups + g) * tile + r) * 8, 8);
        if (g % 2 == 0) std::memcpy(own + 1536 + g / 2 * 4, pm + ((t * (groups / 2) + g / 2) * tile + r) * 4, 4);
        uint32_t scale;
        std::array<uint16_t, 4> halves;
        std::memcpy(&scale, own + 1536 + g / 2 * 4, 4);
        uint32_t low[4];
        std::memcpy(low, own + g * 16, 16);
        std::memcpy(halves.data(), own + 1024 + g * 8, 8);
        const float s = bf16(scale & 0xFFFF), z = bf16(scale >> 16);
        // Morceau c : paires p, elements i ; 0 et 1 de la premiere moitie, 2 et 3 de la seconde.
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t nibbles = low[c];
          const uint16_t high = halves[c];
          for (uint32_t p = 0; p < 4; ++p)
            for (uint32_t i = 0; i < 2; ++i) {
              const uint32_t code = (nibbles >> (4 * p + 16 * i) & 15) | (uint32_t(high) >> (4 * p + 2 * i) & 3) << 4;
              w[g * 32 + c * 4 + (p % 2) * 2 + i + (p / 2) * 16] = s * float(code) + z;
            }
        }
      }
      // A 2 bits le crible retrecit les grands logits : chaque mot est redresse par l'inverse de son retrait.
      std::array<double, 32> steps{}, floors{};
      double kept = 0, whole2 = 0;
      for (uint32_t u = 0; u < units; ++u) {
        const float *a = w.data() + u * group, *e = energy.data() + u * group;
        double total = 0, mean = 0, square = 0;
        for (uint32_t i = 0; i < group; ++i) total += e[i], mean += double(e[i]) * a[i];
        mean /= total;
        for (uint32_t i = 0; i < group; ++i) square += e[i] * (a[i] - mean) * (a[i] - mean);
        double s = .996 * std::sqrt(square / total), z = mean - 1.5 * s;
        std::array<uint8_t, 128> q{};
        const auto code = [&] {
          for (uint32_t i = 0; i < group; ++i) q[i] = uint8_t(std::clamp(s > 0 ? std::nearbyint((a[i] - z) / s) : 0.0, 0.0, 3.0));
        };
        for (int pass = 0; pass < 3 && s > 0; ++pass) {
          code();
          double qm = 0, qq = 0, qa = 0;
          for (uint32_t i = 0; i < group; ++i) qm += double(e[i]) * q[i];
          qm /= total;
          for (uint32_t i = 0; i < group; ++i) qq += e[i] * (q[i] - qm) * (q[i] - qm), qa += e[i] * (q[i] - qm) * (a[i] - mean);
          if (qq <= 0) break;
          s = qa / qq, z = mean - s * qm;
        }
        code();
        steps[u] = s, floors[u] = z;
        for (uint32_t i = 0; i < group; ++i) {
          const double v = z + s * q[i];
          kept += e[i] * v * a[i], whole2 += double(e[i]) * a[i] * a[i];
        }
        for (uint32_t g = 0; g < group / 32; ++g) {
          std::array<uint16_t, 4> packedCodes{};
          for (uint32_t c = 0; c < 4; ++c)
            for (uint32_t p = 0; p < 4; ++p)
              for (uint32_t i = 0; i < 2; ++i)
                packedCodes[c] = uint16_t(packedCodes[c] | q[g * 32 + c * 4 + (p % 2) * 2 + i + (p / 2) * 16] << (4 * p + 2 * i));
          std::memcpy(out + ((t * groups + u * (group / 32) + g) * tile + r) * 8, packedCodes.data(), 8);
        }
      }
      const double raise = kept > 0 && !std::getenv("PLOUF_HEAD_SHRUNK") ? whole2 / kept : 1.0;
      for (uint32_t u = 0; u < units; ++u) {
        const uint32_t packed = toBf16(float(steps[u] * raise)) | toBf16(float(floors[u] * raise)) << 16;
        std::memcpy(outMeta + ((t * units + u) * tile + r) * 4, &packed, 4);
      }
    }
  };
  std::vector<std::thread> threads;
  constexpr uint32_t kThreads = 8;
  for (uint32_t i = 0; i < kThreads; ++i)
    threads.emplace_back(work, uint32_t(uint64_t{rows} * i / kThreads), uint32_t(uint64_t{rows} * (i + 1) / kThreads));
  for (std::thread &thread : threads) thread.join();
  BlockWeights weights;
  weights.segments.push_back(QuantizedSegment::planes(quant_affine_format_of(2, group), rows, inputs, plane, {}, meta));
  screen->coarse_ = Projection(rows, inputs, std::move(weights));
  screen->coarse_.destination = head.destination;
  // PLOUF_HEAD_BOUNDS : le biais puis la largeur de l'erreur du crible, mot par mot (fp32), mesures sur de vraies lignes.
  // Un mot est retenu sur sa borne haute, crible - biais + marge * largeur : la marge est alors celle de chaque mot.
  if (const char *path = std::getenv("PLOUF_HEAD_BOUNDS")) {
    std::vector<float> both(uint64_t{rows} * 2);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(both.data()), std::streamsize(both.size() * sizeof(float))))
      throw std::runtime_error("PLOUF_HEAD_BOUNDS: fichier illisible");
    screen->bounds_ = shared(uint64_t{rows} * 2, "head-screen-bounds");
    for (uint32_t t = 0; t < rows; ++t)
      static_cast<__fp16 *>(screen->bounds_.contents())[t] = __fp16(-both[t] + screen->margin_ * both[rows + t]);
  }
  screen->allocate(backend);
  if (std::getenv("PLOUF_HEAD_CHECK")) screen->truth_ = shared(uint64_t{16} * rows * 4, "head-screen-truth");
  return screen;
}

void HeadScreen::allocate(metal::MetalBackend &backend) {
  const auto shared = [&](uint64_t bytes, const char *name) {
    metal::MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
    std::memset(buffer.contents(), 0, bytes);
    return buffer;
  };
  bins_ = shared(16 * PLOUF_SCREEN_BINS * 4, "head-screen-bins");
  rows_ = shared(16 * sizeof(PloufScreenRow), "head-screen-lines");
  ids_ = shared(16 * PLOUF_SCREEN_MOST * 4, "head-screen-ids");
  values_ = shared(16 * PLOUF_SCREEN_MOST * 8, "head-screen-values");
  grid_ = shared(64, "head-screen-grid");
}

std::shared_ptr<HeadScreen> HeadScreen::shared(metal::MetalBackend &backend, const Projection &head) {
  static std::weak_ptr<HeadScreen> held;
  if (std::shared_ptr<HeadScreen> own = held.lock()) return own;
  std::shared_ptr<HeadScreen> own = make(backend, head);
  held = own;
  return own;
}

std::unique_ptr<HeadScreen> HeadScreen::rowsOf(metal::MetalBackend &backend, std::span<const uint32_t> tokens,
                                               uint32_t capacity) const {
  if (tokens.empty() || tokens.size() % QUANT_TILE_ROWS || !capacity || capacity > PLOUF_SCREEN_MOST)
    throw std::invalid_argument("un crible prend des tuiles entieres de mots");
  auto screen = std::make_unique<HeadScreen>();
  const QuantizedSegment &from = coarse_.blocks().segments.front();
  const uint64_t groups = coarse_.inputSize / 32;
  const auto gather = [&](const metal::MetalBuffer &plane, uint64_t units, uint64_t bytes) {
    metal::MetalBuffer to = backend.allocateBuffer(tokens.size() * units * bytes, metal::BufferStorage::Shared, "head-screen-part");
    const auto at = [&](uint64_t row, uint64_t unit) {
      return ((row / QUANT_TILE_ROWS * units + unit) * QUANT_TILE_ROWS + row % QUANT_TILE_ROWS) * bytes;
    };
    for (uint64_t row = 0; row < tokens.size(); ++row)
      for (uint64_t unit = 0; unit < units; ++unit)
        std::memcpy(static_cast<uint8_t *>(to.contents()) + at(row, unit),
                    static_cast<const uint8_t *>(plane.contents()) + at(tokens[row], unit), bytes);
    return to;
  };
  BlockWeights weights;
  weights.segments.push_back(QuantizedSegment::planes(from.formatId, uint32_t(tokens.size()), coarse_.inputSize,
                                                      gather(from.plane0, groups, 8), {},
                                                      gather(from.meta, groups / from.format().meta_groups, 4)));
  screen->coarse_ = Projection(uint32_t(tokens.size()), coarse_.inputSize, std::move(weights));
  screen->coarse_.destination = coarse_.destination;
  screen->contiguous_ = contiguous_;
  screen->map_ = backend.allocateBuffer(tokens.size_bytes(), metal::BufferStorage::Shared, "head-screen-map");
  std::memcpy(screen->map_.contents(), tokens.data(), tokens.size_bytes());
  screen->capacity_ = capacity;
  screen->checked_ = false;
  screen->allocate(backend);
  return screen;
}

namespace {
HeadScreen::Rows lastRows;
const void *lastLogits = nullptr;
}  // namespace

HeadScreen::Rows HeadScreen::take(const metal::MetalBuffer &logits) {
  if (!lastLogits || lastLogits != logits.contents()) return {};
  lastLogits = nullptr;
  return std::exchange(lastRows, {});
}

void HeadScreen::add(metal::CommandGraph &graph, const metal::MetalBackend &backend, const Linear &linear,
                     LinearBuffers buffers, const Projection &head, uint32_t rows,
                     metal::MetalBuffer laneRows, uint32_t lanes) const {
  if (rows > 16) throw std::invalid_argument("le crible prend 16 lignes au plus");
  const metal::MetalBuffer hidden = buffers.input, logits = buffers.output;
  // PLOUF_HEAD_CHECK : la vraie tete d'abord, gardee a part, puis comparee ligne a ligne.
  if (truth_) {
    linear.addHead(graph, backend, buffers, head, rows);
    graph.host([this, logits, rows, vocabulary = head.outputSize] {
      std::memcpy(truth_.contents(), logits.contents(), uint64_t{rows} * vocabulary * 4);
    });
  }
  buffers.prepared = {};
  linear.addHead(graph, backend, std::move(buffers), coarse_, rows);
  const PloufScreenParams params{coarse_.outputSize, capacity_, rows, 20, map_ ? 1U : 0U, margin_, bounds_ ? 1U : 0U, laneRows ? lanes : 0U};
  graph.add("head_screen_count", {logits, bins_, bounds_ ? bounds_ : grid_}, params, {PLOUF_SCREEN_SHARDS, rows, 1}, {256, 1, 1});
  graph.add("head_screen_threshold", {bins_, rows_, grid_}, params, {rows, 1, 1}, {1, 1, 1});
  graph.add("head_screen_gather", {logits, rows_, ids_, bounds_ ? bounds_ : grid_}, params, {PLOUF_SCREEN_SHARDS, rows, 1}, {256, 1, 1});
  graph.add("head_screen_refine", {hidden, contiguous_, rows_, ids_, logits, values_, map_ ? map_ : grid_}, params,
            {(capacity_ + 31) / 32, rows, 1}, {256, 1, 1});
  if (checked_) {
    graph.add("head_screen_check", {values_, rows_, grid_, laneRows ? laneRows : grid_}, params, {rows, 1, 1}, {256, 1, 1});
    graph.add("head_screen_full", {hidden, contiguous_, rows_, logits}, params, {coarse_.outputSize / 64, rows, 1},
              metal::IndirectGrid{grid_, 0}, {256, 1, 1});
  }
  static const bool draws = [] { const char *flag = std::getenv("PLOUF_HEAD_DRAW"); return flag && *flag != '0'; }();
  if (checked_ && draws && bounds_) lastRows = {rows_, ids_, grid_}, lastLogits = logits.contents();
  if (truth_)
    graph.host([this, logits, rows, laneRows, lanes, vocabulary = head.outputSize] {
      const auto *own_rows = static_cast<const PloufLaneRows *>(laneRows ? laneRows.contents() : nullptr);
      const uint32_t live = own_rows && lanes ? own_rows[lanes - 1].first + own_rows[lanes - 1].rows : rows;
      static uint64_t empty = 0, emptyMissed = 0;
      static double apart = 0, apartMost = 0;
      const auto *truth = static_cast<const float *>(truth_.contents()), *own = static_cast<const float *>(logits.contents());
      const auto *lines = static_cast<const PloufScreenRow *>(rows_.contents());
      static double worst = 0, square = 0; static uint64_t seen = 0, sets = 0, values = 0, failed = 0, silent = 0, candidates = 0, exactBits = 0;
      for (uint32_t row = 0; row < rows; ++row, truth += vocabulary, own += vocabulary) {
        if (!std::isfinite(truth[0])) { if (row < live) std::fprintf(stderr, "ANOMALIE : ligne reelle %u/%u indefinie\n", row, live); continue; }
        const auto best = [&](const float *v) {
          std::vector<uint32_t> ids(vocabulary); for (uint32_t i = 0; i < vocabulary; ++i) ids[i] = i;
          std::partial_sort(ids.begin(), ids.begin() + 20, ids.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
          ids.resize(20); return ids;
        };
        const auto a = best(truth), b = best(own);
        double off = 0;
        for (uint32_t id : a) { const double d = double(own[id]) - truth[id]; off = std::max(off, std::abs(d)); if (row < live) square += d * d, ++values; exactBits += row < live && own[id] == truth[id]; }
        auto x = a, y = b; std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
        if (row >= live) { ++empty; emptyMissed += x != y; continue; }
        // La loi tiree (temperature 1, 20 premiers, top_p 0,95) avec la vraie tete et avec celle-ci.
        const auto law = [](const float *v, const std::vector<uint32_t> &ids) {
          std::vector<std::pair<uint32_t, double>> p; double total = 0, sum = 0;
          for (uint32_t id : ids) p.push_back({id, std::exp(double(v[id]) - v[ids[0]])}), total += p.back().second;
          size_t n = 0; while (n < p.size() && sum < .95 * total) sum += p[n++].second;
          p.resize(n); for (auto &one : p) one.second /= sum;
          std::sort(p.begin(), p.end()); return p;
        };
        const auto pa = law(truth, a), pb = law(own, b);
        double tv = 0; size_t ia = 0, ib = 0;
        while (ia < pa.size() || ib < pb.size()) {
          if (ib == pb.size() || (ia < pa.size() && pa[ia].first < pb[ib].first)) tv += pa[ia++].second;
          else if (ia == pa.size() || pb[ib].first < pa[ia].first) tv += pb[ib++].second;
          else tv += std::abs(pa[ia++].second - pb[ib++].second);
        }
        apart += tv / 2, apartMost = std::max(apartMost, tv / 2);
        ++seen; const bool same = x == y; sets += same; failed += lines[row].failed; silent += off > .05 && !lines[row].failed;
        if (off < .05) worst = std::max(worst, off);
        candidates += lines[row].count;
        if (!same) {
          std::fprintf(stderr, "MANQUE : ligne %u/%u refusee %u candidats %u seuil %.3f borne %.3f ecart type %.4f\n", row, live, lines[row].failed, lines[row].count, lines[row].threshold, lines[row].least, lines[row].deviation);
          for (uint32_t i = 0; i < 20; ++i) std::fprintf(stderr, "   %u vrai %.4f ici %.4f | rang ici %u : %.4f vrai %.4f\n", a[i], truth[a[i]], own[a[i]], b[i], own[b[i]], truth[b[i]]);
        }
        static int told = 0;
        if (lines[row].failed && told < 60) ++told, std::fprintf(stderr, "refus : ligne %u/%u candidats %u seuil %.2f vingtieme borne %.2f (vraie %.3f) premier %.2f ecart type %.3f\n", row, rows, lines[row].count, lines[row].threshold, lines[row].least, truth[a[19]], truth[a[0]], lines[row].deviation);
      }
      if (seen % 200 < rows) std::fprintf(stderr, "tete en deux temps : %llu lignes, %llu memes 20 premiers, %llu refus du controle, %llu manques non signales, ecart max %.2g, quadratique %.2g, bits identiques %.3f, candidats %.0f ; places vides %llu dont %llu differentes ; ecart de loi moyen %.2g, pire %.2g\n",
          (unsigned long long)seen, (unsigned long long)sets, (unsigned long long)failed, (unsigned long long)silent, worst, std::sqrt(square / double(values)), double(exactBits) / double(values), double(candidates) / double(seen), (unsigned long long)empty, (unsigned long long)emptyMissed, apart / double(seen), apartMost);
    });
}
}  // namespace plouf::ops
