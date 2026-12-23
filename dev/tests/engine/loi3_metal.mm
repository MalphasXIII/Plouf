// loi3: the output law of the real selector + verification kernels, by Monte
// Carlo, on recorded situations (situations.txt), against the exact target.
#define main original_main
#include "target_sampling_metal_test.mm"
#undef main
#include <fstream>
#include <iomanip>
namespace {
struct Situation { std::array<uint32_t, 16> dIds, mIds; std::array<double, 16> d, m; std::array<uint32_t, 20> tIds; std::array<double, 20> t; };
std::vector<Situation> lit(const char *path) {
  std::ifstream f(path); int n; f >> n; std::vector<Situation> s(n);
  for (auto &x : s) { for (int i = 0; i < 16; ++i) f >> x.dIds[i] >> x.d[i]; for (int i = 0; i < 16; ++i) f >> x.mIds[i] >> x.m[i]; for (int i = 0; i < 20; ++i) f >> x.tIds[i] >> x.t[i]; }
  require(bool(f), "situations"); return s;
}
double tv(const std::vector<double> &a, const std::vector<double> &b) { double s = 0; for (size_t i = 0; i < a.size(); ++i) s += std::abs(a[i] - b[i]); return s / 2; }
double js(const std::vector<double> &a, const std::vector<double> &b) { double s = 0; for (size_t i = 0; i < a.size(); ++i) { const double m = (a[i] + b[i]) / 2; if (a[i] > 0) s += a[i] * std::log(a[i] / m) / 2; if (b[i] > 0) s += b[i] * std::log(b[i] / m) / 2; } return s; }
struct Bilan { double tv, js, bruit, haut; uint64_t n; };
Bilan bilan(const std::vector<uint64_t> &c, const std::vector<double> &p, std::mt19937_64 &rng) {
  uint64_t n = std::accumulate(c.begin(), c.end(), uint64_t{0}); std::vector<double> f(c.size()); for (size_t i = 0; i < c.size(); ++i) f[i] = double(c[i]) / n;
  // The 95th percentile of the distance chance alone gives, by multinomial draws.
  std::vector<double> d; std::vector<double> g(p.size());
  for (int r = 0; r < 200; ++r) { uint64_t left = n; double rest = 1; for (size_t i = 0; i < p.size(); ++i) { uint64_t k = p[i] <= 0 || !left ? 0 : p[i] >= rest * (1 - 1e-12) ? left : std::binomial_distribution<uint64_t>(left, std::min(1.0, p[i] / rest))(rng); g[i] = double(k) / n; left -= k; rest -= p[i]; } d.push_back(tv(g, p)); }
  std::sort(d.begin(), d.end()); const double e = tv(f, p); return {e, js(f, p), d[100], e + d[190], n};
}
// mode: 0 Plouf, 1 mode 30, 2 mode 30 whose rows test the unsharpened law, 3 mode 30 whose target is moved by `move`.
struct Banc {
  static constexpr uint32_t V = 1003, kReps = 48;
  struct Unit { Batch batch; DraftSelectorBuffers b; MetalBuffer word; AcceptanceBuffers acc; MetalBuffer fakeNext, junkTok, junkTree, junkScore, junkSize, junkDraw, junkCap; };
  MetalBackend &backend; Sampling sampling{V}; DraftSelector selector{V}; std::vector<Unit> u; MetalBuffer table, pre, suc;
  explicit Banc(MetalBackend &be) : backend(be), table(penaltyTable(be, V)), pre(allocate(be, uint64_t{V} * PLOUF_DRAFT_SELECTOR_RANK * 2)), suc(allocate(be, uint64_t{V} * PLOUF_DRAFT_SELECTOR_RANK * 2)) {
    const auto w1 = DraftSelector::workspace(kPositions), w2 = DraftSelector::workspace(2 * kPositions);
    for (uint32_t i = 0; i < kReps; ++i) {
      Batch batch = makeBatch(be, V, 1); DraftSelectorBuffers t{};
      t.logits = allocate(be, uint64_t{2} * kPositions * V * 4); t.partialIds = allocate(be, w2.partialIdsBytes); t.partialValues = allocate(be, w2.partialValuesBytes);
      t.candidates = batch.buffers.candidates; t.unary = allocate(be, w1.unaryBytes); t.selectorHidden = allocate(be, uint64_t{kPositions} * PLOUF_DRAFT_SELECTOR_RANK * 2);
      t.chainTokens = allocate(be, PLOUF_TREE_CHAIN_WORDS * 4); t.chainRates = allocate(be, uint64_t{PLOUF_TREE_CHAIN_TOKENS} * PLOUF_TREE_AGREEMENTS * 4);
      t.treeTokens = allocate(be, kBlock * 4); t.trees = allocate(be, kBlock * sizeof(TreeRow)); t.treeScores = allocate(be, kBlock * 8); t.treeSizes = allocate(be, 4);
      t.treeDraws = batch.buffers.treeDraws; t.treeNext = batch.buffers.treeNext; t.treeCaps = allocate(be, kBlock * 4); t.inputTokens = batch.buffers.inputTokens; t.treeRows = batch.buffers.treeRows; t.laneRows = batch.buffers.laneRows; t.verifySources = batch.buffers.verifySources;
      const AcceptanceBuffers acc = acceptanceBuffers(be, batch, 1);
      u.push_back({batch, t, allocate(be, 2 * sizeof(PloufMtpWord)), acc, allocate(be, uint64_t{kBlock} * 16 * 4), allocate(be, kBlock * 4), allocate(be, kBlock * sizeof(TreeRow)), allocate(be, kBlock * 8), allocate(be, 4), allocate(be, uint64_t{kBlock} * PLOUF_TREE_CHILDREN), allocate(be, kBlock * 4)});
    }
  }
  void mesure(const Situation &s, uint32_t mode, double move, uint64_t essais, uint64_t seed, std::vector<uint64_t> &racine, std::vector<uint64_t> &suite, std::vector<double> &p0) {
    const SamplingPolicy policy{20, 1.0F, 0.95F}; const float sharp = mode ? 1.75F : 1.0F;
    std::vector<float> law(V, -30.0F), moved; for (int i = 0; i < 20; ++i) law[s.tIds[i]] = float(std::log(s.t[i]));
    p0 = referenceDistribution(law.data(), V, policy).probabilities; moved = law;
    if (mode == 3) { for (int i = 0; i < 20; ++i) moved[s.tIds[i]] += float((i % 2 ? 1 : -1) * move); }
    for (auto &x : u) {
      float *d = static_cast<float *>(x.b.logits.contents()); std::fill_n(d, uint64_t{2} * kPositions * V, -30.0F);
      // Later positions: the same candidates, their weights turned by the position, so that every depth rejects often.
      for (uint32_t at = 0; at < kPositions; ++at) for (int i = 0; i < 16; ++i) d[at * V + s.dIds[i]] = float(std::log(s.d[at ? (i + at) % 16 : i]));
      for (int i = 0; i < 16; ++i) d[uint64_t{kPositions} * V + s.mIds[i]] = float(std::log(s.m[i]));
      for (uint32_t row = 0; row < kRows; ++row) std::copy(moved.begin(), moved.end(), x.batch.row(row));
    }
    MtpSelection mtp; mtp.inject = 2; mtp.a = {.75F / sharp}; mtp.b = {.75F / sharp}; mtp.outside = {-3.6F / sharp}; mtp.tempered = true;
    std::mt19937_64 rng(seed); racine.assign(V, 0); suite.assign(V, 0); const std::array<uint32_t, 1> tableRows{}, limits{kRows}; const std::vector<SamplingPolicy> policies(1, policy);
    const StepRows step{1, kRows, kRows};
    for (uint64_t done = 0; done < essais; done += kReps) {
      CommandGraph g;
      for (auto &x : u) {
        const uint64_t noise = rng(); std::vector<DraftTreeLane> lane{{5, 7, 0, PLOUF_TREE_CHILDREN, DraftCalibration{}, policy.temperature / sharp, noise}};
        for (uint32_t i = 0; i < kUniforms; ++i) x.batch.uniforms()[i] = float(rng() >> 40) * 0x1p-24F;
        mtp.word = x.word;
        selector.add(g, x.b, {pre, suc}, DraftLogits::of({}, V, V, mode ? 2 : 1), lane, PLOUF_DRAFT_SAMPLING_MOST_SHARDS, 0.0F, mode ? &mtp : nullptr);
        auto buffers = x.batch.buffers;
        if (mode == 2) {
          // The same mix, drawn at temperature 1: the law a forgotten correction would test.
          DraftSelectorBuffers f = x.b; f.treeTokens = x.junkTok; f.trees = x.junkTree; f.treeScores = x.junkScore; f.treeSizes = x.junkSize; f.treeDraws = x.junkDraw; f.treeCaps = x.junkCap; f.treeNext = x.fakeNext;
          std::vector<DraftTreeLane> plain = lane; plain[0].temperature = 1.0F; selector.add(g, f, {pre, suc}, DraftLogits::of({}, V, V, 2), plain, PLOUF_DRAFT_SAMPLING_MOST_SHARDS, 0.0F, &mtp);
          buffers.treeNext = x.fakeNext;
        }
        DraftSelector::addVerifyRows(g, x.b, step);
        sampling.addVerify(g, policies, buffers, step, StopTokens{1, 2}, {table, tableRows});
        sampling.addAcceptance(g, x.acc, step, limits, StopTokens{1, 2});
      }
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      for (auto &x : u) {
        const uint32_t kept = *static_cast<const uint32_t *>(x.acc.retainedCounts.contents()); const auto *o = static_cast<const uint32_t *>(x.acc.outputTokens.contents());
        require(o[0] < V && kept >= 1 && kept <= kRows, "a run kept nothing"); ++racine[o[0]]; for (uint32_t i = 1; i < kept; ++i) { require(o[i] < V, "token"); ++suite[o[i]]; }
      }
    }
  }
};
} // namespace
int main(int argc, char **argv) {
  try {
    const auto S = lit(argv[2]); const uint64_t N = std::stoull(argv[3]); MetalBackend backend(argv[1]); Banc b(backend); std::mt19937_64 r(99);
    const int only = argc > 4 ? std::atoi(argv[4]) : -1; std::cout << std::fixed;
    struct Cas { const char *nom; uint32_t mode; double move; }; const Cas cas[] = {{"plouf", 0, 0}, {"mode30", 1, 0}, {"non-corrige", 2, 0}, {"deplace-1%", 3, .01}, {"deplace-3%", 3, .03}};
    for (int c = 0; c < 5; ++c) {
      if (only >= 0 && c != only) continue;
      for (size_t i = 0; i < S.size(); ++i) {
        std::vector<uint64_t> a, q; std::vector<double> p; b.mesure(S[i], cas[c].mode, cas[c].move, N, 1000 * c + i + 1, a, q, p); const Bilan x = bilan(a, p, r), y = bilan(q, p, r);
        std::cout << cas[c].nom << " " << i << " racine n " << x.n << " tv% " << std::setprecision(4) << 100 * x.tv << " hasard% " << 100 * x.bruit << " haut% " << 100 * x.haut << " js " << std::scientific << x.js << std::fixed << " | suite n " << y.n << " tv% " << 100 * y.tv << " hasard% " << 100 * y.bruit << " haut% " << 100 * y.haut << " js " << std::scientific << y.js << std::fixed << std::endl;
      }
    }
  } catch (const std::exception &e) { std::cerr << "ECHEC " << e.what() << "\n"; return 1; }
}
