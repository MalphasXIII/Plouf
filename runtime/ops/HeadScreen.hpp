#pragma once
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"
#include <memory>
#include <span>
#include <string>

namespace plouf::ops {
// La tete de vocabulaire en deux temps (essai de nuit, PLOUF_HEAD_SCREEN=candidats[:groupe[:marge]], eteinte sans la
// variable) : logits a 2 bits de tout le vocabulaire, puis valeurs exactes des candidats, ecrites a leur place.
class HeadScreen final {
public:
  // Nul sans la variable ; `energy` : fichier de 2048 fp32, l'energie moyenne de chaque entree (PLOUF_HEAD_ENERGY).
  [[nodiscard]] static std::unique_ptr<HeadScreen> make(metal::MetalBackend &backend, const Projection &head);
  // Celui de la tete du modele, construit une fois.
  [[nodiscard]] static std::shared_ptr<HeadScreen> shared(metal::MetalBackend &backend, const Projection &head);
  // Le crible des seules lignes `tokens`, dans cet ordre, sur la meme copie exacte ; `capacity` candidats.
  [[nodiscard]] std::unique_ptr<HeadScreen> rowsOf(metal::MetalBackend &backend, std::span<const uint32_t> tokens,
                                                   uint32_t capacity) const;
  void add(metal::CommandGraph &graph, const metal::MetalBackend &backend, const Linear &linear, LinearBuffers buffers,
           const Projection &head, uint32_t rows, metal::MetalBuffer laneRows = {}, uint32_t lanes = 0) const;

  // PLOUF_HEAD_DRAW=1 : ce que le tirage lit des candidats du dernier pas encode, dont les logits sont `logits` ; il le
  // prend une fois. Vide si ce pas n'a pas passe par le crible.
  struct Rows { metal::MetalBuffer rows, ids, grid; };
  [[nodiscard]] static Rows take(const metal::MetalBuffer &logits);

private:
  Projection coarse_;
  metal::MetalBuffer contiguous_, map_, bins_, rows_, ids_, values_, grid_, truth_;
  metal::MetalBuffer bounds_;
  uint32_t capacity_ = 2048;
  float margin_ = 5.0F;
  bool checked_ = true;
  void allocate(metal::MetalBackend &backend);
};
}  // namespace plouf::ops
