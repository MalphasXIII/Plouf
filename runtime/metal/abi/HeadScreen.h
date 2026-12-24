#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif
// Tete de vocabulaire en deux temps (essai de nuit) : un crible a 2 bits sur tout le vocabulaire, puis la valeur
// exacte des candidats. Les logits du crible sont ranges en bacs de 1/PLOUF_SCREEN_STEPS a partir de PLOUF_SCREEN_LOWEST.
#define PLOUF_SCREEN_SHARDS 64
#define PLOUF_SCREEN_BINS 1024
#define PLOUF_SCREEN_STEPS 16
#define PLOUF_SCREEN_LOWEST (-16)
#define PLOUF_SCREEN_MOST 4096
#define PLOUF_SCREEN_ROW_BYTES 1664
struct PloufScreenParams {
  uint32_t vocabulary;
  uint32_t capacity;   // candidats au plus par ligne
  uint32_t rows;
  uint32_t top;        // rang dont la valeur exacte doit depasser le seuil de la marge
  uint32_t mapped;     // 1 : les colonnes sont celles d'une liste de mots (tampon map)
  float margin;        // en ecarts types de l'erreur du crible
  uint32_t bounded;    // 1 : les mots se rangent par leur borne haute (tampon bounds)
  uint32_t lanes;      // files dont lane_rows borne les lignes reelles, ou 0
};
// Par ligne : le nombre de candidats, le seuil du crible, puis le controle.
struct PloufScreenRow {
  uint32_t count;
  float threshold;
  float least;         // la top-ieme valeur exacte
  float deviation;     // ecart type mesure de l'erreur du crible sur les candidats
  uint32_t failed;     // 1 : marge insuffisante
  uint32_t total;      // cumul des lignes controlees
  uint32_t failures;   // cumul des echecs
};
