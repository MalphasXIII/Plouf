# Plouf 0.1.0 — audit et mesures

Base Splash 1.9.1, commit 4250b866. Le moteur reste inchangé pour établir la référence.

## Reproduire sur Mac mini M6 32 Go

Garder le même modèle Jundot Qwen4-35B-A3B-oQ3h-mtp, 24 Go de budget,
262144 tokens configurés, une requête simultanée, même mode énergie et vision.
Démarrer le serveur sur le port 8000, fermer les clients automatiques puis lancer
depuis la racine du dépôt avec Python 3.

```sh
python3 plouf/bench.py --bench
```

Deux profils courts (code et prose), chacun avec un échauffement et cinq
générations à température zéro, plafonnées à 512 tokens. Le cache de préfixes
reste chaud. La médiane utilise les différences des compteurs de décodage
de /status, hors préremplissage. Vérifier les longueurs de sortie et répéter
en ordre inverse si le gain est faible. Ce test ne mesure ni la qualité ni
les performances à contexte plein. Les réponses et chemins locaux ne sont
pas enregistrés. Pour deux captures d'une même instance, dans l'ordre temporel :

```sh
python3 plouf/bench.py --files avant.json apres.json
python3 -m unittest discover -s plouf
```

## Audit et essais isolés

1. [Vérification](../runtime/model/StepCosts.hpp) — le coût MoE est interpolé
   entre les extrémités de chaque classe de lignes. [VerifyBudget](../runtime/model/VerifyBudget.cpp)
   ajuste déjà les probabilités d’acceptation. Comparer le réglage auto à
   `--verify-rows all` sur deux démarrages identiques. Garder auto comme référence.
   Une meilleure acceptation seule ne garantit aucun gain. Les sorties peuvent varier.
2. [PLE](../runtime/model/ModelSizing.cpp) — le partage automatique se base sur
   128 K tokens. Revenir à la vérification auto et comparer le cache automatique à
   `--ple-memory 512M`. Contrôler que streamed_experts reste nul et que la capacité
   de contexte reste identique. Le temps de préparation peut chevaucher le GPU.
3. [Metal](../runtime/metal/DeviceCapabilities.hpp) — Apple11 possède déjà un profil
   à 12 cœurs. [Jundot](../docs/models.md) utilise DFlash2 et des poids trellis
   mêlés à des couches MLX. Profiler [trellis_moe](../runtime/metal/kernels/shared/trellis_moe.metal)
   avec Instruments sur le Mac avant de changer les tuiles. Vérifier les kernels
   réellement sélectionnés pour les petits lots de vérification.
