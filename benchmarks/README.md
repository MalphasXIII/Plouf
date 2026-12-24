# Bancs de mesure

[Retour à Plouf](../README.md) · [Résultats](../docs/performance.md) · [Règles de mesure](../CONTRIBUTING.md#règles-de-mesure)

Ces outils comparent des réglages sur son propre Mac. Fermer d'abord les autres applications et les clients
qui interrogent le serveur, brancher le Mac, et ne lancer qu'un moteur à la fois.

## Mesurer un serveur déjà lancé

```sh
python3 benchmarks/bench.py --bench
```

Deux profils, code et prose, avec un échauffement et cinq réponses de 512 jetons au plus, à température 0.
Le débit vient des compteurs de `/status`, hors lecture du prompt. Ce test est rapide mais limité : il ne
dit rien de la température 1, de la qualité ni des longs contextes.

Pour comparer deux états d'un même serveur :

```sh
python3 benchmarks/bench.py --files avant.json apres.json
```

## Comparer des réglages

Arrêter Plouf : le script lance et arrête ses propres serveurs sur le port 8050.

```sh
python3 benchmarks/calibrate.py --out aller.jsonl
python3 benchmarks/calibrate.py --out retour.jsonl --reverse
```

Le deuxième passage, en ordre inverse, révèle l'effet de la chauffe. Chaque ligne du fichier est un essai,
sans le texte de la réponse.

| Option | Effet |
|---|---|
| `--compare multi adaptive combined all` | Réglages à comparer à la base |
| `--profiles code fr json agent` | Types de textes |
| `--runs 3` | Répétitions |
| `--grid` | Ajoute les températures 0, 0,2, 0,4 et 0,7 et trois modes de réflexion : douze fois plus de demandes |
| `--model CHEMIN`, `--port 8050` | Modèle et port |
| `--dry-run` | Compte les demandes sans les lancer |

**Attention avec la 0.5.4.** `calibrate.py` compare les réglages ordinaires. Avec Qwen4-35B-A3B oQ3h, les
réglages rapides l'emportent sur certains d'entre eux : lancer le script avec `PLOUF_FAST=0`.

## Comparer deux versions

Garder chaque version dans son dossier et alterner A, B, B, A, avec les mêmes textes et les mêmes graines.
`PLOUF_COSTS_KEY=nom` leur fait partager la même table de coûts. Ne pas réutiliser les chiffres d'un autre jour.

## Rejouer des cycles

`PLOUF_RECORD=fichier` enregistre chaque cycle, avec ses mots proposés et leurs estimations.
`replay.py` y compare des façons de choisir combien de mots vérifier, sans GPU :

```sh
python3 benchmarks/replay.py cycles.jsonl essais.json "1:8:24.1 8:8:32.1 16:8:38.3"
```

`essais.json` est une liste de textes, chacun avec `texte`, `pense` et ses cycles de `debut` à `fin`. Le
dernier argument donne la durée d'un cycle, `places:_:millisecondes`.

Le résultat est une simulation : il classe des idées, il ne prédit pas le débit. Le fichier contient les
mots des conversations enregistrées.

## Lire les statistiques

Avec `PLOUF_STATS=1` et une seule requête à la fois, le champ `plouf` de `/status` cumule depuis le démarrage :

| Champ | Sens |
|---|---|
| `proposed`, `verified`, `accepted` | Mots de l'arbre choisi, mots vérifiés, mots gardés |
| sources | `draft`, `lookup`, `both`, `grammar`, `cutoff`, `unknown` : d'où vient chaque mot, par profondeur |
| `widths` | Nombre de cycles par largeur, mot déjà connu compris |
| `phases` | 0 ordinaire, 1 réflexion sous budget, 2 grammaire, 3 les deux |
| `calibration` | Coût de chaque largeur et corrections apprises |

## Tests sans GPU ni modèle

Depuis la racine du dépôt :

```sh
python3 -m unittest discover -s benchmarks
c++ -O3 -std=c++20 -Iruntime benchmarks/cpu_bench.cpp \
  runtime/model/{StepCosts,VerifyBudget,LookupProposals}.cpp -o /tmp/plouf-cpu && /tmp/plouf-cpu
c++ -O3 -std=c++20 -Iruntime benchmarks/equivalence_test.cpp \
  runtime/model/{StepCosts,LookupProposals}.cpp -o /tmp/plouf-equivalence && /tmp/plouf-equivalence
c++ -std=c++20 -Iruntime benchmarks/calibration_test.cpp \
  runtime/model/StepCosts.cpp -o /tmp/plouf-calibration && /tmp/plouf-calibration
c++ -O3 -std=c++20 -Iruntime benchmarks/calibration_sim.cpp \
  runtime/model/StepCosts.cpp -o /tmp/plouf-sim && /tmp/plouf-sim
```

Le simulateur de calibration part de 16 tables réelles, mais son bruit et ses textes sont supposés.

La version 0.5.0 a réduit ces coûts CPU, mesurés sur Linux x86-64 avec des entrées synthétiques :

| Temps par opération, moins = mieux | 0.4.0 | 0.5.0 |
|---|---:|---:|
| Chercher un passage déjà écrit | 1 163 ns | 843 ns |
| Choisir les mots à vérifier | 295 ns | 22 ns |
| Enregistrer un cycle | 40,8 µs | 19,2 µs |

Ce sont des microsecondes sur des cycles d'environ 30 ms : aucun effet visible sur la vitesse d'écriture.
