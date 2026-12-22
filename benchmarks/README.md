# Plouf 0.5.1 — mesures de décodage

Les outils se trouvent désormais dans `benchmarks/`. Le lanceur est `./plouf`
et le port par défaut est 8050. Les optimisations internes de la 0.5
s’appliquent à tous les essais. Le mode `base` désigne la 0.5 sans les options
expérimentales. Il faut relancer la 0.4 séparément pour comparer les versions.

## 0.5.1 — calibration de démarrage

La table des coûts guide le nombre de lignes vérifiées à chaque cycle. La 0.5.0
prenait la médiane de trois passes, comptait le premier cycle à froid et gardait
la table pour les démarrages suivants en ne contrôlant que le pas de 16 lignes.
Un démarrage perturbé pouvait donc fausser tous les suivants. Avec une seule
voie, la 0.5.1 :

- exécute un cycle à blanc avant chaque passe ;
- garde trois mesures quand elles s’accordent à 3 % près, et reprend jusqu’à
  sept mesures les seuls points suspects : mesures dispersées, coût qui baisse
  quand les lignes augmentent, saut de 8 à 9 lignes supérieur à 8 %, écart de
  plus de 3,5 % avec les points voisins ;
- retient le milieu des trois mesures les plus rapides d’un point repris, car
  les autres tâches du Mac ne font qu’ajouter du temps ;
- contrôle tous les points au démarrage suivant et reprend ceux dont le coût
  gardé dépasse de 4 % le temps actuel ;
- marque un point resté douteux pour que les démarrages suivants le reprennent,
  trois démarrages au plus.

Les journaux contiennent `suspect points timed again` et `Decode step
calibration of 1 lane`. `PLOUF_RECALIBRATE=1` force une calibration complète.
`PLOUF_RECALIBRATE=0` utilise la table gardée sans la contrôler, pour comparer
plusieurs essais avec la même table.

`PLOUF_ADAPTIVE=1` affine les coûts pendant l’écriture. La part commune à tous
les cycles est séparée du coût propre à chaque nombre de lignes, le coût de
l’historique est estimé à part, et chaque correction est limitée à ±10 %. Un
cycle ralenti de plus de 15 % est ignoré. Un choix sur 64 essaie un nombre de
lignes délaissé mais presque aussi bon. Après une longue période calme, les
points douteux de la table gardée sont remplacés par les coûts appris. Avec
`PLOUF_STATS=1`, le champ `plouf.calibration` de `/status` donne par ligne
`base_ms`, `correction_ms` (part commune comprise) et `samples`, ainsi que
`common_correction_ms`, `retimed_points`, `doubtful_points` et `disturbed_share`.
Ce mode remplace l’ancienne correction de la 0.2, bornée à ±5 %.

Le simulateur compare les méthodes sans modèle. Il part de 16 tables réelles,
mais le bruit et les textes sont supposés : ses pourcentages classent des
méthodes et ne prédisent pas le débit.

```sh
c++ -O3 -std=c++20 -Iruntime benchmarks/calibration_sim.cpp runtime/model/StepCosts.cpp -o /tmp/plouf-sim && /tmp/plouf-sim
c++ -std=c++20 -Iruntime benchmarks/calibration_test.cpp runtime/model/StepCosts.cpp -o /tmp/plouf-calibration && /tmp/plouf-calibration
```

## Mesures CPU

Médianes de sept exécutions alternées par version sur Linux x86-64, compilées
avec GCC en C++20 et `-O3`. Les sommes de contrôle sont identiques dans les
deux versions. Les entrées sont synthétiques.

| Temps par opération | 0.4.0 | 0.5.0 | Réduction |
| --- | ---: | ---: | ---: |
| Indexer quatre tokens et rechercher un consensus | 1 163 ns | 843 ns | 28 % |
| Choisir les lignes à vérifier sur une voie | 295 ns | 22 ns | 92 % |
| Enregistrer un cycle, réajustements périodiques inclus | 40,8 µs | 19,2 µs | 53 % |

La troisième mesure alterne initialement les deux politiques puis utilise
seulement le décodage glouton. La 0.5 évite de réajuster l’autre courbe tant
qu’elle ne reçoit aucune observation. Ces gains représentent des microsecondes
sur des cycles de plusieurs dizaines de millisecondes. Ils ne prédisent pas
le gain en tok/s avec Metal.

Pour reproduire sur la 0.5 depuis la racine du dépôt sous zsh ou bash :

```sh
c++ -O3 -std=c++20 -Iruntime benchmarks/cpu_bench.cpp \
  runtime/model/{StepCosts,VerifyBudget,LookupProposals}.cpp -o /tmp/plouf-cpu
/tmp/plouf-cpu
c++ -O3 -std=c++20 -Iruntime benchmarks/equivalence_test.cpp \
  runtime/model/{StepCosts,LookupProposals}.cpp -o /tmp/plouf-equivalence
/tmp/plouf-equivalence
```

Pour reproduire la référence, utiliser le moteur du commit `23a2ee62` avec
le fichier de mesure du commit `8446c786`, qui précède le renommage des
espaces de noms C++. Les tests d’équivalence comparent les propositions à
une recherche exhaustive sur 56 000 mises à jour et contrôlent les prix après
mesure, restauration et remise à zéro.

## Plouf 0.4.0 — recherche multi-occurrences

Pour comparer le Lookup
d’origine à la version multi-occurrences, quitter le serveur Plouf et lancer
depuis le dépôt sur le Mac avec Xcode, Metal et Python 3.12 à 3.14 :

```sh
python3 benchmarks/calibrate.py --out essai.jsonl --profiles code agent --runs 3
python3 benchmarks/calibrate.py --out retour.jsonl --profiles code agent --runs 3 --reverse
```

Le réglage par défaut du **benchmark** compare base et multi. Pour isoler
les interactions, passer `--compare adaptive multi combined`. Le serveur
reste en mode d’origine sans variables. Pour un lancement manuel, ajouter
`PLOUF_MULTI=1 PLOUF_STATS=1` à la commande ci-dessous. Le mode combined
ajoute `PLOUF_ADAPTIVE=1`. Une modification requiert un redémarrage.

La recherche conserve le meilleur suffixe du trie et examine jusqu’à trois
autres occurrences de même longueur dont la fin est parmi les 4096 derniers
tokens. À partir de trois occurrences, un vote par position garde les chemins
qui partagent le préfixe gagnant, avec priorité au plus récent à égalité.
Une seule continuation réelle rejoint l’arbre habituel. Aucun index partagé
entre requêtes. Le budget de réflexion et la grammaire restent prioritaires.
Dans chaque essai, lookup_attempts compte les propositions Lookup non vides
et lookup_changes celles qui changent par rapport au trie, avant sélection.
Si ce dernier compteur reste nul, la comparaison ne teste aucun changement
de continuation. Les débits et la qualité restent à vérifier sur Mac.

## Plouf 0.2.0 — calibration expérimentale du décodage

Base amont 1.9.1. Sur Mac, quitter le serveur de l’application et utiliser
le lanceur de cette branche avec Python 3.12 à 3.14 et Xcode avec Metal.
Depuis la racine du dépôt, lancer la référence avec 0 puis relancer avec 1
après Ctrl+C. Le réglage est lu à la création du moteur.

```sh
PLOUF_ADAPTIVE=0 ./plouf serve \
  --model local/Qwen4-35B-A3B-oQ3h-mtp \
  --model-dir "$HOME/.omlx/models/Jundot/Qwen4-35B-A3B-oQ3h-mtp" \
  --max-memory 24G --max-context 256K --max-concurrent-requests 1 --verify-rows auto
```

Dans un autre terminal, exécuter le benchmark ci-dessous pour chaque lancement.
Comparer les médianes par profil. Répéter en ordre inverse pour contrôler la chauffe.
Sans variable ou avec 0, la sélection d’origine est conservée.

[StepCosts](../runtime/model/StepCosts.cpp) corrige les coûts des MoE résidents
en mode auto avec une seule voie configurée, sur toute puce compatible.
La méthode de correction est celle décrite plus haut depuis la 0.5.1.
Le débit peut baisser et les sorties peuvent varier avec le nombre de lignes.
Aucun gain matériel validé.

Test ciblé sans GPU depuis la racine du dépôt :

```sh
c++ -std=c++20 -Iruntime benchmarks/adaptive_test.cpp runtime/model/StepCosts.cpp -o /tmp/plouf-test && /tmp/plouf-test
```

## Reproduire sur Mac mini M6 32 Go

Garder le même modèle Jundot Qwen4-35B-A3B-oQ3h-mtp, 24 Go de budget,
262144 tokens configurés, une requête simultanée, même mode énergie et vision.
Démarrer le serveur sur le port 8050, fermer les clients automatiques puis lancer
depuis la racine du dépôt avec Python 3.

```sh
python3 benchmarks/bench.py --bench
```

Deux profils courts (code et prose), chacun avec un échauffement et cinq
générations à température zéro, plafonnées à 512 tokens. Le cache de préfixes
reste chaud. La médiane utilise les différences des compteurs de décodage
de /status, hors préremplissage. Vérifier les longueurs de sortie et répéter
en ordre inverse si le gain est faible. Ce test ne mesure ni la qualité ni
les performances à contexte plein. Les réponses et chemins locaux ne sont
pas enregistrés. Pour deux captures d'une même instance, dans l'ordre temporel :

```sh
python3 benchmarks/bench.py --files avant.json apres.json
python3 -m unittest discover -s benchmarks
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

## 0.2.1 — mesures par source

Ajouter `PLOUF_STATS=1` devant la commande de lancement avec une seule voie.
Le champ `plouf` de /status cumule les arbres depuis le démarrage. Le benchmark
soustrait les compteurs entre deux lectures. Chaque ligne après l’ancre est
classée une fois dans draft, lookup, both (accord sur le chemin), grammar,
cutoff ou unknown. proposed compte les nœuds de l’arbre sélectionné avant
vérification, pas tous les logits. verified compte les lignes examinées et
accepted celles retenues dans le chemin KV. Les fins forcées sont incluses ici,
contrairement au compteur global. Les indices de sources indiquent la profondeur.
widths indexe les cycles par largeur réelle, ancre comprise. phases distingue
0 ordinaire, 1 réflexion sous budget, 2 masque de grammaire, 3 les deux.
Une réflexion sans budget peut figurer en 0. Le masque seul ne distingue pas
JSON et outils. Les durées sont celles des commandes de décodage, arrondies
vers le haut pour les percentiles, avec un dernier intervalle au-delà de 255 ms.

## 0.3 — comparaison automatique sur Mac

Arrêter Plouf, puis depuis la racine du dépôt, avec le modèle local ci-dessus :

```sh
python3 benchmarks/calibrate.py --out premier.jsonl
python3 benchmarks/calibrate.py --out retour.jsonl --reverse
```

Le script démarre et arrête ses propres serveurs sur le port 8050, contrôle
la présence de la télémétrie et du mode demandé, puis compare les médianes
à paramètres identiques. Chaque ligne du fichier contient un essai sans le
texte de la réponse. Utiliser un nouveau nom à chaque fois. L’essai agent
est un prompt synthétique, sans exécution d’outil. Le plus rapide n’est
pas automatiquement activé. Vérifier la qualité et les longueurs avant adoption.

Options disponibles : `--port 8050`, `--model CHEMIN`, `--profiles code fr json agent`, `--compare adaptive all`,
`--runs 3`, `--dry-run` pour compter les requêtes. Ajouter `--grid` pour tester
0, 0.2, 0.4, 0.7 avec réflexion désactivée, libre ou limitée à 128 tokens.
Cela multiplie le nombre de requêtes par douze. Le plafond de sortie reste
512 tokens. Les comparaisons entre budgets ou températures changent la tâche.
