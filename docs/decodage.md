# Décodage rapide

[Retour à Plouf](../README.md)

Cette page décrit ce que Plouf ajoute au décodage spéculatif, et tous ses réglages.

## Le principe

Un grand modèle écrit un mot à la fois, et chaque mot demande de lire plusieurs Go de poids. Pour aller
plus vite, un petit modèle, le **brouillon**, propose plusieurs mots d'avance. Le grand modèle les
vérifie ensemble : il garde ceux qu'il aurait pu écrire et corrige le premier qui ne va pas. Un tour
complet s'appelle un **cycle**.

La vitesse tient donc en deux nombres : combien de mots un cycle fait gagner, et combien de temps il dure.

| M6, 12 cœurs, 48 textes, température 1 | Mots par cycle | Durée du cycle | Vitesse |
|---|---:|---:|---:|
| Plouf avec français, sans MTP (AF) | 3,041 | 29,98 ms | 101,41 tok/s |
| Avec MTP et français (MF) | 3,298 | 31,42 ms | 104,97 tok/s |
| Avec les têtes en deux temps (C4) | 3,298 | 29,17 ms | 113,07 tok/s |
| **Avec le seuil de 10 % : la 0.5.4 (S10)** | 3,075 | **26,96 ms** | **114,05 tok/s** |

## Les réglages rapides

`PLOUF_FAST`, allumé par défaut, pose toutes les variables ci-dessous quand trois conditions sont réunies :

- le modèle est `Jundot/Qwen4-35B-A3B-oQ3h-mtp`, reconnu à l'empreinte de sa configuration et de sa tête
  de vocabulaire ;
- le serveur est lancé avec `--max-concurrent-requests 1` ;
- aucun adaptateur de boucle n'est chargé.

Sinon, le serveur garde les [réglages ordinaires](#les-réglages-ordinaires). Le journal de démarrage dit
lequel des deux cas s'applique.

### 1. La couche MTP aide le brouillon

`PLOUF_MTP=30`, `PLOUF_SHARP=1.75`, `PLOUF_ROWS=8`

Le modèle contient une couche, dite MTP, entraînée à deviner le mot suivant. Plouf mélange à parts égales
son avis et celui du brouillon DFlash2 pour le premier mot proposé. `PLOUF_SHARP` corrige la confiance des
estimations. `PLOUF_ROWS` fixe à 8 les places d'un cycle, mot déjà connu compris.

Un arbre plus large contient davantage de bons mots, mais coûte plus qu'il ne rapporte : les 17 premières
façons de coupler MTP et brouillon n'ont rien gagné tant que la largeur n'était pas réglée à part.

#### La couche MTP réentraînée

`PLOUF_MTP_LAYER=32` (par défaut), `8` ou `0` ; menu **MTP layer** de la page web

La couche d'origine a appris à deviner le mot suivant en général. Dans Plouf, elle ne sert qu'à une chose :
corriger le premier mot du brouillon DFlash2. Elle a donc été réentraînée pour cela, sur 1 009 917 cycles
d'écriture de ce même modèle. Deux tailles de correction (LoRA, rang 8 et rang 32) ont été apprises à part,
puis fusionnées dans la couche.

- `server/qwen4-35b-oq3h-mtp-r8.safetensors` et `server/qwen4-35b-oq3h-mtp-r32.safetensors`, 38 Mo chacun,
  contiennent les 52 tenseurs modifiés. Ils prennent la place de ceux du modèle en mémoire ; les fichiers
  du modèle ne changent pas.
- `0` garde la couche d'origine, comme dans la 0.5.4.
- `PLOUF_MTP_WEIGHTS=/chemin/fichier.safetensors` charge un autre fichier. Le moteur refuse un tenseur qui
  n'est pas une partie du MTP du modèle, ou dont le type ou la forme diffère.
- Le grand modèle, le brouillon, le vocabulaire et la vérification sont inchangés.

Contrôle : pour chaque rang, le fichier donne le même texte que le modèle complet où la fusion a été écrite,
16 fois sur 16 (températures 0 et 1). D'une couche à l'autre, les textes diffèrent, car les cycles ne sont
plus découpés aux mêmes endroits.

### 2. Des mots français dans le brouillon

`PLOUF_FRENCH=1`, `PLOUF_FRENCH_LIST=server/french-tokens.bin`

Le brouillon ne note d'abord que 96 064 mots sur 248 320. Si l'un des 64 derniers mots écrits n'en fait
pas partie, il doit tout noter : 2,69 ms au lieu de 1,04. En français, cela arrivait souvent. Plouf ajoute
40 768 mots, surtout français, calculés seulement au besoin : +1,9 % ± 1,4 avec MTP, +4,0 % ± 2,1 sans.

### 3. Les têtes de vocabulaire en deux temps

`PLOUF_HEAD_SCREEN=2048:128:5`, `PLOUF_HEAD_ENERGY`, `PLOUF_HEAD_BOUNDS`, `PLOUF_DRAFT_SCREEN=1024`,
`PLOUF_HEAD_DRAW=1`

Choisir un mot demandait de noter les 248 320 mots du vocabulaire avec des poids à 6 bits. Plouf les
note d'abord avec une copie à 2 bits, garde au plus 2 048 candidats, et ne calcule en entier que
ceux-là. Le brouillon et la couche MTP ont aussi leur tri. Le poste passe de 3,72 à environ 1,8 ms par
cycle.

À 2 bits, les grandes notes rétrécissent, et différemment pour chaque mot. Chaque mot porte donc sa
propre correction et sa propre marge d'erreur, mesurées sur ce modèle : un mot est gardé sur le haut de
sa marge. C'est pourquoi ce réglage n'est jamais allumé pour un autre modèle.

Le moteur revient à la tête complète à température 0, avec `top_k` au-delà de 20, `min_p`, des pénalités
ou un format imposé.

### 4. Le seuil de 10 %

`PLOUF_FLOOR=0.10`

Une proposition estimée à moins de 10 % de chances n'est pas vérifiée. Le cycle fait un peu moins de
mots, mais il est nettement plus court. Le gain propre de ce seuil reste incertain : +0,54 %
[−0,62 ; +1,70] sur 288 paires.

### Ce que cela change aux textes

Rien à la règle qui choisit les mots : le grand modèle a toujours le dernier mot. Un texte tiré au hasard
peut différer d'un réglage à l'autre, comme il diffère d'une graine à l'autre.

| Contrôle | Résultat |
|---|---|
| Têtes en deux temps contre têtes complètes, 48 011 positions | écart de loi moyen 1,7 × 10⁻⁷, pire cas 2,3 × 10⁻⁶ |
| Textes du modèle avec et sans têtes en deux temps (C4 contre MF) | identiques 472 fois sur 480 |
| Seuil de 10 %, 39 000 mots | aucun biais visible, à ±1 point |
| Même demande répétée à température 0 | identique 16 fois sur 16 |

C'est une équivalence mesurée, pas une preuve mathématique.

## Folio : la table de Qwen 4 sur une seule page

À chaque cycle, Qwen 4 lit une cinquantaine de fiches d'une table de 12 Go restée sur le SSD. Un modèle
MLX coupe chaque fiche en trois morceaux. **Folio** en garde une copie où chaque fiche tient entière sur
une page du disque : une lecture au lieu de trois, et le GPU n'attend presque plus.

| 192 paires, tirages neufs | Vitesse | Durée du cycle |
|---|---:|---:|
| Plouf 0.6.0 (référence) | 110,28 tok/s | 27,163 ms |
| **Plouf 0.6.2, avec Folio** | **111,71 tok/s** | **26,816 ms** |

Gain : **+1,30 %** [+1,04 ; +1,49], et 192 textes identiques sur 192. Mesuré le 29 décembre 2026.

- **Réservé à Qwen4-35B-A3B au format MLX**, quand la table se lit sans le cache de macOS : c'est le cas
  par défaut sous 48 Go de mémoire.
- **Le prix : 12,9 Go sur le disque**, écrits une fois au premier démarrage, en 9 à 13 secondes. Folio ne crée
  rien s'il ne resterait pas 20 Go libres.
- **Le modèle n'est jamais modifié.** La copie est contrôlée à chaque démarrage. Au moindre doute, Plouf la
  refait ou lit le modèle comme avant.
- **Pour l'éteindre :** l'option « Folio » de l'app ou de la page web, qui efface aussi la copie. Pour un seul
  lancement : `PLOUF_FOLIO=0`.

Le principe est connu : ranger les données par fiche plutôt que par colonne, alignées sur les blocs du disque.

## Les réglages ordinaires

Ce sont ceux des autres modèles, ou de `PLOUF_FAST=0`.

| Variable | Défaut | Effet |
|---|---|---|
| `PLOUF_PRUNE` | `1` | Prévoit 12 places et laisse le GPU ne remplir que celles qui valent leur temps. +2,9 % ± 1,8 |
| `PLOUF_MULTI` | `1` | Suite proposée pour un passage déjà écrit : `0` la dernière, `1` la plus fréquente, `2` deux suites, `3` la plus fréquente et une autre |
| `PLOUF_SCORES` | `1` | Note plus finement les deuxièmes et troisièmes choix, au-dessus de température 0 |
| `PLOUF_SMOOTH` | `20` | Poids du dernier cycle, en %, dans le choix du nombre de mots à vérifier ; `100` éteint |
| `PLOUF_FUSE` | `1` | `1` réunit l'assemblage des experts et la normalisation, `2` le choix des experts, `3` les deux, `0` rien |
| `PLOUF_REREAD` | `1` | Relit la conversation après chaque réponse : 0,10 s au lieu de 0,44 avant le message suivant |
| `PLOUF_CONCURRENT` | `0` | Calculs GPU en parallèle. Cycle 0,5 % plus long, donc éteint |
| `PLOUF_ADAPTIVE` | `0` | Affine les coûts pendant l'écriture. −1,0 % ± 0,7 sur un Mac au repos, donc éteint |

`PLOUF_MULTI`, `PLOUF_SCORES` et `PLOUF_SMOOTH` réunis ne changent rien de mesurable : 0,0 % ± 0,9 sur
1 024 réponses. `PLOUF_FUSE`, `PLOUF_REREAD` et `PLOUF_CONCURRENT` s'appliquent aussi avec les réglages
rapides.

## La calibration de démarrage

Au démarrage, Plouf chronomètre des cycles de 1 à 16 places. Avec les réglages ordinaires, cette table
sert à choisir combien de mots vérifier. Chaque point est mesuré trois fois, et les points suspects
jusqu'à sept fois. Les démarrages suivants relisent la table et ne reprennent que les points qui ont changé.

`PLOUF_RECALIBRATE=1` refait tout, `0` prend la table gardée sans la contrôler, utile pour comparer
deux essais.

## Mesurer et observer

| Variable | Effet |
|---|---|
| `PLOUF_STATS=1` | Ajoute à `/status` la durée des cycles et l'origine de chaque mot accepté |
| `PLOUF_RECORD=fichier` | Écrit une ligne JSON par cycle, lue par `benchmarks/replay.py`. Contient les mots des conversations |
| `PLOUF_COSTS_KEY=nom` | Fait partager la même table de coûts à deux versions comparées |
| `PLOUF_ARMS`, `PLOUF_ARM_LOG` | Alterne plusieurs réglages d'un cycle à l'autre et note le résultat |
| `PLOUF_HEAD_CHECK=1` | Compare chaque tête en deux temps à la tête complète. Lent |

## Réglages d'essai

Ils existent pour la recherche. Aucun n'a apporté de gain confirmé, tous sont éteints.

| Variable | Essai |
|---|---|
| `PLOUF_MTP` autre que `30` | Autres façons de mélanger MTP et brouillon |
| `PLOUF_MTP_WIDTH` | Largeur de l'arbre décidée par une seule des deux sources |
| `PLOUF_MTP_SLEEP` | Mise en sommeil de la couche MTP |
| `PLOUF_LEAF` | Retrait des feuilles non rentables, à prix variable |
| `PLOUF_MOST_ROWS`, `PLOUF_CHILDREN` | Limites de taille de l'arbre |
| `PLOUF_HEAD_SHRUNK` | Tri à 2 bits sans redressement des notes. À éviter |
| `PLOUF_PRELOAD` | Préchargement des poids. Sans effet mesurable |
| `PLOUF_SHARED_AHEAD` | Expert partagé en tête des tuiles |
| `PLOUF_FINAL_DUMP`, `PLOUF_HIDDEN_DUMP` | Écrivent les états internes dans un fichier, qui grossit vite |

`PLOUF_FLOOR` et `PLOUF_LEAF` demandent `PLOUF_ROWS`. `PLOUF_MTP` demande une seule requête à la fois et
un modèle Qwen4 en safetensors qui contient sa couche MTP.

## Où est le code

| Partie | Fichiers |
|---|---|
| Reconnaissance du modèle et réglages rapides | [`server/tuned.py`](../server/tuned.py), [`server/engine_options.py`](../server/engine_options.py) |
| Têtes en deux temps | [`runtime/ops/HeadScreen.cpp`](../runtime/ops/HeadScreen.cpp), [`head_screen.metal`](../runtime/metal/kernels/decode/head_screen.metal) |
| Mélange MTP et brouillon | [`runtime/ops/DraftSelector.cpp`](../runtime/ops/DraftSelector.cpp), [`sampling.metal`](../runtime/metal/kernels/decode/sampling.metal) |
| Mots français | [`runtime/model/DFlashDraft.cpp`](../runtime/model/DFlashDraft.cpp) |
| Coûts et choix des places | [`runtime/model/StepCosts.cpp`](../runtime/model/StepCosts.cpp), [`VerifyBudget.cpp`](../runtime/model/VerifyBudget.cpp) |
| Relecture anticipée | [`server/reread.py`](../server/reread.py) |
