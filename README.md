# Plouf 0.5.4

Moteur d’inférence local pour Mac Apple Silicon. Cette branche optimise le décodage
spéculatif avec une requête à la fois et permet de comparer plusieurs réglages
sur le même modèle. Elle réutilise le brouillon DFlash2 du modèle.

## Démarrage sur Mac

Il faut macOS 27 ou ultérieur, Python 3.12 à 3.14 et Xcode 26 ou ultérieur
avec un compilateur Metal 4 compatible avec `uint4b_format`.
Voir les [prérequis de compilation](docs/README.md).

Pour garder une ancienne version intacte, exécuter depuis son dépôt Git
dans un terminal où le serveur est arrêté, avec un dossier de destination libre.

```sh
git fetch origin
git worktree add --detach ../Plouf-0.5.4 origin/plouf/0.5.4
cd ../Plouf-0.5.4
./plouf --version
make -j4
```

Pour une première installation, utiliser `git clone -b plouf/0.5.4 https://github.com/MalphasXIII/Plouf.git Plouf-0.5.4`
puis `cd Plouf-0.5.4` et `make -j4`. Cette version est distribuée sous forme de sources.

### Qwen4 local sur un Mac mini de 32 Go

```sh
PLOUF_STATS=1 ./plouf serve \
  --model local/Qwen4-35B-A3B-oQ3h-mtp \
  --model-dir "$HOME/.omlx/models/Jundot/Qwen4-35B-A3B-oQ3h-mtp" \
  --max-memory 24G --max-context 256K \
  --max-concurrent-requests 1 --verify-rows auto
```

Le premier lancement peut télécharger le brouillon. Une fois le serveur prêt,
ouvrir [Plouf](http://127.0.0.1:8050) ou vérifier son état avec
`curl -fsS http://127.0.0.1:8050/status`. Pour un client compatible OpenAI
comme Hermes, utiliser `http://127.0.0.1:8050/v1`. Arrêter le serveur avec Ctrl+C.

Le port par défaut est **8050**. Pour conserver le port 8000, ajouter `--port 8000`
quand il est libre. Les variables commencent par `PLOUF_`, y compris `PLOUF_API_KEY`.
Reconfigurer la clé si nécessaire. L’application s’appelle `Plouf.app` et utilise
`~/Library/Application Support/Plouf`. Les fichiers locaux du modèle restent à leur
emplacement. Le cache Hugging Face peut être partagé. Éviter de charger deux
modèles de 24 Go en parallèle sur une machine de 32 Go.

## Performance

### Réglages rapides de la 0.5.4

Avec `Jundot/Qwen4-35B-A3B-oQ3h-mtp`, le brouillon DFlash2 et `--max-concurrent-requests 1`,
le serveur allume de lui-même les réglages mesurés les plus rapides et l'écrit au démarrage
(`Fastest measured settings · on`). Rien à régler. Ils réunissent :

- la couche MTP du modèle, mélangée au brouillon DFlash2 (`PLOUF_MTP=30`, `PLOUF_SHARP=1.75`,
  `PLOUF_ROWS=8`) ;
- les mots français ajoutés au vocabulaire du brouillon (`PLOUF_FRENCH=1`) ;
- des têtes de vocabulaire en deux temps : un tri à 2 bits sur tous les mots, puis le calcul
  complet sur les seuls candidats (`PLOUF_HEAD_SCREEN`, `PLOUF_DRAFT_SCREEN`, `PLOUF_HEAD_DRAW`) ;
- les propositions estimées à moins de 10 % ne sont pas vérifiées (`PLOUF_FLOOR=0.10`).

Mesures sur un M6 à 12 cœurs GPU et 32 Go, macOS 27.2, température 1, top_p 0,95, top_k 20,
une requête à la fois, configurations entrelacées :

| Comparaison | Vitesse d'écriture | Écart (IC à 95 %) | Paires |
|---|---|---|---|
| Splash 1.9.0 → Plouf 0.5.4 | 97,8 → 113,8 tok/s | **+15,2 %** [+12,5 ; +17,9] | 192 |
| Plouf avec MTP et français, sans les têtes en deux temps ni le seuil | 105,0 → 114,1 tok/s | +8,0 % [+6,6 ; +9,5] | 192 |

La vitesse dépend du texte : contre Splash 1.9.0, 89,7 tok/s contre 70,9 en français et
147,5 contre 130,0 sur du code. Plouf a été plus rapide 166 fois sur 192.

Limites :

- le tri à 2 bits peut en principe écarter un mot. Aucun écart de loi n'a été vu sur 39 000 mots,
  ce qui est une équivalence mesurée et non une preuve ;
- le tri a été étalonné sur ce modèle précis. Le serveur le reconnaît par l'empreinte de sa
  configuration et de sa tête de vocabulaire ; tout autre modèle garde les réglages ordinaires ;
- à température 0, avec top_k au-delà de 20, min_p, des pénalités ou un format imposé, le moteur
  revient à la tête complète ;
- compter environ 1 Go de mémoire de plus, et 9 ms de plus avant le premier mot d'un prompt court ;
- la qualité des textes est celle du modèle : à l'aveugle, un juge automatique a préféré Splash
  9 fois et Plouf 7 fois sur 16.

`PLOUF_FAST=0`, ou **Fastest measured settings** dans la page web, les éteint tous. Une
variable `PLOUF_*` donnée au lancement l'emporte toujours sur la valeur correspondante.
Les réglages décrits ensuite sont ceux des autres modèles, ou de `PLOUF_FAST=0` : les réglages
rapides choisissent eux-mêmes `PLOUF_SMOOTH`, `PLOUF_SCORES` et `PLOUF_MULTI`.

### Réglages ordinaires

Contre Splash 1.9.1, Qwen4-35B-A3B oQ3h avec DFlash2 écrit 3,0 % ± 1,7 plus vite (96 paires de
réponses à température 1, M6 à 12 cœurs, 109,8 contre 107,3 tok/s), avec la même vitesse de lecture.

La 0.5.4 vise macOS 27 et réunit l'assemblage des experts et la normalisation suivante
(`PLOUF_FUSE=0` pour les séparer). Les calculs GPU se suivent dans l'ordre de Metal :
les encoder en parallèle (`PLOUF_CONCURRENT=1`, le choix de la 0.5.3) allongeait le cycle
d'écriture de 0,5 % sur un M6 à 12 cœurs, sans effet sur la lecture.

`PLOUF_SMOOTH=20` choisit combien de mots proposés vérifier d'après la moyenne des
dernières propositions, où la plus récente pèse 20 %, au lieu de la plus récente seule.
Avec le tri (`PLOUF_PRUNE`, allumé), c'est le rythme d'écriture qui est lissé : chaque cycle
pèse 5 % × 20 % dans la moyenne qui fixe la note à atteindre. `PLOUF_ADAPTIVE=1` mesure
alors en écrivant le temps que prend une place, entre 0,5 et 2 fois celui du démarrage.
Sur un Mac au repos, 1 024 réponses : lissage à 20 % +0,4 % ± 0,7, `PLOUF_ADAPTIVE=1`
−1,0 % ± 0,7, éteint.

Le serveur allume trois réglages par choix de conception : `PLOUF_SMOOTH=20`,
`PLOUF_SCORES=1` et `PLOUF_MULTI=1` (la suite la plus fréquente). Ensemble, sur 1 024
réponses, ils changent la vitesse de 0,0 % ± 0,9 : ni gain ni perte mesurés.

Un cycle prévoit 12 places et laisse le GPU n'y mettre que les mots
proposés dont la note vaut le temps d'une place, d'après les propositions du cycle en
cours et non du précédent. Une place vide ne coûte presque rien : le cycle de 4 mots
prend 29,3 ms avec 4 places et 29,7 ms avec 12. Gain mesuré : 2,9 % ± 1,8 à
température 1 (`PLOUF_PRUNE=0` pour l'éteindre). `PLOUF_SCORES=1` tient compte, dans la
note d'un deuxième ou troisième choix, de ce que les premiers ont laissé (température
au-dessus de 0). Une requête à la fois.

`PLOUF_RECORD=fichier` enregistre chaque cycle, une ligne JSON par cycle, avec 16 lignes
vérifiées ; `benchmarks/replay.py` y compare des façons de choisir ce nombre.

Après chaque réponse, Plouf relit la conversation telle que l'application la renverra au
message suivant ; la requête d'une autre conversation interrompt cette lecture. Avec
réflexion, l'attente avant le deuxième message passe de 0,44 à 0,10 s sur des
conversations de 1 450 tokens (`PLOUF_REREAD=0` pour l'éteindre).

Le bouton **Engine options** de la page web règle ces options et relance le moteur.
Les choix sont gardés dans `engine-options.json`, avec les données de Plouf ; une
variable `PLOUF_*` donnée au lancement l'emporte et verrouille son option.
`PLOUF_MULTI=2` propose deux suites d'un passage déjà écrit au lieu d'une, `3` la plus
fréquente et une autre.

La 0.5.1 améliore la calibration de démarrage avec une requête à la fois. Le
moteur chronomètre des cycles de 1 à 16 lignes et s’en sert pour choisir combien
de mots proposés vérifier. Chaque point est mesuré trois fois, et jusqu’à sept
fois pour les seuls points suspects. Un démarrage suivant contrôle toute la
table et ne reprend que les points trop chers. `PLOUF_ADAPTIVE=1` affine ensuite
les coûts pendant l’écriture ; ce réglage reste désactivé par défaut. Sur un Mac au
repos, il ralentit l’écriture de 1 %. Voir [les détails](benchmarks/README.md).

La 0.5 réduit les allocations et les calculs répétés lors du choix des lignes
à vérifier. Elle ne réajuste que les courbes d’acceptation qui ont reçu de
nouvelles observations. En mode `PLOUF_MULTI=1`, un index de 8 Kio par
séquence relie les occurrences du même triplet de tokens.

Une fois le serveur lancé, exécuter dans un second terminal à la racine du dépôt
`python3 benchmarks/bench.py --bench`. Pour comparer les versions, répéter sur
l’ancienne version avec son propre script et les mêmes options, un serveur
à la fois. Une fenêtre configurée à 256 K ne signifie pas que le prompt de
test la remplit. Le gain en tok/s sur M6 reste à mesurer.

Les [mesures CPU et essais sur Mac](benchmarks/README.md) détaillent le
protocole. `PLOUF_ADAPTIVE=1` est facultatif et désactivé par défaut. `PLOUF_STATS=1` ajoute la télémétrie à `/status`.

## Documentation

[Serveur](docs/server.md) · [API](docs/api.md) · [Modèles](docs/models.md) ·
[Fonctionnement du moteur](docs/internals.md) · [Tests](docs/validate.md)

Plouf dérive du moteur d’IncoAI 1.9.1. Les anciennes notes de version et leurs
mesures concernent le projet d’origine. Voir [NOTICE](NOTICE), la
[licence Apache 2.0](LICENSE) et les [crédits des dépendances](THIRD_PARTY_NOTICES).
Les poids des modèles conservent leurs licences respectives.
