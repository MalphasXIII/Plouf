# Plouf 0.5.3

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
git worktree add --detach ../Plouf-0.5.3 origin/plouf/0.5.3
cd ../Plouf-0.5.3
./plouf --version
make -j4
```

Pour une première installation, utiliser `git clone -b plouf/0.5.3 https://github.com/MalphasXIII/Plouf.git Plouf-0.5.3`
puis `cd Plouf-0.5.3` et `make -j4`. Cette version est distribuée sous forme de sources.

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

La 0.5.3 vise macOS 27, encode les calculs GPU en parallèle (`PLOUF_CONCURRENT=0` pour
revenir à l'ordre de Metal) et réunit l'assemblage des experts et la normalisation
suivante (`PLOUF_FUSE=0` pour les séparer).

Le bouton **Engine options** de la page web règle ces options et relance le moteur.
Les choix sont gardés dans `engine-options.json`, avec les données de Plouf ; une
variable `PLOUF_*` donnée au lancement l'emporte et verrouille son option.
`PLOUF_MULTI=2` propose deux suites d'un passage déjà écrit au lieu d'une.

La 0.5.1 améliore la calibration de démarrage avec une requête à la fois. Le
moteur chronomètre des cycles de 1 à 16 lignes et s’en sert pour choisir combien
de mots proposés vérifier. Chaque point est mesuré trois fois, et jusqu’à sept
fois pour les seuls points suspects. Un démarrage suivant contrôle toute la
table et ne reprend que les points trop chers. `PLOUF_ADAPTIVE=1` affine ensuite
les coûts pendant l’écriture ; ce réglage reste désactivé par défaut. Le gain en
tok/s n’est pas encore mesuré. Voir [les détails](benchmarks/README.md).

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
protocole. `PLOUF_MULTI=1` et `PLOUF_ADAPTIVE=1` restent facultatifs et
désactivés par défaut. `PLOUF_STATS=1` ajoute la télémétrie à `/status`.

## Documentation

[Serveur](docs/server.md) · [API](docs/api.md) · [Modèles](docs/models.md) ·
[Fonctionnement du moteur](docs/internals.md) · [Tests](docs/validate.md)

Plouf dérive du moteur d’IncoAI 1.9.1. Les anciennes notes de version et leurs
mesures concernent le projet d’origine. Voir [NOTICE](NOTICE), la
[licence Apache 2.0](LICENSE) et les [crédits des dépendances](THIRD_PARTY_NOTICES).
Les poids des modèles conservent leurs licences respectives.
