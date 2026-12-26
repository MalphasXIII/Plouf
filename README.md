# Plouf 0.6.0

Plouf fait tourner de grands modèles de langage sur un Mac Apple Silicon, en local.
Il est réglé pour une chose : écrire vite, une conversation à la fois.

Sur un Mac mini M6 (12 cœurs GPU, 32 Go), avec Qwen4-35B-A3B compressé en oQ3h :
**15,8 % plus vite que Splash 1.9.1**, à température 1, sur 50 sujets en français et en anglais. Soit 95 à
114 tok/s en moyenne selon les textes.

- **Un moteur Metal** qui propose plusieurs mots d'avance et les fait vérifier par le modèle.
- **Une page web** pour discuter et régler le moteur.
- **Des API compatibles** OpenAI et Anthropic, pour Hermes, Claude Code, OpenCode, Codex ou Pi.
- **Rien ne sort du Mac** pendant une conversation. Le réseau sert à télécharger les modèles.

## Installation

Il faut macOS 27 ou ultérieur, Python 3.12 à 3.14, et Xcode 26 ou ultérieur avec un compilateur
Metal 4 qui connaît `uint4b_format`. Plouf est distribué sous forme de sources.

```sh
git clone https://github.com/MalphasXIII/Plouf.git Plouf-0.6.0
cd Plouf-0.6.0
make -j4
./plouf --version
```

Pour garder une ancienne version à côté, depuis son dépôt :

```sh
git fetch origin
git worktree add --detach ../Plouf-0.6.0 origin/main
```

## Démarrage

La configuration mesurée, avec les fichiers du modèle déjà sur le Mac :

```sh
./plouf serve \
  --model local/Qwen4-35B-A3B-oQ3h-mtp \
  --model-dir "$HOME/.omlx/models/Jundot/Qwen4-35B-A3B-oQ3h-mtp" \
  --max-memory 24G --max-context 256K \
  --max-concurrent-requests 1
```

Sans fichiers locaux, `--model Jundot/Qwen4-35B-A3B-oQ3h-mtp` les télécharge. Le premier lancement
télécharge aussi le brouillon DFlash2 si besoin, et prépare les programmes du GPU.

Une fois `Ready` affiché :

| Pour | Adresse ou commande |
|---|---|
| Discuter | <http://127.0.0.1:8050> |
| Brancher un client OpenAI | `http://127.0.0.1:8050/v1` |
| Voir l'état | `curl -fsS http://127.0.0.1:8050/status` |
| Lancer un agent | `./plouf hermes`, `claude`, `opencode`, `codex` ou `pi` |
| Arrêter | Ctrl+C |

`--port 8000` change le port. Deux modèles de cette taille ne tiennent pas ensemble dans 32 Go.
Avant d'ouvrir le serveur au réseau, lire [Sécurité](SECURITY.md).

## Vitesse

**Il n'y a rien à régler.** Quand Plouf reconnaît le modèle mesuré et que
`--max-concurrent-requests 1` est donné, il allume les réglages les plus rapides et l'écrit au
démarrage : `Fastest measured settings · on`.

Mesures sur M6 à 12 cœurs GPU et 32 Go, macOS 27.2, température 1, top_p 0,95, top_k 20, versions
mesurées en alternance. Plus = mieux.

| Référence | Sa vitesse | Plouf 0.5.5 | Écart (IC à 95 %) | Paires |
|---|---:|---:|---|---:|
| **Splash 1.9.1, la dernière version du projet d'origine** | 81,8 tok/s | **95,1 tok/s** | **+15,8 %** [+13,9 ; +17,7] | 200 |

La 0.5.4 avait été mesurée sur d'autres textes, plus faciles à deviner : les vitesses des deux tableaux ne se
comparent pas, les écarts si.

| Référence | Sa vitesse | Plouf 0.5.4 | Écart (IC à 95 %) | Paires |
|---|---:|---:|---|---:|
| Splash 1.9.0 | 97,8 tok/s | **113,8 tok/s** | **+15,2 %** [+12,5 ; +17,9] | 192 |
| Plouf sans les têtes en deux temps ni le seuil | 105,0 tok/s | **114,1 tok/s** | **+8,0 %** [+6,6 ; +9,5] | 192 |

La vitesse dépend surtout du texte. Contre Splash 1.9.0 :

| tok/s, plus = mieux | Français | Anglais | Réflexion | Code |
|---|---:|---:|---:|---:|
| **Plouf 0.5.4** | **89,7** | **98,9** | **140,6** | **147,5** |
| Splash 1.9.0 | 70,9 | 87,4 | 130,2 | 130,0 |

Quatre idées font ce résultat :

1. la couche MTP du modèle, réentraînée pour ce travail, aide le brouillon DFlash2 à deviner les mots suivants ;
2. le brouillon connaît davantage de mots français ;
3. le choix d'un mot se fait en deux temps, un tri rapide puis un calcul complet ;
4. les propositions presque sûres d'échouer ne sont plus vérifiées.

[Décodage rapide](docs/decodage.md) les explique et liste tous les réglages.
[Mesures](docs/performance.md) donne le protocole, les répartitions et les essais sans gain.

### Limites

- Ces chiffres valent pour un modèle et une machine. Les autres modèles gardent les réglages ordinaires.
- Le tri rapide peut en principe écarter un mot. Aucun effet visible sur les mesures faites : c'est
  une équivalence mesurée, pas une preuve.
- Compter environ 1 Go de mémoire de plus et 9 ms de plus avant le premier mot d'un prompt court.
- La qualité des textes est celle du modèle. À température 1, il fait des fautes en français ;
  0,6 les réduit nettement.

## Réglages

Le bouton **Engine options** de la page web règle le moteur et le relance. Les choix sont gardés.
Une variable `PLOUF_*` donnée au lancement l'emporte et verrouille son option.

```sh
PLOUF_FAST=0 ./plouf serve …    # réglages ordinaires
PLOUF_STATS=1 ./plouf serve …   # statistiques détaillées dans /status
```

`./plouf serve --help` liste les options du serveur, décrites dans [Serveur](docs/server.md).

### Choisir la couche MTP

Le menu **MTP layer** d'**Engine options** propose trois versions de la couche qui aide à deviner les mots :

| Choix | Contenu |
|---|---|
| Original | la couche du modèle, comme dans la 0.5.4 |
| Retrained, rank 8 | réentraînée avec un petit LoRA, fusionné |
| **Retrained, rank 32** (par défaut) | réentraînée avec un gros LoRA, fusionné |

Seules les propositions changent : le grand modèle vérifie toujours chaque mot. Voir
[Décodage rapide](docs/decodage.md#la-couche-mtp-réentraînée).

## Modèles

Plouf lit les modèles MLX et GGUF de plusieurs familles : Qwen 3.6, 3.8 et 4, Inkling 2,
Muse Glimmer, Flint, Ornith, Ternary Bonsai. Quelques points de départ :

| Modèle | Mac d'au moins | À donner à `--model` |
|---|---|---|
| Qwen4-35B-A3B | 16 Go | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` |
| Qwen4-35B-A3B | 24 Go | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` |
| Qwen3.8-27B | 24 Go | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` |
| Qwen3.8-27B | 36 Go | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` |

Seul Qwen4-35B-A3B oQ3h a été mesuré avec Plouf. Les formats sont détaillés dans [Modèles](docs/models.md).

## Documentation

| Page | Contenu |
|---|---|
| [Décodage rapide](docs/decodage.md) | Ce que Plouf ajoute, et toutes les variables `PLOUF_*` |
| [Mesures](docs/performance.md) | Vitesse, exactitude, qualité, essais sans gain |
| [Versions](docs/versions.md) | Historique depuis la 0.1.0 |
| [Live](docs/live.md) | Mesures en direct, cycles, comparaison |
| [Serveur](docs/server.md) | Options, mémoire, cache, agents |
| [API](docs/api.md) | Points d'accès, champs, erreurs |
| [Modèles](docs/models.md) | Formats, brouillons, vision, gabarits |
| [Fonctionnement interne](docs/internals.md) | Architecture du moteur |
| [Tests](docs/validate.md) et [bancs](benchmarks/README.md) | Vérifier et mesurer |
| [Contribuer](CONTRIBUTING.md) | Règles de code et de mesure |

## Origine et licence

Plouf est un projet indépendant, dérivé du moteur Splash 1.9.1 d'IncoAI sous
[licence Apache 2.0](LICENSE). Voir [NOTICE](NOTICE) et les
[crédits des dépendances](THIRD_PARTY_NOTICES). Les poids des modèles gardent leurs propres licences.
