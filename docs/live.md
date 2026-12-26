# Live

[Retour à Plouf](../README.md)

Live est la deuxième page de l'application (⌘2). Il lit `/status` et les capteurs du Mac une fois par seconde,
seulement tant qu'il est à l'écran, et garde 15 minutes en mémoire.

## Lire l'écran

| Élément | Ce qu'il dit |
|---|---|
| Bandeau | modèle, DFlash2, couche MTP, LoRA, phase, et l'âge de la dernière réponse |
| Curseur | l'instant que montrent tous les panneaux ; il suit la souris, un clic le fige |
| `1 min`, `5 min`, `15 min` | l'intervalle de toutes les courbes |
| Bande sous la vitesse | écriture, lecture du prompt, attente, moteur muet |
| Trait vertical sur une courbe | redémarrage du moteur, ou en rouge le début d'un silence |
| Point gris au ras du sol | mesuré, et nul |
| Vide, ou « – » | non mesuré : ce n'est pas un zéro |

## Les cycles

Un cycle est un passage du moteur : le modèle vérifie les mots devinés d'avance et garde les bons.

| Mesure | Définition | Mieux |
|---|---|---|
| `Whole time` | du début du cycle à son résultat, vu du processeur | moins |
| `GPU, measured` | temps du GPU, donné par Metal. Il peut dépasser légèrement la durée du cycle, car deux cycles se chevauchent | moins |
| `Tokens kept` | mots gardés, celui que le modèle écrit lui-même compris | plus |
| `Guesses made` | mots devinés | |
| `Left out before verifying` | devinés, puis écartés car trop peu probables | |
| `Verified by the model` | devinés et vérifiés | |
| `Accepted` | vérifiés et gardés, sur le nombre vérifié | plus |

L'arbre des propositions demande `Detailed statistics` dans Server, et une seule requête à la fois. Il dit d'où
vient chaque mot et sa probabilité estimée, jamais lequel c'était.

Le moteur garde 128 cycles. Entre deux lectures il en fait une quarantaine ; si l'app est ralentie, Live compte
ceux qu'il a manqués : `not recorded`.

Filtres : `Slow` (15 % de plus que le cycle médian), `No guess kept`, `Guesses left out`.

| Touche | Effet |
|---|---|
| `Espace` | figer ou reprendre |
| `←` `→` | cycle précédent, suivant |
| `Retour` | ouvrir le cycle |
| `Esc` | revenir au direct |

## D'où viennent les mesures

| Source | Mesures |
|---|---|
| Moteur (`/status`) | vitesses, premier mot, cycles, requêtes, contexte, mémoire du modèle, caches, sources des mots |
| macOS | mémoire, charge du CPU, SSD, réseau, pression, état thermique |
| Compteurs non documentés | température, puissance, ventilateur, charge et mémoire du GPU, débits de la mémoire |

`All metrics` les liste toutes, avec leur nom d'origine et une recherche. La mémoire est commune au CPU et au GPU :
ses chiffres se recouvrent et ne s'additionnent pas.

## Comparer et enregistrer

Le menu `More` garde l'intervalle affiché, puis le compare à celui qu'on regarde ensuite. Deux moments d'usage
courant ne valent pas un banc d'essai : le texte seul fait varier la vitesse de plusieurs pour cent.

`Save as Table…` écrit un CSV. `Save to Open Here Again…` écrit un JSON (format `plouf-live`, version 1) que Live
rouvre hors ligne. Les requêtes y portent un numéro ; aucun texte, clé ni chemin n'y figure.

## Ce que Live coûte

Mesuré sur un Mac mini M6 avec Qwen4-35B-A3B oQ3h : 64 réponses de 500 mots, Live affiché puis caché en alternance.

| Réglage | Vitesse, affiché contre caché | CPU de l'application |
|---|---:|---:|
| statistiques détaillées actives | +0,2 % [−2,1 ; +2,3] | 3,8 % d'un cœur |
| statistiques détaillées éteintes | −0,9 % [−3,0 ; +1,3] | 3,5 % d'un cœur |

Aucun ralentissement ne se dégage, mais cette mesure ne distingue pas un écart de moins de 2 % environ. Caché, Live
prend moins de 0,5 % d'un cœur.
