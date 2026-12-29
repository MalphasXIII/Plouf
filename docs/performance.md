# Mesures

[Retour à Plouf](../README.md)

Sauf mention contraire : Mac mini M6, 12 cœurs GPU, 32 Go, macOS 27.2, Qwen4-35B-A3B oQ3h avec le
brouillon DFlash2, une requête à la fois, température 1, top_p 0,95, top_k 20. Mesures du 22 au
26 décembre 2026, et du 29 décembre pour Folio.

## Comment c'est mesuré

- **La référence est remesurée à côté de chaque version**, en alternance. Un ancien chiffre ne sert
  jamais de référence : la machine dérive d'une heure à l'autre.
- **Mêmes textes, mêmes graines** des deux côtés. Une paire est un texte et une graine.
- **La température est 1**, comme à l'usage. La température 0 ne sert qu'à contrôler l'exactitude.
- **La vitesse est celle de l'écriture**, lecture du prompt exclue.
- **L'écart est donné avec son intervalle de confiance à 95 %** (IC) et la répartition des paires. Un
  intervalle qui contient zéro veut dire « incertain », pas « rejeté ».
- **Les textes de confirmation n'ont pas servi à choisir** les réglages.

## Folio, 0.6.2 contre 0.6.0

192 paires : 48 textes, 4 tirages neufs, 300 jetons, serveurs neufs alternés. Même programme des deux côtés,
moteur de la 0.6.0 contre moteur avec [Folio](decodage.md#folio--la-table-de-qwen-4-sur-une-seule-page).

| | 0.6.0 (référence) | Folio | Écart (IC à 95 %) |
|---|---:|---:|---|
| Vitesse, plus = mieux | 110,28 tok/s | **111,71 tok/s** | **+1,30 %** [+1,04 ; +1,49] |
| Durée du cycle, moins = mieux | 27,163 ms | **26,816 ms** | −0,348 ms [−0,400 ; −0,281] |

Les 192 textes sont identiques. 98 % des paires gagnent ; centiles 10, 50 et 90 : +0,71, +1,21 et +2,15 %.
La prévision, écrite avant, était de +0,8 à +1,4 %.

## La 0.5.5

### Contre Splash 1.9.1

200 duels par paire : 50 sujets neufs, 4 graines, 300 jetons au plus. Splash 1.9.1 avec ses réglages par défaut,
compilé sur la même machine. L'IC vient d'un rééchantillonnage des sujets. Le protocole a été figé avant la
première mesure ; la prévision était d'environ +15 %.

| tok/s, plus = mieux | Ensemble | Français | Anglais | Avec réflexion | Sans réflexion | Contre Splash 1.9.1 (IC à 95 %) |
|---|---:|---:|---:|---:|---:|---|
| **Splash 1.9.1 (référence)** | **81,8** | 79,6 | 84,2 | 87,1 | 75,9 | |
| Plouf, MTP d'origine | 94,9 | 92,8 | 97,1 | 98,8 | 90,4 | +15,6 % [+13,8 ; +17,4] |
| Plouf 0.5.5, MTP rang 8 | 94,7 | 93,0 | 96,5 | 97,7 | 91,1 | +15,2 % [+13,3 ; +17,1] |
| **Plouf 0.5.5, MTP rang 32 (par défaut)** | **95,1** | 93,0 | 97,3 | 98,3 | 91,3 | **+15,8 %** [+13,9 ; +17,7] |

Avec le rang 32, un duel sur vingt perd plus de 3,1 %, la médiane gagne 16,0 %, un sur vingt gagne plus de 37,5 %.
Plouf est plus rapide 183 fois sur 200. La relecture anticipée était éteinte.

### Entre les couches MTP

| Contre le MTP d'origine | Écart dans ce match, 50 sujets | Écart du duel précédent, 388 questions |
|---|---|---|
| Rang 8 | −0,3 % [−1,6 ; +0,9] | +0,9 % [−0,1 ; +1,9] |
| Rang 32 | +0,2 % [−0,9 ; +1,3] | +1,1 % [+0,2 ; +2,0] |

Le match ne départage pas les trois couches. Les deux mesures s'accordent avec un gain d'environ 1 % ou moins.
Ce match n'a pas de témoin d'une version contre elle-même.

## La 0.5.4

### Contre Splash 1.9.0

192 paires : 48 textes, 4 graines, 300 jetons. Splash 1.9.0 avec ses réglages par défaut, compilé sur la
même machine depuis sa source.

| tok/s, plus = mieux | Plouf 0.5.4 | Splash 1.9.0 | Écart |
|---|---:|---:|---:|
| **Ensemble** | **113,8** | 97,8 | **+15,2 %** [+12,5 ; +17,9] |
| Français | 89,7 | 70,9 | +18,8 tok/s |
| Anglais | 98,9 | 87,4 | +11,5 tok/s |
| Code | 147,5 | 130,0 | +17,4 tok/s |
| Réflexion | 140,6 | 130,2 | +10,4 tok/s |

Une paire sur dix perd plus de 1,4 %, la médiane gagne 16,5 %, une sur dix gagne plus de 31,6 %.
Plouf est plus rapide 166 fois sur 192.

### Étape par étape

192 paires sur 48 textes neufs. MF est la référence.

| Version | tok/s | Mots par cycle | ms par cycle | Contre MF (IC à 95 %) |
|---|---:|---:|---:|---|
| AF : français seul | 101,41 | 3,041 | 29,98 | −3,52 % [−4,82 ; −2,20] |
| **MF : MTP et français (référence)** | 104,97 | 3,298 | 31,42 | |
| C4 : MF et têtes en deux temps | 113,07 | 3,298 | 29,17 | +7,61 % [+7,29 ; +7,92] |
| **S10 : C4 et seuil de 10 %, soit la 0.5.4** | **114,05** | 3,075 | 26,96 | **+8,03 %** [+6,59 ; +9,49] |

Une première confirmation de C4, sur d'autres textes, donnait +7,84 % [+7,59 ; +8,10]. Le seuil de 10 %
seul reste incertain : +0,54 % [−0,62 ; +1,70] sur 288 paires qui n'ont pas servi à le choisir.

Sur les 16 textes de départ, plus lents, la 0.5.4 fait 108,80 tok/s. L'objectif de 110 y est donc manqué de peu.

### Où passe le temps

Durées GPU de la version C4 avec 8 places, en ms par cycle. Moins = mieux.

| Poste | Mesuré | Minimum pour lire les poids (déduit) |
|---|---:|---:|
| Experts | 12,2 | 10,1 |
| Projections | 6,9 | 6,4 |
| Hyper-connexions | 2,7 | 2,2 |
| Têtes de vocabulaire | 1,4 à 1,8 | 1,4 |
| Le reste | environ 5 | environ 1,4 |

L'essentiel du cycle est de la lecture de mémoire. Aller beaucoup plus vite demande de lire moins, ou de
deviner mieux.

## Exactitude

| Contrôle | Résultat |
|---|---|
| Têtes en deux temps, 48 011 positions | écart de loi moyen 1,7 × 10⁻⁷, pire cas 2,3 × 10⁻⁶ |
| Seuil de 10 %, 39 000 mots | écarts de −0,075 et +0,045 point, à ±1 |
| C4 contre MF | textes identiques 472 fois sur 480 |
| 0.5.4 contre elle-même, température 0 | identique 16 fois sur 16 |
| Splash 1.9.0 contre lui-même, température 0 | identique 3 fois sur 16 |

Les 8 textes différents de C4 viennent d'une autre proposition du brouillon. La règle qui choisit les
mots est inchangée.

## Qualité des textes

Aucune différence visible avec Splash 1.9.0 : les deux font tourner le même modèle.

| Moins = mieux | Plouf 0.5.4 | Splash 1.9.0 |
|---|---:|---:|
| Mots inconnus pour 1 000, contes, température 1 | 3,8 | 4,0 |
| Mots inconnus pour 1 000, contes, température 0,6 | 1,4 | 1,7 |

Un juge automatique a lu 16 paires de contes sans savoir qui les avait écrits : 7 victoires pour Plouf,
9 pour Splash. Rien ne les départage, mais 16 paires ne suffisent pas à exclure un petit écart.
Passer de 1 à 0,6 fait monter la note de langue de 5,7 à 7,4 sur 10, les deux moteurs réunis.

## Coûts

- Environ 20 Go de mémoire pour le moteur, contre 19 sans les têtes en deux temps.
- Premier mot d'un prompt court en 84 ms au lieu de 75.

## Essais sans gain

Ils sont gardés ici pour ne pas être refaits par erreur. Les IC sont à 95 %.

| Essai | Résultat |
|---|---|
| 17 couplages MTP et brouillon à largeur commune | aucun au-dessus de DFlash2 seul |
| Second mot proposé par la couche MTP | −0,31 % [−2,47 ; +1,90] |
| Le même, ajouté à la 0.5.4 | −0,69 % [−1,92 ; +0,55] |
| Brouillon à 3 bits | −0,79 % [−5,38 ; +4,03] |
| `PLOUF_SHARP` à 2,25 | −0,64 % [−1,72 ; +0,46] |
| Seuil à 13 % au lieu de 10 | +0,04 % [−1,09 ; +1,18] |
| Préchargement des poids | 0,000 ± 0,039 ms |
| Calculs GPU en parallèle | cycle 0,5 % plus long |
| Coûts affinés pendant l'écriture | −1,0 % ± 0,7 |
| Tri à 1 bit, ou après rotation | trop de candidats (simulé) |

## Versions précédentes

| Comparaison | Écart | Paires |
|---|---|---:|
| 0.5.4 à ses débuts, sans MTP ni français, contre Splash 1.9.1 | +3,0 % ± 1,7 | 96 |
| 0.5 contre Splash 1.9.1 | 0,0 % ± 0,9 | 48 |
| 0.4 contre Splash 1.9.1, deux essais | −0,7 % ± 1,6 et +1,4 % ± 1,7 | 32 au dernier |

Les premières versions n'écrivaient donc pas plus vite : elles ont surtout apporté les outils de mesure.

## Ce que ces mesures ne disent pas

- Un seul modèle et une seule machine.
- La consommation d'énergie n'a pas été mesurée.
- La qualité n'a pas encore été jugée par des lecteurs humains.
- Les résultats à plusieurs requêtes simultanées ne sont pas mesurés.

Pour mesurer sur un autre Mac, voir [les bancs](../benchmarks/README.md).
