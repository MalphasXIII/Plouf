# Plouf • Bilan des essais de la 0.1 à la 0.5.1

**Conclusion.** Sur les huit tâches du premier match, Plouf 0.4 se situe près de Splash 1.9.1. La télémétrie perd son avantage au second match. Le calibrage initial est une cause plausible des écarts. La 0.5.1 tente de réduire leur variabilité. Aucun gain de débit de la 0.5 ou de la 0.5.1 sur M6 n’est encore établi.

Ce rapport distingue les chiffres communiqués depuis le Mac, les vérifications du code et les tests réalisés sur Linux. Les mesures brutes de chaque génération ne sont pas disponibles ici. Les chiffres arrondis des captures ne permettent pas de calculer la significativité des écarts.

## 1. Configuration et point de départ

- Mac mini M6 annoncé, 32 Go de mémoire unifiée, mode haute performance, limite moteur de 24 Go, une requête à la fois.
- Qwen4-35B-A3B-oQ3h-mtp de Jundot, fenêtre configurée de 256 K tokens. Les essais courts ne démontrent ni le débit à 256 K occupés ni la résidence complète à cette longueur.
- Débit initial rapporté autour de 95 tok/s. Les tâches des matchs ont des profils différents. Leurs 120 à 125 tok/s ne représentent donc pas un gain mesuré depuis 95.
- Moniteur d’activité au moment de la capture, 21,07 Go pour le processus, 29,76 Go utilisés sur 32 Go, 2,93 Go d’échange système et pression verte. Les intervalles fournis de vm_stat montrent peu d’activité d’échange. Le volume déjà échangé ne suffit pas à attribuer un ralentissement au modèle.
- L’import b5f95a67 reprend le tag officiel 1.9.1 (4250b866). Seules deux lignes de .gitattributes changent à l’import.

## 2. Pistes examinées

### Cache PLE et mémoire

Les compteurs rapportés sur environ 131 000 cycles donnent 69 % de succès et 0,8 ms de PLE sur 34 ms par cycle. Éliminer intégralement cette durée donnerait au mieux environ 2,4 % de débit supplémentaire si tout était séquentiel. Les recouvrements avec le GPU réduisent potentiellement ce gain. Le plafond automatique rapporté correspond à 128 K tokens, environ 216 Mo dans cette configuration. Cinq millions d’évictions cumulées ne quantifient pas le temps perdu.

Les pointes de chargement à 130 ms ou plus motivent un essai à 512 Mo puis 1 Go sur prompts longs. Aucune comparaison contrôlée de ces budgets n’a été fournie. Vérifier la capacité de contexte et les experts résidents avant d’interpréter le résultat.

### Décodage spéculatif

Qwen4 est un modèle à mélange d’experts. DFlash2 propose des continuations, puis le modèle cible vérifie les candidats. L’arbre peut déjà intégrer des reprises du contexte et des tokens imposés par la grammaire. Le budget de réflexion peut limiter la reprise. Ces fonctions existent dans la base amont.

Sur quatre requêtes surtout orientées code, les premières observations donnaient 7,2 propositions et 2,6 acceptations par cycle, soit environ 36 %. Le coût rapporté variait de 34 ms pour 3 tokens à 42 ms pour 11. Le critère utile est le nombre total de tokens produits divisé par le temps total de décodage. Une acceptation en pourcentage plus élevée peut accompagner un débit plus faible si la largeur ou le coût changent.

| Acceptations moyennes par cycle | Projection initiale corrigée du coût, tok/s |
|---:|---:|
| 2,6 | 104 |
| 3,5 | 127 |
| 4,0 | 139 |
| 5,0 | 162 |

Ces projections rapportées reposent sur quatre requêtes. La cible de 130 tok/s pour environ 3,6 acceptations reste hypothétique. Le réentraînement de DFlash2 sur la quantification oQ3h ou sur les usages français, code et Hermes n’a pas été réalisé. Le coût disque évoqué de 20 Go par million de tokens dépend des activations retenues. Le code d’entraînement et les droits sur les poids restent à vérifier avant un tel projet.

## 3. Changements réalisés

| Version | Travail effectué | Portée |
|---|---|---|
| 0.1 | Audit et comparaison des compteurs de décodage de /status | Exclut la lecture initiale du prompt |
| 0.2 | Correction en ligne du coût par largeur avec PLOUF_ADAPTIVE=1 | MoE résident, une voie, vérification auto. Après huit observations, correction plafonnée à ±5 % |
| 0.2.1 | PLOUF_STATS=1, sources des propositions, profondeur, largeur, phases, histogrammes | Distingue notamment les propositions communes au brouillon et à la reprise |
| 0.3 | Lancements automatisés, échauffement, répétitions, ordre inversé, sorties JSONL | Grille disponible pour températures 0 à 0,7 et réflexion désactivée, libre ou limitée à 128 tokens. Aucun résultat complet de cette grille sur Mac ici |
| 0.4 | PLOUF_MULTI=1, vote entre quatre occurrences au maximum | Fenêtre de 4 096 positions, vote à partir de trois occurrences, priorité à la plus récente en cas d’égalité |
| 0.5 | Index circulaire de triplets de 8 Kio, calcul direct des coûts à une voie, réutilisation de mémoire, réajustement des seules politiques modifiées | Réduction du travail CPU et correction d’une dérive de l’ajustement inactif |
| 0.5.1 | Trois passages de calibration puis quatre supplémentaires en cas de dispersion | Mesure initiale à une voie, journal des temps individuels |

Depuis la 0.5, le lanceur est ./plouf, le port par défaut 8050, les variables commencent par PLOUF_ et les outils sont dans benchmarks/. L’application, son identifiant, les préférences et les caches ont été renommés. Le nettoyage tient compte des références d’autres applications dans le cache Hugging Face partagé. Voir [le guide de lancement](README.md).

## 4. Premier match sur Mac

Le tableau sélectionné à 19 h 58 contient 32 mesures par configuration. La mention de 18 mesures sur 144 en haut de la capture concerne une autre série en cours. Les libellés des variantes sont repris tels quels.

| Configuration | Médiane tok/s | Écart affiché | Acceptation |
|---|---:|---:|---:|
| Splash 1.9.1 | 122,8 | référence | 40,1 % |
| Plouf 0.4.0 | 120,2 | −2,1 % | 36,1 % |
| Plouf + mesures | 124,9 | +1,7 % | 38,8 % |
| Plouf + multi | 121,8 | −0,9 % | 38,1 % |

| Tâche, tok/s | Splash | Plouf | + mesures | + multi |
|---|---:|---:|---:|---:|
| Cache LRU | 122,8 | 121,9 | 121,2 | 121,3 |
| Rapport CSV | 117,6 | 116,8 | 123,5 | 119,7 |
| Réécriture de classe | 149,4 | 149,9 | 152,4 | 153,1 |
| Tests Python | 129,8 | 134,1 | 132,8 | 133,8 |
| Plan d’agent | 111,9 | 112,2 | 118,9 | 114,7 |
| JSON | 133,1 | 135,6 | 138,8 | 136,9 |
| Prose française | 76,5 | 73,6 | 75,7 | 76,3 |
| Prose anglaise | 76,1 | 76,5 | 76,4 | 75,2 |
| Moyenne des écarts relatifs par tâche | référence | +0,1 % | +2,2 % | +1,3 % |

La dernière ligne donne le même poids à chaque tâche en calculant la moyenne des huit rapports à la référence moins un. La médiane globale utilise toutes les mesures ensemble. Ces deux calculs peuvent changer le classement. Les barres min–max du graphique ne sont pas des intervalles de confiance.

Le multi gagne sur cinq tâches sur huit face à Splash. Face à Plouf + mesures, il gagne sur quatre et perd sur quatre. Pour isoler l’effet du multi, les autres options et la calibration doivent être identiques. Les valeurs de lecture, de durée de cycle et de tokens par cycle sont absentes du tableau. La qualité et l’identité des sorties restent à contrôler.

## 5. Deux matchs et rôle du calibrage

Avant chaque passage, le moteur est arrêté, le calibrage supprimé, puis le Mac attend 40 secondes avant le redémarrage. Le modèle est rechargé à chaque passage. La deuxième série de textes n’a pas montré d’accélération nette. Cela ne permet pas de conclure que les ajustements internes sont inactifs.

| Premier match sans multi | Coût mesuré à 8 lignes | Acceptation | Débit moyen tok/s |
|---|---:|---:|---:|
| Plouf aller | 30,4 ms | 30,3 % | 113,6 |
| Plouf retour | 28,4 ms | 33,9 % | 115,7 |
| Mesures aller | 27,9 ms | 34,1 % | 117,9 |
| Mesures retour | 28,3 ms | 35,7 % | 117,1 |

Les moyennes par passage ci-dessus et les médianes de la section 4 résument les essais différemment. Au second match, Plouf atteint 115,6 tok/s sans télémétrie et 115,4 avec, pour 28,5 et 29,1 ms respectivement. L’avantage apparent de l’instrumentation disparaît.

À 30,4 contre 28,4 ms, le coût estimé de huit lignes augmente de 7 %. Si les autres coûts augmentent moins, le choix du moteur peut se déplacer vers des cycles plus larges. On doit vérifier les autres points de la table et la largeur effectivement choisie. Une baisse du pourcentage accepté ne démontre pas à elle seule une hausse du nombre proposé. Une charge concurrente pourrait également ralentir la mesure et le décodage. Un seul démarrage particulièrement lent ne suffit pas à attribuer au calibrage un gain reproductible de 2 à 4 %.

## 6. Tests de la 0.5 sur Linux

Sept exécutions alternées par version, GCC C++20 avec optimisation O3, sur données synthétiques x86-64. Les sommes de contrôle comparées concordent.

| Médiane par opération | 0.4 | 0.5 | Réduction du temps |
|---|---:|---:|---:|
| Indexer quatre tokens et rechercher un consensus | 1 163 ns | 843 ns | 28 % |
| Choisir la largeur sur une voie | 295 ns | 22 ns | 92 % |
| Enregistrer un cycle avec réajustements périodiques | 40,8 µs | 19,2 µs | 53 % |

Le troisième scénario passe d’un historique mixte à une seule politique. Les 21,6 µs économisées représentent environ 0,064 % d’un cycle de 34 ms si tout ce temps est sur le chemin critique. Les pourcentages du tableau ne s’additionnent pas.

- Six tests C++ ciblés réussis sur la 0.5. Le consensus a été comparé à un balayage exhaustif sur 56 000 mises à jour, y compris les bouclages de fenêtre.
- Neuf tests Python de benchmark réussis. L’orchestration de cinq modes a aussi été exercée sur un serveur simulé. Ses débits fictifs sont exclus du bilan.
- Les contrôles ciblés des chemins, du paquet et du cache partagé ont été effectués, certains avec des substituts aux API macOS. La suite étendue a rencontré des erreurs liées à macOS, dont libproc, ditto, lockf et renamex_np. Ni la création de l’application ni les calculs Metal n’ont été validés sur Linux.

## 7. Fonctionnement de la 0.5.1

La base amont, la 0.4 et la 0.5 font déjà trois passages avec décalage de l’ordre des tailles et médiane par point mesuré. Les points dérivés sont interpolés. Lors de la réutilisation d’une table, un contrôle sur la plus grande taille peut provoquer une nouvelle mesure si le coût enregistré dépasse de plus de 20 % la médiane du contrôle.

La 0.5.1 conserve ces mécanismes. Lors d’une mesure neuve à une voie en vérification automatique avec experts résidents, elle compare le maximum au minimum de chaque point chronométré. Si au moins un maximum dépasse 1,05 fois son minimum, elle ajoute quatre passages complets et calcule les médianes sur sept valeurs. Rejouer la séquence complète préserve la progression du contexte. Chaque passage reprend ses propres pages de travail. Le coût supplémentaire est limité à quatre passages de cette table par mesure. Les autres largeurs gardent trois passages.

Les journaux « Plouf calibration » donnent les lignes, le nombre de passages et les millisecondes individuelles. La ligne « Decode step costs » affiche la table finale ou la table relue. Une table déjà acceptée par le contrôle habituel n’est pas remesurée. Le seuil de 5 % est expérimental. Un ralentissement uniforme des trois premiers passages peut lui échapper. L’extension augmente le temps de démarrage quand elle se déclenche.

Le [test synthétique](benchmarks/calibration_test.cpp) vérifie que des temps proches restent à trois mesures et qu’un point à 28,4 / 30,4 / 30,4 ms déclenche la prolongation. Avec quatre valeurs supplémentaires à 28,4 ms, la médiane passe de 30,4 à 28,4 ms. Ce scénario construit illustre le calcul. Les chronométrages individuels des matchs ne sont pas connus.

Sur la 0.5.1, les quatre tests C++ de calibration, de correction adaptative, d’équivalence et de budget de vérification passent, ainsi que les neuf tests Python des benchmarks. La syntaxe de Runtime.cpp a été vérifiée sous Linux avec des substitutions pour les types et horloges Apple. Le démarrage réel sur Mac reste à valider.

## 8. Protocole recommandé sur le Mac

1. **Stabilité du calibrage.** Comparer 0.5 et 0.5.1 sur dix démarrages chacune, ordre alterné et équilibré, avec le protocole actuel de pause et de calibration neuve. Conserver le même modèle, le même mode énergie et les mêmes applications. Ne pas redémarrer entre chaque texte.
2. **Résultats à relever.** Archiver les tables complètes, le nombre de passages, le temps jusqu’à disponibilité, les largeurs choisies, les propositions et acceptations par cycle, les tokens produits, les durées, les erreurs et la pression mémoire. Comparer les médianes et la dispersion entre démarrages. Considérer le démarrage comme unité de répétition pour l’effet du calibrage.
3. **Comparaison des moteurs.** Réserver un essai séparé avec une table commune compatible, vérifier dans les journaux qu’elle est effectivement relue et conservée. Ce protocole neutralise l’amélioration du calibrage initial. La 0.5.1 ne propose pas encore de commande d’import ou de verrouillage.
4. **Effet sur Hermes.** Comparer les mêmes prompts et graines, d’abord sans options, puis avec télémétrie seule, multi et correction adaptative isolés, enfin combinés. Contrôler les réponses, les longueurs et la validité JSON. Séparer lecture et écriture. Ajouter des contextes réellement longs.
5. **Décision.** Retenir le nouveau réglage si les mauvais démarrages se raréfient, avec un coût de lancement acceptable et un débit stable à qualité comparable. Si les trois mesures dérivent ensemble, tester un contrôle différé indépendant avant d’augmenter encore le nombre de répétitions.

## 9. Travail restant

L’import et le verrouillage de tables, le suivi historique par machine, l’activation du multi selon sa rentabilité, un index entre conversations, les modifications de la politique de réflexion, le réentraînement et les nouveaux noyaux Metal restent des pistes. Un index persistant demanderait notamment une isolation des conversations. Les essais de sécurité évoqués pendant le projet n’ont pas de bilan final fourni ici.

[Guide des benchmarks](benchmarks/README.md) · [Mesure au démarrage](runtime/model/Runtime.cpp) · [Calcul des coûts](runtime/model/StepCosts.cpp) · [Paramètres](runtime/model/StepCosts.hpp)
