# Versions

[Retour à Plouf](../README.md)

La version officielle, 0.6.2, est sur `main`. Les versions précédentes publiées gardent leur branche, `plouf/<version>`. Les gains sont mesurés sur un M6 à 12 cœurs avec
Qwen4-35B-A3B oQ3h ; voir [Mesures](performance.md).

| Version | Date | Apport | Effet mesuré |
|---|---|---|---|
| [**0.6.2**](release-notes/0.6.2.md) | 29 décembre 2026 | [Folio](decodage.md#folio--la-table-de-qwen-4-sur-une-seule-page) : la table de Qwen 4 lue d'un seul tenant sur le SSD | **+1,30 %** [+1,04 ; +1,49] contre la 0.6.0, textes identiques |
| [0.6.0](release-notes/0.6.0.md) | 26 décembre 2026 | Nouvelle interface, mesures en direct, cycles un par un | mêmes mots, même vitesse visée |
| [0.5.5](release-notes/0.5.5.md) | 26 décembre 2026 | Couche MTP réentraînée, au choix dans le menu : originale, rang 8 ou rang 32 | **+15,8 %** contre Splash 1.9.1 ; contre la 0.5.4, +1,1 % sur 388 questions, +0,2 % dans le match |
| [0.5.4](release-notes/0.5.4.md) | 24 décembre 2026 | Réglages rapides automatiques : MTP, français, têtes en deux temps, seuil de 10 %. Relecture anticipée | **+15,2 %** contre Splash 1.9.0 |
| 0.5.3.1 | 23 décembre 2026 | Mots français dans le brouillon | +1,9 % ± 1,4 avec MTP ; +4,0 % ± 2,1 sans |
| 0.5.3 | 22 décembre 2026 | macOS 27, assemblage des experts réuni à la normalisation, options dans la page web | cycle 0,9 % plus court, vitesse inchangée |
| 0.5.1 | 22 décembre 2026 | Calibration de démarrage plus fiable | non mesuré séparément |
| 0.5.0 | 22 décembre 2026 | Moins de calculs CPU, identité Plouf : commande, application, dossiers, port 8050 | 0,0 % ± 0,9 contre Splash 1.9.1 |
| 0.4.0 | 22 décembre 2026 | Vote entre plusieurs passages déjà écrits | −0,7 % ± 1,6 puis +1,4 % ± 1,7 contre Splash 1.9.1 : ni gain ni perte |
| 0.3.0 | 22 décembre 2026 | Banc de comparaison automatique | outil |
| 0.2.1 | 22 décembre 2026 | Origine des mots acceptés et statistiques par cycle | outil |
| 0.2.0 | 22 décembre 2026 | Correction des coûts pendant l'écriture, facultative | aucun gain validé |
| 0.1.0 | 22 décembre 2026 | Point de départ : audit du M6, mesure du décodage seul | outil |

Plouf part de Splash 1.9.1. Les notes de version du projet d'origine restent dans
[l'historique Git](https://github.com/MalphasXIII/Plouf/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/release-notes).
