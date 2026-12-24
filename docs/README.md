# Documentation de Plouf

[Retour à Plouf](../README.md)

**Propre à Plouf, en français**

- [Décodage rapide](decodage.md) : les optimisations de Plouf et toutes ses variables.
- [Mesures](performance.md) : vitesse, exactitude, qualité, essais sans gain.
- [Versions](versions.md) : l'historique depuis la 0.1.0.
- [Bancs de mesure](../benchmarks/README.md) : comparer des réglages ou des versions.

**Référence du moteur, en anglais**

- [Server](server.md) : options, mémoire, stockage des modèles, agents.
- [API](api.md) : points d'accès, champs, outils, images, erreurs.
- [Models](models.md) : formats lus, brouillons, vision, gabarits, fichiers locaux.
- [Internals](internals.md) : architecture, noyaux Metal, mémoire, cache.
- [Validate](validate.md) : tests et contrôles.
- [Package](package.md) : archives et application de bureau.

Ces six pages décrivent le code que Plouf a hérité et garde. Leurs chiffres sur M3, M4, M5 et sur
d'autres modèles viennent du projet d'origine et n'ont pas été refaits avec Plouf. Un numéro de version entre
1.0 et 1.9.1 y désigne une version de ce projet, Splash. Il en va de même des
notes de [dev/benchmarks](../dev/benchmarks/). Les mesures de Plouf sont dans [Mesures](performance.md).

## Compiler

Il faut un Mac Apple Silicon sous macOS 27 ou ultérieur, Xcode 26 ou ultérieur, Python 3.12 à 3.14 et un
compilateur Metal 4 qui connaît `uint4b_format`. Le composant Metal livré avec Xcode 26.2 ne suffit pas :
en choisir un plus récent.
