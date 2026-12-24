# Contribuer

Pour signaler un problème, indiquer la version de Plouf (`./plouf --version`), le Mac, la version de
macOS, le modèle servi et la commande de lancement. Retirer d'abord les conversations, les clés et les
chemins personnels.

Une modification part de la branche de la version en cours, `plouf/<version>`. Dire ce qui change et
comment c'est testé. `make check` ne demande aucun modèle, mais lance les tests Metal : il faut un Mac
pris en charge. Les contrôles avec un vrai modèle sont dans [Validate](docs/validate.md).

## Règles de mesure

Un gain de vitesse n'entre dans Plouf qu'avec sa mesure.

- Remesurer la référence à côté de la nouveauté, en alternance, sur les mêmes textes et les mêmes graines.
- Mesurer à la température d'usage. Garder la température 0 pour l'exactitude.
- Donner l'écart, son intervalle à 95 %, le nombre de paires et la répartition, jamais la moyenne seule.
- Ne pas rejeter une idée parce que son intervalle contient zéro : la dire incertaine.
- Confirmer sur des textes qui n'ont pas servi à régler.
- Distinguer mesuré, estimé, déduit et simulé.
- Garder les données brutes et les essais ratés.
- Une optimisation ne change ni les poids, ni le choix des experts, ni la loi qui tire les mots. Une
  équivalence seulement mesurée est annoncée comme telle.

Un réglage tiré des mesures d'un modèle ne s'allume que pour ce modèle.

## Règles de code

- Une règle pour tous les cas. Une modification supprime le mécanisme qu'elle remplace.
- Une règle fixe d'abord ; un estimateur seulement s'il bat une base simple.
- Les tests contrôlent le comportement, pas l'écriture du code.
- Un commentaire donne la règle, sa raison et un chiffre.
- Cinq couches, chacune ne dépend que de celles du dessous :
  1. l'interface (`server/`, `plouf`, `install/`, `app/`), qui ne parle au moteur que par son protocole ;
  2. le moteur (`runtime/engine/`), qui n'utilise du modèle que ses en-têtes d'interface, sauf
     l'assemblage (`Bootstrap`, `NativeArguments`, `RuntimeResources`, `StreamedMemoryPlan`) ;
  3. le modèle (`runtime/model/`) ;
  4. les opérateurs (`runtime/ops/`) ;
  5. les noyaux Metal (`runtime/metal/`).
- `make architecture-check` contrôle ces couches. Sa liste d'exceptions ne peut que raccourcir.
- Ce qu'un groupe de threads transmet à un autre passe par des pointeurs `coherent(device)` des deux
  côtés, entre les barrières de `kernels/common/split_reduce.h`. `make kernel-memory-check` le contrôle.
