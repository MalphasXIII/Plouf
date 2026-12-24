# Sécurité

Signaler une faille en privé au responsable de Plouf, avec la version (`./plouf --version`), celle de
macOS et les étapes pour la reproduire. Retirer d'abord les secrets, les conversations et les chemins
personnels.

## Ouvrir le serveur au réseau

Par défaut, Plouf n'écoute que sur `127.0.0.1` et ne demande aucune clé. Avant de l'ouvrir avec `--host` :

- donner une clé avec `PLOUF_API_KEY` ou `--api-key`. Les requêtes la présentent en jeton Bearer ou dans
  `x-api-key` ;
- se méfier de `--allowed-origin '*'`, qui laisse toute page web ouverte sur un appareil du réseau
  utiliser le serveur.

Un serveur ouvert sans clé ni proxy n'est pas protégé : toute personne du réseau peut l'utiliser.

## Fichiers qui peuvent contenir des conversations

- les traces de plantage, écrites seulement avec `PLOUF_CRASH_TRACE=1` ;
- les enregistrements de `PLOUF_RECORD`, `PLOUF_FINAL_DUMP` et `PLOUF_HIDDEN_DUMP`, éteints par défaut ;
- le cache sur disque, décrit dans [Server](docs/server.md#ssd-cache).
