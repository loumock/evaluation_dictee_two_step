# CLAUDE.md

> Ce fichier existe pour les outils qui ne lisent pas `AGENTS.md`
> nativement (Claude Code et autres). OpenCode, Codex et les agents
> standards chargent `AGENTS.md` directement — le lire est la même chose.

**Commencez par lire [`AGENTS.md`](AGENTS.md).** C'est le guide de travail du
projet pour tout agent IA :

1. **Règle d'or** : `AGENTS.md` est mis à jour **dans le même commit** que
   toute modification du code (structure, CLI, conventions, commandes,
   dépendances) — un `AGENTS.md` obsolète est un bug.
2. **Journal d'avancement** (en tête du fichier) : l'état du projet en
   continu — lire « En cours » et « Discuté / À faire » **avant** de
   commencer, mettre à jour (Fait / En cours, avec la date) **avant** de
   terminer.
3. **Invariants et pièges** : données d'élèves mineurs jamais versionnées,
   secrets en variables d'environnement, modèles via le registre, etc.

Tout le reste (structure du dépôt, environnement `uv`, commandes,
architecture, conventions de code) est dans `AGENTS.md` — il est la mémoire
vivante du projet : l'alimenter en continu, ne jamais l'effacer sans raison.
