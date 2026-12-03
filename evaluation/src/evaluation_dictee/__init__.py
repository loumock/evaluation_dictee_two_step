"""Évaluation automatique de dictées manuscrites (DEPP × SSP Lab Insee).

Point d'entrée : ``evaluation-dictee`` (voir :mod:`evaluation_dictee.cli`).
Les imports lourds (torch, transformers, kraken) sont différés : la CLI
(``--list-models``, ``--dry-run``) fonctionne sans dépendances GPU.
"""

__version__ = "0.1.0"
