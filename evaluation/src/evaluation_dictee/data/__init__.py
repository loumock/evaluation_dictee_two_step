"""Accès aux données : S3 transparent, références TEI, appariement des pages.

Convention du projet : un chemin ``s3://…`` se lit comme un chemin local
(identifiants injectés sur Onyxia ; l'endpoint est normalisé par
:mod:`evaluation_dictee.envfix`). En dehors du SSP Cloud, on pointe
``data.scans`` / ``data.annotations`` du YAML vers des dossiers locaux.
"""

from .loaders import DATA_ROOTS, DataAccess, load_expert_codes, tei_to_text

__all__ = ["DATA_ROOTS", "DataAccess", "load_expert_codes", "tei_to_text"]
