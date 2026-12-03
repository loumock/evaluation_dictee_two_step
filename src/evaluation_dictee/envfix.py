"""Préparation de l'environnement, à appeler AVANT tout import de torch/kraken.

Deux correctifs indispensables sur le SSP Cloud :

1. **C_INCLUDE_PATH** — le python du venv est souvent un CPython système sans
   en-têtes de développement (``Python.h`` manquant). La 1re compilation du
   driver CUDA de triton échoue alors avec ``fatal error: Python.h: No such
   file``. On pointe donc ``C_INCLUDE_PATH`` vers l'inclusion d'une CPython
   3.12 gérée par ``uv`` (si présente). C'est un correctif d'environnement,
   pas de dépendance : il n'y a rien d'autre à installer.

2. **S3 (MinIO)** — l'endpoint est forcé pour que ``s3fs`` / boto aient le
   bon ``AWS_ENDPOINT_URL``. Sur Onyxia les identifiants sont injectés
   automatiquement ; on ne fait que normaliser l'endpoint.

Cette fonction est idempotente : on l'appelle au début de la CLI, avant
qu'aucun module lourd ne soit chargé.
"""

from __future__ import annotations

import os
from pathlib import Path

_DONE = False


def _fix_include_path() -> None:
    """Pointe C_INCLUDE_PATH vers un Python.h 3.12 (uv) si le python local n'en a pas."""
    uv_pythons = Path.home() / ".local" / "share" / "uv" / "python"
    if not uv_pythons.is_dir():
        return
    incs = sorted(uv_pythons.glob("cpython-3.12*/include/python3.12"))
    inc = next((d for d in incs if (d / "Python.h").is_file()), None)
    if inc is None:
        return
    existing = os.environ.get("C_INCLUDE_PATH", "")
    if str(inc) in existing.split(os.pathsep):
        return
    os.environ["C_INCLUDE_PATH"] = str(inc) + os.pathsep + existing
    print(f"[envfix] C_INCLUDE_PATH -> {inc}")


def _fix_s3() -> None:
    """Normalise l'endpoint S3 (MinIO) pour s3fs/boto."""
    endpoint = (os.environ.get("AWS_S3_ENDPOINT") or "").strip()
    if not endpoint:
        endpoint = "minio.lab.sspcloud.fr"
    if not endpoint.startswith("http"):
        endpoint = "https://" + endpoint
    os.environ.setdefault("AWS_S3_ENDPOINT", endpoint)
    os.environ.setdefault("AWS_ENDPOINT_URL", endpoint)


def prepare_environment() -> None:
    """Applique tous les correctifs d'environnement (idempotent).

    Returns:
        Rien. À appeler une fois, avant tout import de torch/kraken.
    """
    global _DONE
    if _DONE:
        return
    _DONE = True
    _fix_include_path()
    _fix_s3()
