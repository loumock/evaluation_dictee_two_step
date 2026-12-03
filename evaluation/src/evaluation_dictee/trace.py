"""Traçage Langfuse (optionnel).

Convention du projet : une *session* par run, une *trace* par copie, étapes
imbriquées par module. Si les clés Langfuse ne sont pas configurées (ou si la
bibliothèque n'est pas installée), le traçage devient un **no-op silencieux** :
la pipeline tourne sans dépendre de la disponibilité du traçage.
"""

from __future__ import annotations

import os


class _NoOp:
    """Substitut sans effet : mêmes méthodes que le client Langfuse utilisé ici."""

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return _NoOp()

        return _noop

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def flush(self):
        return None


def tracing_enabled() -> bool:
    """True si les clés Langfuse sont présentes dans l'environnement."""
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def get_client():
    """Retourne un client Langfuse, ou un no-op si non configuré/non installé."""
    if not tracing_enabled():
        return _NoOp()
    try:
        from langfuse import Langfuse

        return Langfuse()
    except ImportError:
        return _NoOp()
