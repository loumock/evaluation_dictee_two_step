"""Point d'entrée : ``python -m evaluation_dictee.annotate``.

Lance le serveur d'annotation (voir :mod:`evaluation_dictee.annotate.server`).
"""

from __future__ import annotations

import sys

from .server import serve

if __name__ == "__main__":
    sys.exit(serve())
