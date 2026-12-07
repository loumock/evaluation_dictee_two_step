"""Politique de transcription du projet (unique, identique train/val/test).

Une seule politique doit être appliquée **partout** : les **fautes d'élèves
sont conservées** (aucune normalisation orthographique) ; seules la forme et
les espaces sont normalisés. Mélanger des politiques de transcription dégrade
le modèle — vérifier la politique des données externes avant de les ajouter.

Conventions (à valider sur le corpus, puis figées) :

- **Unicode NFC** imposé à l'entraînement ET à l'évaluation (Kraken : option
  ``-u`` / ``--unicode-normalization``).
- **Apostrophes** : typographiques (``’`` ``‘``) → droite (``'``).
- **Espaces** : multiples → un seul ; les retours à la ligne de la référence
  (les lignes) sont conservés.
- **Gap / ratures / césures** : fixer une règle explicite (ex. gap = texte
  manquant reproduit tel quel dans la référence ; rature = texte barré
  conservé) et l'appliquer de la même façon partout.
"""

from __future__ import annotations

import unicodedata

from .. import metrics


def nfc(s: str) -> str:
    """Normalisation Unicode NFC (idempotente)."""
    return unicodedata.normalize("NFC", s)


def normalize_line(s: str) -> str:
    """Forme canonique d'une ligne : NFC + apostrophes + espaces compressés.

    Délègue à :func:`evaluation_dictee.metrics.norm_strict` (pas de
    normalisation orthographique) : les fautes sont préservées.
    """
    return metrics.norm_strict(nfc(s))


def normalize_doc(s: str) -> str:
    """Forme canonique d'un document multi-lignes (lignes conservées)."""
    return "\n".join(normalize_line(line) for line in s.splitlines())
