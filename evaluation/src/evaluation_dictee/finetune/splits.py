"""Découpage par élève (student_id) — jamais par page ni par ligne.

Le jeu de **test est figé avant tout essai** et on ne règle rien dessus. La
même copie a deux faces (``a`` et ``b``) : elles doivent rester du même côté
pour éviter la fuite de données (deux faces d'un même élève = même écriture).

> TODO (date) : confirmer comment extraire le student_id du nom de fichier de
> page (préfixe numérique ? champ dédié ?). ``derive_student_id`` est le point
> de passage unique à adapter au format réel du corpus.
"""

from __future__ import annotations

import re

import numpy as np

#: Préfixe numérique en tête de l'identifiant de page (défaut de student_id).
_STUDENT_RE = re.compile(r"^(\d+)")


def derive_student_id(page_id: str) -> str:
    """Déduit l'identifiant d'élève depuis l'identifiant de page.

    **Point de passage unique à adapter** au format réel du corpus. Par défaut :
    le préfixe numérique du nom de fichier (``1234a``/``1234b`` → ``1234``).
    Les deux faces (``a``/``b``) d'un même élève doivent produire la **même**
    clé, sinon il y a fuite de données (voir README, pièges).

    Si l'identifiant de page ne commence pas par un numéro (ou si l'élève est
    dans un champ dédié du fichier), **remplacer cette fonction** pour renvoyer
    la vraie clé élève.

    Args:
        page_id: identifiant de page (tige du fichier, ex. ``1234`` ou ``1234a``).

    Returns:
        La clé élève.
    """
    m = _STUDENT_RE.match(page_id)
    return m.group(1) if m else page_id


def student_split(
    page_ids: list[str],
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Répartit les pages en train/val/test **par élève** (aucun élève partagé).

    Args:
        page_ids: identifiants de page (les doublons = faces a/b d'une copie).
        test_frac: fraction d'élèves réservée au test (figée, jamais réglée).
        val_frac: fraction d'élèves réservée à la validation.
        seed: graine — fixer une valeur et ne plus la changer.

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}`` de page_ids.
    """
    students: dict[str, list[str]] = {}
    for pid in page_ids:
        students.setdefault(derive_student_id(pid), []).append(pid)
    keys = sorted(students)
    if len(keys) < 3:
        raise ValueError(f"Impossible de découper par élève : {len(keys)} élèves (minimum 3).")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    n_test = max(1, int(round(test_frac * len(keys))))
    n_val = max(1, int(round(val_frac * len(keys))))
    n_test = min(n_test, len(keys) - 2)
    n_val = min(n_val, len(keys) - 1 - n_test)
    test_keys = set(keys[k] for k in perm[:n_test])
    val_keys = set(keys[k] for k in perm[n_test : n_test + n_val])

    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for s in keys:
        bucket = "test" if s in test_keys else "val" if s in val_keys else "train"
        out[bucket].extend(students[s])
    return out
