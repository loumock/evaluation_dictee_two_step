"""Fidélité aux fautes + intervalles de confiance par élève.

Métrique la plus importante du projet : un HTR qui **corrige** silencieusement
une faute d'élève (écrire « elles mangent » au lieu du « elles mange » de
l'élève) efface la matière à coder. On mesure :

- **fautes conservées** : la prédiction garde l'écart de la référence ;
- **fausses corrections** : la référence contient une faute mais la prédiction
  écrit la forme standard.

Pour détecter les fautes, il faut une version *corrigée* de la référence
(orthographe standard) — fournie par la version normalisée de Scoledit.

Les lignes d'une copie ne sont pas indépendantes : le bootstrap
rééchantillonne les **élèves**, pas les lignes.
"""

from __future__ import annotations

from difflib import SequenceMatcher

import numpy as np

from .normalize import normalize_line


def _words(s: str) -> list[str]:
    return normalize_line(s).split()


def _align_map(src: list[str], dst: list[str]) -> dict[int, int]:
    """Indices de ``src`` → indices de ``dst`` (appariement ordonné, par blocs)."""
    matcher = SequenceMatcher(None, src, dst, autojunk=False)
    mapping: dict[int, int] = {}
    for tag, i0, i1, j0, j1 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i1 - i0):
                mapping[i0 + k] = j0 + k
        elif tag == "replace":
            for k in range(min(i1 - i0, j1 - j0)):
                mapping[i0 + k] = j0 + k
    return mapping


def fidelity_metrics(ref_faulty: str, ref_correct: str, hyp: str) -> dict:
    """Compare la prédiction à la référence fautive ET à la référence corrigée.

    Args:
        ref_faulty: texte de référence avec les fautes de l'élève.
        ref_correct: même texte en orthographe standard (Scoledit normalisé).
        hyp: texte prédit par le modèle.

    Returns:
        ``n_faults``, ``faults_preserved``, ``false_corrections``,
        ``preservation_rate``, ``false_correction_rate``.
    """
    rf = _words(ref_faulty)
    rc = _words(ref_correct)
    hy = _words(hyp)
    n = min(len(rf), len(rc))
    rf, rc = rf[:n], rc[:n]

    rc_to_hy = _align_map(rc, hy)
    n_faults = 0
    preserved = 0
    false_corr = 0
    for i in range(n):
        if rf[i] == rc[i]:
            continue  # pas une faute
        n_faults += 1
        j = rc_to_hy.get(i)
        if j is None or j >= len(hy):
            continue  # mot absent de la prédiction
        if hy[j] == rc[i] and hy[j] != rf[i]:
            false_corr += 1
        elif hy[j] == rf[i]:
            preserved += 1

    return {
        "n_faults": n_faults,
        "faults_preserved": preserved,
        "false_corrections": false_corr,
        "preservation_rate": preserved / n_faults if n_faults else None,
        "false_correction_rate": false_corr / n_faults if n_faults else None,
    }


def per_student_bootstrap(
    student_scores: dict[str, float],
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """IC par rééchantillonnage des **élèves** (pas des lignes).

    Args:
        student_scores: ``{student_id: score}`` (ex. CER moyen par élève).
        n_boot: nombre de rééchantillons.
        seed: graine.
        ci: niveau de confiance (0.95 par défaut).

    Returns:
        ``{"mean", "ci_low", "ci_high", "n_students"}`` (None si vide).
    """
    students = list(student_scores)
    vals = np.array([student_scores[s] for s in students], dtype=float)
    if len(vals) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_students": 0}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(vals), size=len(vals))
        boots[b] = vals[idx].mean()
    lo = ci / 2.0
    return {
        "mean": float(vals.mean()),
        "ci_low": float(np.percentile(boots, 100 * lo)),
        "ci_high": float(np.percentile(boots, 100 * (1 - lo))),
        "n_students": len(vals),
    }
