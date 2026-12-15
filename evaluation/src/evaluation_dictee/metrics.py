"""Métriques d'évaluation (CER / WER, strict et tolérant, décomposition des erreurs).

Deux niveaux de normalisation :

- **strict** : uniquement l'unicodation NFC et la compression des espaces.
  On compare les caractères tels que l'élève les a écrits (accents compris).
- **tolérant** : en plus, on passe en minuscule, on retire les accents et la
  ponctuation. Sert à isoler les erreurs « de fond » (orthographe) des
  erreurs de lecture de surface (accents, casse, ponctuation).

Aucune normalisation orthographique : les fautes d'élèves doivent être
préservées pour pouvoir être codées.
"""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import Levenshtein


def norm_strict(s: str) -> str:
    """Normalisation stricte : NFC, apostrophes typographiques, espaces compressés."""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(s.split())


def norm_tolerant(s: str) -> str:
    """Normalisation tolérante : strict + minuscules + sans accents ni ponctuation."""
    s = norm_strict(s).lower()
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^\w\s]|_", " ", s)
    return " ".join(s.split())


def error_rate(ref: str, hyp: str) -> float:
    """Taux d'erreur de Levenshtein (distance / longueur de la référence)."""
    return Levenshtein.distance(ref, hyp) / max(len(ref), 1)


def word_error_rate(ref: str, hyp: str) -> float:
    """Vrai WER : distance de Levenshtein sur les suites de mots / nb de mots réf.

    :func:`error_rate` est au niveau caractère ; ici la distance est comptée
    entre séquences de mots (WER standard). Utile pour le texte corrigé, où
    une faute de mot entière est l'unité pertinente.

    Returns:
        Le WER, ou 0.0 si la référence est vide.
    """
    rw, hw = ref.split(), hyp.split()
    if not rw:
        return 0.0
    return Levenshtein.distance(rw, hw) / len(rw)


def sdi_counts(ref: str, hyp: str) -> tuple[int, int, int]:
    """Compte les substitutions, suppressions et insertions (opérations SDI).

    Returns:
        (substitutions, suppressions, insertions).
    """
    c = {"replace": 0, "delete": 0, "insert": 0}
    for op in Levenshtein.editops(ref, hyp):
        c[op.tag] += 1
    return c["replace"], c["delete"], c["insert"]


def evaluate_page(record: dict) -> dict:
    """Évalue une page : référence vs hypothèse.

    Args:
        record: dictionnaire avec au minimum ``reference``, ``hypothesis``,
            ``n_lines``, ``t_seg``, ``t_htr``.

    Returns:
        Dictionnaire de métriques : CER/WER strict et tolérant, taux SDI,
        ratio de longueur, nombre de lignes et temps.
    """
    ref_s, hyp_s = norm_strict(record["reference"]), norm_strict(record["hypothesis"])
    ref_t, hyp_t = norm_tolerant(record["reference"]), norm_tolerant(record["hypothesis"])
    sub, dele, ins = sdi_counts(ref_s, hyp_s)
    n = max(len(ref_s), 1)
    ref_lines = [line for line in record["reference"].splitlines() if line.strip()]
    return {
        "cer_strict": error_rate(ref_s, hyp_s),
        "wer_strict": error_rate(" ".join(ref_s.split()), " ".join(hyp_s.split())),
        "cer_tolerant": error_rate(ref_t, hyp_t),
        "wer_tolerant": error_rate(" ".join(ref_t.split()), " ".join(hyp_t.split())),
        "sub_rate": sub / n,
        "del_rate": dele / n,
        "ins_rate": ins / n,
        "len_ratio": len(hyp_s) / n,
        "n_lines_pred": record.get("n_lines", 0),
        "n_lines_ref": len(ref_lines),
        "t_seg": record.get("t_seg", 0.0),
        "t_htr": record.get("t_htr", 0.0),
    }


def aggregate(metrics_per_page: list[dict]) -> dict:
    """Agrège les métriques par page en moyennes (moyennes des pages).

    Args:
        metrics_per_page: liste des dictionnaires retournés par
            :func:`evaluate_page`.

    Returns:
        Dictionnaire de moyennes, avec ``n_pages``.
    """
    if not metrics_per_page:
        return {"n_pages": 0}
    keys = (
        "cer_strict",
        "wer_strict",
        "cer_tolerant",
        "wer_tolerant",
        "sub_rate",
        "del_rate",
        "ins_rate",
        "len_ratio",
        "n_lines_pred",
        "n_lines_ref",
        "t_seg",
        "t_htr",
    )
    out = {"n_pages": len(metrics_per_page)}
    for k in keys:
        vals = [m[k] for m in metrics_per_page if k in m]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    return out
