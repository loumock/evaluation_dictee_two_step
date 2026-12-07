"""Construction des paires ligne ↔ texte par alignement (le goulot du projet).

Seule une petite part des pages a le **bon nombre de lignes** (découpage
parfait) : on ne peut donc pas appairer par position. On aligne à la place la
séquence de lignes lues (sortie TrOCR) sur la séquence de lignes de référence
(TEI), en tolérant fusions/coupures, et on ne garde que les paires dont le CER
est sous un seuil.

> Vérifier à la main un échantillon de paires (en local, sans coller de texte
> d'élève) avant d'entraîner. Mieux : corriger les lignes dans eScriptorium sur
> quelques dizaines de pages.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import metrics
from ..data import DataAccess
from .normalize import normalize_line
from .splits import derive_student_id


def pair_lines(
    ref_lines: list[str],
    pred_lines: list[str],
    max_cer: float = 0.30,
    gap_cost: float = 1.0,
) -> list[tuple[int, int, float]]:
    """Apparie les lignes de référence aux lignes prédites, en conservant l'ordre.

    Alignement dynamique (type Needleman-Wunsch) sur la matrice des CER : gère
    les fusions (1 ref ↔ 2 pred) et coupures (2 ref ↔ 1 pred) via des gaps.

    Args:
        ref_lines: lignes de référence (texte humain, fautes préservées).
        pred_lines: lignes prédites (transcription, même ordre de lecture).
        max_cer: seuil ; une paire n'est conservée que si CER(ref, pred) <= max_cer.
        gap_cost: coût d'une ligne non appariée, sur l'échelle du CER (1.0 = une
            ligne entière d'erreur).

    Returns:
        Liste de ``(ref_idx, pred_idx, cer)`` triée par ``ref_idx``.
    """
    r = [normalize_line(x) for x in ref_lines]
    p = [normalize_line(x) for x in pred_lines]
    nref, npred = len(r), len(p)
    if nref == 0 or npred == 0:
        return []

    cost = np.empty((nref, npred), dtype=float)
    for i in range(nref):
        for j in range(npred):
            cost[i, j] = metrics.error_rate(r[i], p[j])

    INF = np.inf
    dp = np.full((nref + 1, npred + 1), INF, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, nref + 1):
        dp[i, 0] = i * gap_cost
    for j in range(1, npred + 1):
        dp[0, j] = j * gap_cost
    for i in range(1, nref + 1):
        for j in range(1, npred + 1):
            dp[i, j] = min(
                dp[i - 1, j - 1] + cost[i - 1, j - 1],  # appariement
                dp[i - 1, j] + gap_cost,  # ligne ref manquante
                dp[i, j - 1] + gap_cost,  # ligne pred en trop
            )

    path: list[tuple[int, int]] = []
    i, j = nref, npred
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j - 1] + cost[i - 1, j - 1]:
            path.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif dp[i, j] == dp[i - 1, j] + gap_cost:
            i -= 1
        else:
            j -= 1

    pairs = [(ri, pj, float(cost[ri, pj])) for ri, pj in reversed(path) if cost[ri, pj] <= max_cer]
    pairs.sort()
    return pairs


def build_training_pairs(
    page: tuple[str, str, str],
    da: DataAccess,
    segmenter,
    transcriber,
    max_cer: float = 0.30,
) -> list[tuple[Image.Image, str, float]]:
    """Produit les paires (image de ligne, texte de référence, CER) d'une page.

    Args:
        page: ``(page_id, scan_path, annotation_path)`` (voir DataAccess).
        da: instance de :class:`evaluation_dictee.data.DataAccess`.
        segmenter: segmenter de lignes (``.segment`` / ``.crop``).
        transcriber: transcripteur (``.transcribe`` sur une liste de crops).
        max_cer: seuil de CER pour retenir une paire.

    Returns:
        Liste de ``(crop_PIL, ref_text, cer, meta)`` (``meta`` = dict avec
        ``page_id`` et ``student``).
    """
    page_id, scan_path, ann_path = page
    im = da.load_image(scan_path)
    ref_text = da.read_reference(ann_path)
    ref_lines = [line for line in ref_text.splitlines() if line.strip()]

    lines = segmenter.segment(im)
    crops = [segmenter.crop(im, line) for line in lines]
    pred_lines = transcriber.transcribe(crops) if crops else []

    meta = {"page_id": page_id, "student": derive_student_id(page_id)}
    out: list[tuple[Image.Image, str, float, dict]] = []
    for ri, pj, cer in pair_lines(ref_lines, pred_lines, max_cer=max_cer):
        out.append((crops[pj], ref_lines[ri], cer, meta))
    return out


def save_pairs(pairs, out_dir: str | Path) -> Path:
    """Persiste des paires (image, texte) : images PNG + manifest ``pairs.jsonl``.

    Args:
        pairs: itérable de ``(image_PIL, texte, cer)`` ou
            ``(image_PIL, texte, cer, meta)`` (``meta`` = dict fusionné dans le
            manifest, ex. ``{"student": …, "level": …}``).
        out_dir: dossier de destination (créé s'il est absent).

    Returns:
        Le chemin du manifest écrit.
    """
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "pairs.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for k, item in enumerate(pairs):
            im, text, cer = item[0], item[1], item[2]
            name = f"line_{k:06d}.png"
            im.convert("RGB").save(out / name)
            rec = {"image": name, "text": text, "cer": float(cer)}
            if len(item) > 3 and item[3]:
                rec.update(item[3])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return manifest


def load_pairs(path: str | Path):
    """Relit des paires sauvegardées par :func:`save_pairs`.

    Yields:
        Des tuples ``(image_PIL, texte, cer, meta)`` (``meta`` = dict, évent.
        vide : contient ``student``/``level``/``page_id`` si présents).
    """
    d = Path(path).expanduser()
    with open(d / "pairs.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            with Image.open(d / rec["image"]) as im:
                im.load()
                im = im.convert("RGB")
            meta = {k: v for k, v in rec.items() if k not in ("image", "text", "cer")}
            yield im, rec["text"], float(rec.get("cer", 0.0)), meta
