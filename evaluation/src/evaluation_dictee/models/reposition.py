"""Repositionnement des mots intercalés (étape 2 du pipeline HTR).

Les élèves d'une dictée manuscrite mettent parfois un mot **oublié** sur une
ligne à part et tracent une flèche / un caret (^) vers l'endroit où il doit
aller. Cette écriture est invisible au HTR **texte** (le mot apparaît comme une
ligne isolée, la flèche n'est pas transcrite) : l'élagage (étape 1) la conserve
correctement (c'est bien du texte de la dictée) mais la laisse **à sa place
brute**, donc le codage aval rate le mot (ex. « retrouvé » codé absent au lieu
d'erreur).

Cette étape repositionne ces mots. Principe : le **signal visuel** (flèche /
caret) est détecté par un VLM servi sur le scan (recadrage autour du mot isolé),
puis le **déplacement est déterministe** : le mot isolé est inséré juste avant
le mot cible (celui vers lequel pointe la flèche), dans la transcription
élaguée. Le LLM/VLM ne décide donc que de *si* et *où* (cible) ; il ne réécrit
aucun mot.

Garde-fou de fidélité : le repositionnement ne déplace que des mots — le
**multisous-ensemble de mots** de la sortie doit être **égal** à celui de la
sortie de l'élagage (mêmes mots, mêmes effectifs) : aucun mot créé, supprimé ou
corrigé (invariant : la transcription n'est jamais corrigée). Toute violation
→ on retombe sur la transcription élaguée, sans repositionnement.

Ce module est volontairement séparé de ``coding.py`` (l'élagage y est
purement supprimatif et ne connaît pas l'image) : chaque étape a une
seule responsabilité et ses propres garde-fous.
"""

from __future__ import annotations

import base64
import io
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

#: Têtes imprimées / codes / numéros / bruits OCR : pas des mots manuscrits
#: intercalés, à exclure des candidats (évite d'interroger le VLM pour rien).
_EXCLU = re.compile(
    r"^(situation\s*\d|dictée|dictéo|dict\d*|ministère.*|depp|b\d|e\d{2,}|p[aâ]ge?\s*\d|"
    r"n°?|m°?|\d+$|['\u2018\u2019\"\s~_-]+$)$",
    re.IGNORECASE,
)
#: Ponctuation de phrase : une ligne qui en porte n'est pas un mot isolé.
_PONCT = re.compile(r"[.,!?;:\"\u201c\u201d]")


def est_mot_isole(texte: str) -> bool:
    """Indique si une ligne de segmentation est un « mot isolé » candidat.

    Un mot intercalé est écrit par l'élève sur une ligne à part : 1 à 2 mots,
    sans ponctuation de phrase, hors têtes imprimées / codes / numéros.

    Args:
        texte: texte d'une ligne de segmentation HTR.

    Returns:
        ``True`` si la ligne est un candidat mot isolé.
    """
    ls = texte.strip()
    if not ls:
        return False
    if not (1 <= len(ls.split()) <= 2):
        return False
    if _PONCT.search(ls):
        return False
    if _EXCLU.search(ls):
        return False
    # un simple numéro / code / symbole n'est pas un mot
    if re.fullmatch(r"[\d\W_]+", ls):
        return False
    return True


def _normaliser(mot: str) -> str:
    """Normalisation d'un mot pour la comparaison (NFC, minuscules, apostrophe)."""
    import unicodedata

    return unicodedata.normalize("NFC", mot).lower().replace("’", "'").strip(".,;:!?)(")


def _mots(texte: str) -> list[str]:
    """Mots non vides d'un texte (séparés par les espaces)."""
    return [t for t in texte.split() if t]


def _ratio(a: str, b: str) -> float:
    """Similarité de deux mots normalisés (0..1)."""
    return SequenceMatcher(None, _normaliser(a), _normaliser(b)).ratio()


def _recadrer_b64(img_path: Path, lignes: list[dict], idx: int, scale: int = 3) -> str:
    """Recadre la zone (ligne idx ± 2, marge) autour d'un mot isolé, en b64.

    Args:
        img_path: chemin du scan (PNG/TIFF).
        lignes: lignes de segmentation ``{"bbox": [x1,y1,x2,y2], "text": …}``.
        idx: index de la ligne du mot isolé.
        scale: facteur de redimensionnement (lisibilité VLM).

    Returns:
        La image recadrée encodée en base64 (PNG).
    """
    from PIL import Image  # import différé : PIL n'est pas requis ailleurs ici

    im = Image.open(img_path).convert("L")
    boxs = [lignes[i]["bbox"] for i in range(max(0, idx - 2), min(len(lignes), idx + 3))]
    x1 = max(0, min(float(b[0]) for b in boxs) - 120)
    y1 = min(float(b[1]) for b in boxs)
    x2 = min(float(im.width), max(float(b[2]) for b in boxs) + 120)
    y2 = max(float(b[3]) for b in boxs)
    crop = im.crop((int(x1), int(y1), int(x2), int(y2)))
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


_PROMPT = (
    "Extrait zoomé d'une dictée manuscrite d'élève. Le mot « {mot} » est écrit "
    "sur une ligne à part. Réponds en JSON compact (uniquement le JSON) :\n"
    "{{\n"
    '  "fleche": true/false,  // une flèche DESSINÉE à la main partant du mot vers le texte\n'
    '  "rature": true/false,  // un caret (^) / trait d\'insertion dessiné autour du mot\n'
    '  "cible": "le MOT DU TEXTE (orthographe correcte) vers lequel flèche/caret '
    'pointe, ou null",\n'
    '  "direction": "sens du trait (bas, haut, bas-droite…), ou null",\n'
    '  "description": "1 phrase max (ou \'rien de notable\')"\n'
    "}}\n"
    "Sois strict : ne signale flèche/caret que si tu vois clairement un trait "
    "DESSINÉ formant une flèche ou un 'v' de caret. Une ligne de cahier, un "
    "simple trait de texte ou un soulignement normal ne comptent pas. La cible "
    "doit être un mot du texte de la dictée vers lequel le trait pointe."
)


def _detecter_insertion(model, img_path: Path, lignes: list[dict], idx: int, mot: str) -> dict:
    """Demande au VLM s'il y a une flèche/caret autour du mot et sa cible.

    Args:
        model: ``ServedVisionModel`` (VLM servi).
        img_path: chemin du scan.
        lignes: lignes de segmentation.
        idx: index de la ligne du mot isolé.
        mot: texte du mot isolé.

    Returns:
        ``{"fleche": bool, "rature": bool, "cible": str|None, "direction": str|None}``.
    """
    b64 = _recadrer_b64(img_path, lignes, idx)
    raw = model._chat(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _PROMPT.format(mot=mot)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=512,
    )
    out: dict = {"fleche": False, "rature": False, "cible": None, "direction": None}
    s, e = raw.find("{"), raw.rfind("}")
    if s == -1 or e <= s:
        return out
    try:
        j = json.loads(raw[s : e + 1])
    except json.JSONDecodeError:
        return out
    out["fleche"] = bool(j.get("fleche", j.get("flèche")))
    out["rature"] = bool(j.get("rature"))
    cible = j.get("cible")
    out["cible"] = cible.strip() if isinstance(cible, str) and cible.strip() else None
    out["direction"] = j.get("direction")
    return out


def _trouver_cible(
    cible: str, lignes_txt: list[list[str]], pref_idx: int
) -> tuple[int, int] | None:
    """Localise le mot cible (orthographe de l'élève) dans la transcription.

    Args:
        cible: mot cible en orthographe correcte (vu par le VLM).
        lignes_txt: transcription en ``[[mot, …], …]`` (une liste par ligne).
        pref_idx: index de ligne de préférence (proche du mot isolé).

    Returns:
        ``(index_ligne, index_mot)`` de l'occurrence la plus proche et la plus
        similaire, ou ``None`` si aucun mot n'atteint le seuil de similarité.
    """
    seuil = 0.6
    best: tuple[float, int, int, int] | None = None  # (ratio, dist_ligne, i, j)
    for i, mots in enumerate(lignes_txt):
        for j, m in enumerate(mots):
            r = _ratio(cible, m)
            if r < seuil:
                continue
            dist = abs(i - pref_idx)
            cand = (r, -dist, i, j)
            # on veut le ratio max, puis la distance min
            if best is None or (r, -dist) > (best[0], best[1]):
                best = cand
    if best is None:
        return None
    return best[2], best[3]


def _appliquer_deplacement(
    lignes_txt: list[list[str]], iso_idx: int, iso_mot: str, cible_ij: tuple[int, int]
) -> bool:
    """Déplace le mot isolé juste avant le mot cible, in place.

    Args:
        lignes_txt: transcription en ``[[mot, …], …]``, modifiée en place.
        iso_idx: index de ligne contenant le mot isolé.
        iso_mot: le mot isolé (tel que dans la transcription).
        cible_ij: ``(index_ligne, index_mot)`` du mot cible.

    Returns:
        ``True`` si le déplacement a eu lieu, ``False`` sinon (mot non trouvé).
    """
    ci, cj = cible_ij
    # retirer le mot isolé de sa ligne (première occurrence exacte, normalisée)
    norm_iso = _normaliser(iso_mot)
    retire = None
    for j, m in enumerate(lignes_txt[iso_idx]):
        if _normaliser(m) == norm_iso:
            retire = j
            break
    if retire is None:
        # le mot isolé n'est pas intact dans sa ligne (fusionné ?) : on ne bouge rien
        return False
    del lignes_txt[iso_idx][retire]
    if not lignes_txt[iso_idx]:
        # la ligne du mot isolé est devenue vide : on la retire
        del lignes_txt[iso_idx]
    # la position du cible peut avoir bougé si la ligne retirée était avant
    if iso_idx < ci:
        ci -= 1
    # ré-insérer juste avant le mot cible
    lignes_txt[ci].insert(cj, iso_mot)
    return True


def repositionner_mots_intercales(
    model,
    elaguee: str,
    lignes: list[dict],
    img_path: Path,
) -> tuple[str, list[dict]]:
    """Étape 2 : repositionne les mots intercalés (mot isolé + flèche/caret).

    Pour chaque ligne de segmentation identifiée « mot isolé », le VLM indique
    s'il y a une flèche / un caret dessinés et vers quel mot du texte ils
    pointent. Si oui, le mot isolé est déplacé (déterministement) juste avant
    cette cible dans la transcription élaguée. Garde-fou : le multisous-ensemble
    de mots de la sortie doit rester **égal** à celui de l'élagage (aucun mot
    créé/supprimé) ; sinon retombée sur l'élaguée sans déplacement.

    Args:
        model: ``ServedVisionModel`` (VLM servi).
        elaguee: transcription élaguée (sortie de l'étape 1).
        lignes: lignes de segmentation ``{"bbox": …, "text": …}``.
        img_path: chemin du scan de la copie.

    Returns:
        ``(transcription_repositionnee, repositionnements)`` où
        ``repositionnements`` est la liste des
        ``{"mot", "ligne", "cible", "direction", "fleche", "rature", "applied"}``.
    """
    from collections import Counter

    lignes_txt: list[list[str]] = [_mots(ligne) for ligne in elaguee.splitlines()]
    repositionnements: list[dict] = []

    # candidats mot isolé (lignes de segmentation), du plus bas au plus haut
    # (pour que les indexes de lignes de la segmentation restent valides)
    candidats = [
        (i, lignes[i]["text"].strip())
        for i in range(len(lignes))
        if est_mot_isole(lignes[i]["text"])
    ]
    for idx, mot in reversed(candidats):
        det = _detecter_insertion(model, img_path, lignes, idx, mot)
        if not (det["fleche"] or det["rature"]) or not det["cible"]:
            continue
        # localiser le mot isolé dans la transcription élaguée (sa ligne)
        norm_iso = _normaliser(mot)
        iso_idx = None
        for i, mots in enumerate(lignes_txt):
            if any(_normaliser(m) == norm_iso for m in mots):
                iso_idx = i
                break
        if iso_idx is None:
            # le mot n'est pas dans l'élagué (supprimé par l'élagage) : on ignore
            repositionnements.append(
                {
                    "mot": mot,
                    "ligne": idx,
                    "cible": det["cible"],
                    "direction": det["direction"],
                    "fleche": det["fleche"],
                    "rature": det["rature"],
                    "applied": False,
                    "raison": "mot absent de la transcription élaguée",
                }
            )
            continue
        cible_ij = _trouver_cible(det["cible"], lignes_txt, pref_idx=iso_idx)
        if cible_ij is None:
            repositionnements.append(
                {
                    "mot": mot,
                    "ligne": idx,
                    "cible": det["cible"],
                    "direction": det["direction"],
                    "fleche": det["fleche"],
                    "rature": det["rature"],
                    "applied": False,
                    "raison": "cible introuvable dans la transcription",
                }
            )
            continue
        ok = _appliquer_deplacement(lignes_txt, iso_idx, mot, cible_ij)
        repositionnements.append(
            {
                "mot": mot,
                "ligne": idx,
                "cible": det["cible"],
                "direction": det["direction"],
                "fleche": det["fleche"],
                "rature": det["rature"],
                "applied": ok,
                "raison": None if ok else "déplacement impossible",
            }
        )

    repositionnee = "\n".join(" ".join(mots) for mots in lignes_txt if mots)
    # Garde-fou : le repositionnement ne déplace que des mots — le multisous-
    # ensemble doit rester égal (aucun mot créé/supprimé/corrigé).
    if Counter(repositionnee.split()) != Counter(elaguee.split()):
        bloques = [
            {**rep, "applied": False, "raison": "garde-fou multiset violé"}
            for rep in repositionnements
        ]
        return elaguee, bloques
    return repositionnee, repositionnements
