"""Étape 3 — codage des items.

La dictée est **la même pour tous les élèves** : le texte attendu est connu,
ce qui évite un « détecteur de fautes » généraliste. Trois modes :

- ``alignment`` : alignement de la transcription sur le texte attendu +
  règles de comparaison à la grille. Déterministe, reproductible, rapide ;
  peut être mis en échec par un mauvais alignement ou des fautes hors grille.
- ``llm`` : un LLM servi reçoit la transcription et la grille, renvoie les
  codes. Plus souple sur les cas ambigus, moins reproductible.
- ``hybrid`` : règles pour les cas non ambigus, LLM pour le reste.

Pour Scoledit (référence = transcription humaine, sans grille), le mode
``alignment`` produit les métriques de page (CER/WER) : c'est l'évaluation de
la transcription, pas du codage par item.

> Vocabulaire des codes (à confirmer sur la grille officielle
> ``configs/grille_dictee_2015.json``) : ``0`` = correct, ``1`` = omission,
> ``3`` = orthographe, ``4`` = grammaire, ``5`` = syntaxe, ``9`` = autre
> erreur. Le schéma ``simplifiee`` réduit à ``{0, 1, 9}``.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher

from .. import metrics

# Correspondance des codes complets vers le schéma simplifié (1/9/0).
_SIMPLIFIEE = {0: 0, 1: 1, 3: 9, 4: 9, 5: 9, 9: 9}


def simplify_code(code, scheme: str):
    """Aplati un code du schéma complet vers le schéma demandé."""
    if scheme == "simplifiee" and code in _SIMPLIFIEE:
        return _SIMPLIFIEE[code]
    return code


# ----------------------------------------------------------------------
# Codage par alignement (déterministe)
# ----------------------------------------------------------------------


def _item_spans(items: list[dict], norm_fn) -> tuple[str, list[tuple[dict, tuple[int, int]]]]:
    """Calcule les segments attendus de chaque item dans le texte de référence.

    Args:
        items: items de la grille, chacun avec un champ ``mot`` (texte attendu).
        norm_fn: fonction de normalisation appliquée aux deux côtés.

    Returns:
        (texte_attendu, [(item, (debut, fin))]) : chaque span reste attaché à
        son item, même si certains items n'ont pas de ``mot``.
    """
    parts = [norm_fn(it.get("mot") or "") for it in items]
    full = " ".join(p for p in parts if p)
    pairs: list[tuple[dict, tuple[int, int]]] = []
    pos = 0
    for it, p in zip(items, parts, strict=True):
        if not p:
            continue  # item sans mot attendu : rien à aligner
        start = full.find(p, pos)
        if start == -1:
            start = pos
        pairs.append((it, (start, start + len(p))))
        pos = start + len(p)
    return full, pairs


def _hyp_span(opcodes: list, a: int, b: int) -> tuple[int, int]:
    """Replie l'intervalle attendu ``[a, b)`` sur la transcription via l'alignement.

    Args:
        opcodes: opcodes de :meth:`difflib.SequenceMatcher.get_opcodes`.
        a, b: bornes de l'intervalle dans le texte attendu (normalisé).

    Returns:
        (debut, fin) de l'intervalle correspondant dans la transcription.
        Un intervalle « delete » (omission) se replie sur un intervalle vide.
    """
    j0: int | None = None
    j1: int | None = None
    for tag, i0, i1, k0, k1 in opcodes:
        if i1 <= a or i0 >= b:
            continue  # pas de chevauchement avec l'intervalle de l'item
        if tag == "equal":
            # Recouper le chevauchement (l'offset dans le bloc i0..i1).
            k0 += max(a, i0) - i0
            k1 = k0 + (min(b, i1) - max(a, i0))
        # « replace » : le bloc entier correspond ; « delete » : k0 == k1.
        if j0 is None:
            j0 = k0
        j1 = max(j1 or 0, k1)
    if j0 is None:
        return 0, 0
    return j0, max(j1, j0)


def align_items(transcription: str, grid: dict, norm_fn=metrics.norm_tolerant) -> list[dict]:
    """Code chaque item en alignant la transcription sur la grille.

    Args:
        transcription: texte transcrit (lignes concaténées).
        grid: grille de codage — ``{"items": [{"id", "mot", "fautes":
            [{"forme", "code"}]}, ...]}`` (``fautes`` optionnel).
        norm_fn: normalisation des deux côtés (tolérante par défaut).

    Returns:
        Liste de codes par item : ``{"id", "attendu", "transcrit", "code",
        "source"}``. ``source`` vaut ``"ok"``, ``"faute_connue"`` ou
        ``"hors_grille"`` (à renvoyer au LLM en mode hybrid).
    """
    items = grid.get("items", [])
    expected, pairs = _item_spans(items, norm_fn)
    hyp = norm_fn(transcription)

    matcher = SequenceMatcher(None, expected, hyp, autojunk=False)
    opcodes = matcher.get_opcodes()
    out: list[dict] = []
    for it, (a, b) in pairs:
        # Zone de la transcription correspondant à l'item, via l'alignement.
        ha, hb = _hyp_span(opcodes, a, b)
        transcrit = hyp[ha:hb]
        attendu = it["mot"]
        known = {norm_fn(f["forme"]): f["code"] for f in it.get("fautes", [])}
        if transcrit == norm_fn(attendu):
            code, source = 0, "ok"
        elif transcrit in known:
            code, source = known[transcrit], "faute_connue"
        elif not transcrit:
            code, source = 1, "omission"
        else:
            code, source = 9, "hors_grille"
        out.append(
            {
                "id": it.get("id"),
                "attendu": attendu,
                "transcrit": transcrit,
                "code": simplify_code(code, grid.get("scheme", "complete")),
                "code_complet": code,
                "source": source,
            }
        )
    return out


# ----------------------------------------------------------------------
# Codage par LLM (servi)
# ----------------------------------------------------------------------


def code_with_llm(model, transcription: str, grid: dict) -> list[dict]:
    """Demande les codes par item à un LLM servi.

    Args:
        model: instance avec un ``_chat(messages)`` (ServedVisionModel ou
            équivalent texte).
        transcription: texte transcrit.
        grid: grille de codage.

    Returns:
        Liste ``{"id", "code"}`` parsée de la réponse JSON du LLM.
    """
    prompt = (
        "Voici la transcription d'une dictée d'élève et la grille de codage. "
        "Pour chaque item, donne le code (voir grille). Réponds uniquement "
        'avec du JSON : {"items": [{"id": .., "code": ..}, ...]}.\n'
        f"Transcription :\n{transcription}\n\n"
        f"Grille : {json.dumps(grid, ensure_ascii=False)}"
    )
    raw = model._chat([{"role": "user", "content": prompt}])
    # Extraire le premier bloc JSON de la réponse.
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []
    return data.get("items", [])


# ----------------------------------------------------------------------
# Fabrique
# ----------------------------------------------------------------------


class AlignmentCoder:
    """Codage par alignement + règles (déterministe)."""

    mode = "alignment"

    def code_page(
        self, transcription: str, reference: str | None = None, grid: dict | None = None
    ) -> dict:
        if grid is not None:
            codes = align_items(transcription, grid)
            return {"kind": "items", "codes": codes}
        # Pas de grille (Scoledit) : évaluation de la transcription.
        m = metrics.evaluate_page(
            {
                "reference": reference or "",
                "hypothesis": transcription,
                "n_lines": 0,
                "t_seg": 0.0,
                "t_htr": 0.0,
            }
        )
        return {"kind": "page", "metrics": m}


class LLMCoder:
    """Codage par LLM servi (nécessite llm.lab)."""

    mode = "llm"

    def __init__(self, model_name: str):
        from .vision import ServedVisionModel

        self.model = ServedVisionModel(model_name)

    def code_page(self, transcription, reference=None, grid=None) -> dict:
        if grid is None:
            raise ValueError("Le codage par LLM nécessite une grille de codage.")
        codes = code_with_llm(self.model, transcription, grid)
        return {"kind": "items", "codes": codes}


class HybridCoder:
    """Règles d'abord, LLM pour les items hors grille (ambigus)."""

    mode = "hybrid"

    def __init__(self, model_name: str):
        from .vision import ServedVisionModel

        self.llm = ServedVisionModel(model_name)

    def code_page(self, transcription, reference=None, grid=None) -> dict:
        base = AlignmentCoder().code_page(transcription, reference, grid)
        if base["kind"] != "items":
            return base
        codes = base["codes"]
        uncertain = [c for c in codes if c["source"] in ("hors_grille", "omission")]
        if uncertain and grid is not None:
            subgrid = {
                "items": [
                    {"id": c["id"], "mot": c["attendu"], "transcrit": c["transcrit"]}
                    for c in uncertain
                ]
            }
            llm_codes = {c["id"]: c for c in code_with_llm(self.llm, transcription, subgrid)}
            for c in codes:
                if c["id"] in llm_codes:
                    c["code"] = llm_codes[c["id"]].get("code", c["code"])
                    c["source"] = "llm"
        return base


def make_coder(mode: str, model_name: str | None = None):
    """Fabrique le coder correspondant au mode.

    Args:
        mode: ``alignment`` | ``llm`` | ``hybrid``.
        model_name: nom du modèle servi (requis pour ``llm`` / ``hybrid``).

    Returns:
        Une instance de coder (``code_page(transcription, reference, grid)``).
    """
    if mode == "alignment":
        return AlignmentCoder()
    if mode == "llm":
        return LLMCoder(model_name)
    if mode == "hybrid":
        return HybridCoder(model_name)
    raise ValueError(f"Mode de codage inconnu : {mode!r}")
