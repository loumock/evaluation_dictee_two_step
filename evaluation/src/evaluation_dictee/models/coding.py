"""Étape 3 — codage des items.

La dictée est **la même pour tous les élèves** : le texte attendu est connu,
ce qui évite un « détecteur de fautes » généraliste. Quatre modes :

- ``alignment`` : alignement de la transcription sur le texte attendu +
  règles de comparaison à la grille. Déterministe, reproductible, rapide ;
  peut être mis en échec par un mauvais alignement ou des fautes hors grille.
- ``llm`` : un LLM servi reçoit la transcription et la grille, renvoie les
  codes. Plus souple sur les cas ambigus, moins reproductible.
- ``hybrid`` : règles pour les cas non ambigus, LLM pour le reste.
- ``correction`` : un LLM servi joue le **correcteur expert** — pour chaque
  item il renvoie le code (convention experts), la correction (forme attendue)
  et une confiance. Le texte corrigé est une **sortie nouvelle** de l'étape de
  codage : la transcription d'origine est conservée dans le record
  (invariant « la transcription n'est jamais corrigée »).

Pour Scoledit (référence = transcription humaine, sans grille), le mode
``alignment`` produit les métriques de page (CER/WER) : c'est l'évaluation de
la transcription, pas du codage par item.

> **Deux conventions de codes coexistent** :
> - locale (``alignment``) : ``0`` = correct, ``1`` = omission,
>   ``3/4/5/9`` = erreurs ; le schéma ``simplifiee`` réduit à ``{0, 1, 9}`` ;
> - experts (``correction``, CSV de correction, site public) : ``1`` = correct,
>   ``0`` = absent, ``9`` = erreur (complète : ``1/3/4/5/9/0``).
> Le pont entre les deux est dans :mod:`evaluation_dictee.coding_metrics`
> (``local_code_to_expert`` / ``simplify_expert_code``).
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher

from .. import metrics

# Correspondance des codes complets vers le schéma simplifié (1/9/0).
_SIMPLIFIEE = {0: 0, 1: 1, 3: 9, 4: 9, 5: 9, 9: 9}

#: Codes de la grille **complète** (convention locale du mode alignment).
CODE_CORRECT = 0
CODE_OMISSION = 1
CODE_ERREUR_LEXICALE = 3
CODE_ERREUR_GRAMMATICALE = 4
CODE_ERREUR_LES_DEUX = 5
CODE_ERREUR_AUTRE = 9


def simplify_code(code, scheme: str):
    """Aplati un code du schéma complet vers le schéma demandé."""
    if scheme == "simplifiee" and code in _SIMPLIFIEE:
        return _SIMPLIFIEE[code]
    return code


# ----------------------------------------------------------------------
# Grille : normalisation du format officiel (DEPP)
# ----------------------------------------------------------------------


def normalize_grid(raw: dict) -> dict:
    """Normalise la grille officielle (DEPP) vers le format interne de codage.

    La grille officielle (``configs/grille_dictee_2015.json``, versionnée dans
    le dépôt) porte ``attendu`` et les fautes connues par type
    (``ex_lexicale`` / ``ex_grammaticale`` / ``ex_les_deux``) ; le format
    interne utilisé par :func:`align_items` porte ``mot`` et ``fautes``
    (``[{"forme", "code"}]``). Une grille déjà au format interne est
    reconstruite telle quelle (sauf ``reference_text`` absent).

    Args:
        raw: grille JSON brute (``reference_text`` + ``items``).

    Returns:
        Grille normalisée : ``{"reference_text", "items":
        [{"id", "mot", "type", "fautes": [{"forme", "code"}]}]}``.
    """
    items: list[dict] = []
    for it in raw.get("items", []):
        mot = it.get("mot", it.get("attendu", ""))
        fautes: list[dict] = [dict(f) for f in (it.get("fautes") or [])]
        if not fautes:
            for champ, code in (
                ("ex_lexicale", CODE_ERREUR_LEXICALE),
                ("ex_grammaticale", CODE_ERREUR_GRAMMATICALE),
                ("ex_les_deux", CODE_ERREUR_LES_DEUX),
            ):
                fautes.extend({"forme": f, "code": code} for f in it.get(champ, []))
        items.append(
            {
                "id": it.get("id"),
                "mot": mot,
                "type": it.get("type", "mot"),
                "fautes": fautes,
            }
        )
    return {"reference_text": raw.get("reference_text", ""), "items": items}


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
# Correction + codage par LLM (convention experts)
# ----------------------------------------------------------------------

#: Vocabulaire des codes demandés au LLM, par schéma (convention experts).
_CODES_PROMPT = {
    "simplifiee": [
        ('"1"', "item correct"),
        ('"9"', "erreur (orthographe, grammaire, syntaxe ou ponctuation)"),
        ('"0"', "item absent (omission de l'élève)"),
    ],
    "complete": [
        ('"1"', "item correct"),
        ('"3"', "erreur lexicale"),
        ('"4"', "erreur grammaticale"),
        ('"5"', "erreur lexicale et grammaticale"),
        ('"9"', "erreur de ponctuation ou autre"),
        ('"0"', "item absent (omission de l'élève)"),
    ],
}


def _grille_compacte(grid: dict) -> list[dict]:
    """Forme compacte de la grille pour le prompt (une entrée par item).

    Les fautes connues portent leur **code de barème** (``3``/``4``/``5``) :
    au schéma complet, le correcteur les réutilise tels quels quand l'élève a
    écrit la forme. Sans ce code, le LLM ne saurait pas distinguer une erreur
    lexicale d'une erreur grammaticale et tout s'aplatirait en ``9``.
    """
    out = []
    for it in grid.get("items", []):
        entry: dict = {"id": it.get("id"), "mot": it.get("mot", "")}
        if it.get("type", "mot") != "mot":
            entry["type"] = it["type"]
        fautes = [
            {"forme": f["forme"], "code": f.get("code")}
            for f in it.get("fautes", [])
            if f.get("forme")
        ]
        if fautes:
            entry["fautes_connues"] = fautes
        out.append(entry)
    return out


def correct_with_llm(model, transcription: str, grid: dict) -> dict:
    """Demande à un LLM servi de corriger la dictée et de coder les items.

    Le LLM joue le correcteur expert : pour chaque item de la grille, il
    identifie ce que l'élève a écrit (en gérant omissions et décalages de la
    transcription), attribue un code **dans la convention experts**
    (``1`` = correct, ``9`` = erreur, ``0`` = absent ; schéma complet
    ``1/3/4/5/9/0``), donne la correction (forme attendue) et sa confiance.

    Le texte corrigé est une sortie de l'étape de codage : la transcription
    d'origine est conservée telle quelle dans le record.

    Args:
        model: instance avec un ``_chat(messages, ...)`` (ServedVisionModel
            ou équivalent texte).
        transcription: texte de la copie tel que transcrit (fautes incluses).
        grid: grille normalisée (:func:`normalize_grid`), avec éventuellement
            ``scheme`` (``simplifiee`` par défaut).

    Returns:
        ``{"kind": "items", "codes": [{"id", "code", "correction",
        "confidence"}...], "texte_corrige": str, "scheme": str,
        "convention": "expert"}`` — ``codes`` dans l'ordre de la grille ;
        ``texte_corrige`` est la dictée reconstruite par le LLM.
    """
    scheme = grid.get("scheme", "simplifiee")
    vocab = "\n".join(
        f"- {c} : {desc}" for c, desc in _CODES_PROMPT.get(scheme, _CODES_PROMPT["simplifiee"])
    )
    prompt = (
        "Tu es le correcteur expert d'une dictée d'élèves de primaire. Voici la "
        "transcription d'une copie d'élève (les fautes de l'élève sont conservées "
        "telles quelles) et la grille de la dictée.\n"
        "Pour chaque item de la grille : identifie ce que l'élève a écrit pour cet "
        "item (en gérant les omissions et les éventuels décalages de la "
        "transcription), puis renvoie :\n"
        '- "code" : le code d\'évaluation, parmi :\n' + vocab + "\n"
        "La grille liste pour chaque item ses « fautes_connues » : formes "
        "d'erreurs connues de la grille, chacune avec son code. Si l'élève a "
        "écrit l'une de ces formes, attribue-lui exactement ce code.\n"
        "- \"correction\" : la forme correcte de l'item (le mot tel qu'il doit être "
        "écrit, d'après la grille) ;\n"
        '- "confidence" : ta confiance dans ce code, un nombre entre 0 et 1.\n'
        "Réponds UNIQUEMENT avec du JSON **compact** (sans indentation ni saut "
        "de ligne), de la forme :\n"
        '{"items": [{"id": "...", "code": "...", "correction": "...", '
        '"confidence": 0.0}, ...], "texte_corrige": "la dictée entièrement '
        "corrigée, dans l'ordre de la grille\"}\n\n"
        f"Transcription de la copie :\n{transcription}\n\n"
        f"Grille de la dictée :\n"
        f"Texte attendu : {grid.get('reference_text', '')}\n"
        f"Items : {json.dumps(_grille_compacte(grid), ensure_ascii=False)}"
    )
    # 8192 : 83 items en JSON compact + texte corrigé ; 4096 tronquait la
    # réponse (le JSON indenté dépasse le budget) — vérifié 2026-12-15.
    raw = model._chat([{"role": "user", "content": prompt}], max_tokens=8192)
    start, end = raw.find("{"), raw.rfind("}")
    out: dict = {
        "kind": "items",
        "codes": [],
        "texte_corrige": "",
        "scheme": scheme,
        "convention": "expert",
    }
    if start == -1 or end == -1 or end < start:
        return out
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return out

    by_id: dict[str, dict] = {}
    for entry in data.get("items", []):
        if isinstance(entry, dict) and entry.get("id") is not None:
            by_id[str(entry["id"])] = entry

    codes: list[dict] = []
    for it in grid.get("items", []):
        entry = by_id.get(str(it.get("id")))
        if entry is None:
            continue
        conf = entry.get("confidence")
        try:
            conf = min(1.0, max(0.0, float(conf)))
        except (TypeError, ValueError):
            conf = None
        codes.append(
            {
                "id": it.get("id"),
                "code": str(entry.get("code", "")).strip(),
                "correction": str(entry.get("correction", "")),
                "confidence": conf,
            }
        )
    out["codes"] = codes

    texte = str(data.get("texte_corrige") or "").strip()
    if not texte:
        # Reconstitution à partir des corrections par item, dans l'ordre de la grille.
        texte = " ".join(c["correction"] for c in codes if c["correction"])
    out["texte_corrige"] = texte
    return out


def clean_transcript_with_llm(model, transcription: str) -> str:
    """Élague une transcription de copie : ne garde que le texte de la dictée.

    La transcription d'une copie entière (HTR ligne à ligne concaténées, ou
    VLM) contient, outre le texte de la dictée écrit par l'élève, du contenu
    **parasite** : en-têtes imprimés (« Dictée », « Situation X »), mentions
    institutionnelles (Ministère, DEPP), nom / prénom / date, numéros de page
    et bruit de reconnaissance (guillemets vides, tirets isolés, codes
    inintelligibles). Cette fonction demande à un LLM servi de ne renvoyer que
    le texte de la dictée, dans l'ordre d'écriture, **sans corriger aucune
    faute de l'élève** (invariant : la transcription n'est jamais corrigée).
    L'élagage améliore le codage aval, qui n'est plus brouillé par le parasite.

    Args:
        model: instance avec un ``_chat(messages, ...)`` (ServedVisionModel
            ou équivalent texte).
        transcription: transcription complète de la copie (parasite inclus).

    Returns:
        Le texte de la dictée seul (fautes de l'élève conservées).

    Note:
        Les LLM peuvent **halluciner** ou « corriger » au lieu d'extraire
        (observé sur qwen3-8-27b : texte modèle inventé, ou dictée réécrite en
        orthographe correcte dès que le texte attendu était fourni au prompt).
        Deux garde-fous déterministes retombent sur la transcription d'origine
        : (1) réponse vide ; (2) **fidélité par sous-suite de mots** — la
        sortie ne fait que supprimer des lignes, ses mots doivent donc former
        une sous-suite (dans l'ordre) des mots de l'entrée (seuil 0,95) ; un
        mot réécrit/corrigé n'y figure pas. L'appelant peut ajouter un
        contrôle sur le CER contre le texte attendu de la grille (voir
        ``scripts/correction_htr.py``).
    """
    prompt = (
        "TRANSCRIPTION OCR D'UNE COPIE D'ÉLÈVE :\n"
        "---\n"
        f"{transcription}\n"
        "---\n"
        "Cette transcription contient deux types de contenu :\n"
        "- le texte de la dictée manuscrite rédigée par l'élève (le contenu "
        "principal, avec ses fautes d'orthographe) ;\n"
        "- du contenu sans rapport avec la dictée : titres imprimés (« Dictée », "
        "« Situation X »), mentions (Ministère, DEPP), nom, prénom, date, "
        "numéros, et lignes de bruit (guillemets vides, tirets, codes "
        "inintelligibles).\n"
        "Renvoie le texte de la dictée rédigé par l'élève, ligne par ligne, "
        "dans l'ordre, tel quel.\n"
        "Interdits : ne corrige aucune faute, n'ajoute ni retires de mot, "
        "n'invente rien, ne réponds pas par un titre.\n"
        "Réponds par le texte seul."
    )
    raw = model._chat([{"role": "user", "content": prompt}], max_tokens=2048)
    cleaned = raw.strip()
    if not cleaned:
        return transcription
    # Garde-fou de fidélité : l'élagage ne fait que *supprimer* du texte, il ne
    # réécrit rien. Les mots de la sortie doivent donc former une sous-suite
    # (dans l'ordre) des mots de l'entrée — sinon le LLM a « corrigé » ou
    # réécrit des fautes de l'élève, ce qui efface la matière à coder
    # (invariant : la transcription n'est jamais corrigée).
    entree, sortie = transcription.split(), cleaned.split()
    it = iter(entree)
    ratio = sum(1 for w in sortie if w in it) / max(len(sortie), 1)
    if ratio < 0.95:
        return transcription
    return cleaned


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


class CorrectionCoder:
    """Correction + codage par LLM servi (nécessite llm.lab).

    Le LLM joue le correcteur expert : code, correction et confiance par
    item (convention experts 1/9/0). Le texte corrigé est une sortie de
    l'étape de codage — la transcription d'origine n'est jamais modifiée.
    """

    mode = "correction"

    def __init__(self, model_name: str):
        from .vision import ServedVisionModel

        self.model = ServedVisionModel(model_name)

    def code_page(self, transcription, reference=None, grid=None) -> dict:
        if grid is None:
            raise ValueError("Le codage par correction nécessite une grille de codage.")
        return correct_with_llm(self.model, transcription or "", grid)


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
        mode: ``alignment`` | ``llm`` | ``hybrid`` | ``correction``.
        model_name: nom du modèle servi (requis pour ``llm`` / ``hybrid`` /
            ``correction``).

    Returns:
        Une instance de coder (``code_page(transcription, reference, grid)``).
    """
    if mode == "alignment":
        return AlignmentCoder()
    if mode == "llm":
        return LLMCoder(model_name)
    if mode == "hybrid":
        return HybridCoder(model_name)
    if mode == "correction":
        return CorrectionCoder(model_name)
    raise ValueError(f"Mode de codage inconnu : {mode!r}")
