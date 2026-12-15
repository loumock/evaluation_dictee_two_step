"""Typage des fautes (GECToR) et complétion de la grille en convention experts.

Étant donnée la **transcription** d'une copie d'élève, ce module complète la
grille d'évaluation de la dictée selon la **convention experts** :
``1`` = correct, ``0`` = absent, ``3`` = erreur lexicale,
``4`` = erreur grammaticale, ``5`` = les deux, ``9`` = autre (ponctuation…).

Stratégie de typage, par item de la grille (ordre de la grille) :

1. forme correcte (comparaison **stricte** : accents et majuscules
   conservés — la grille DEPP code ces fautes) → ``1`` ;
2. item absent (omission) → ``0`` ;
3. faute **connue de la grille** (champs ``ex_lexicale`` /
   ``ex_grammaticale`` / ``ex_les_deux`` de la grille DEPP) → code de la
   grille : c'est la référence officielle, pas besoin de modèle (la
   recherche est tolérante — sans accents/casse : les formes de la grille
   sont des classes d'erreurs, une forme d'élève qui ne diffère que par
   l'accent ou la casse en fait partie) ;
4. toute autre faute → le classifieur **GECToR** local
   (``proofbird/gector-bert-fr``, Proofbird, Apache-2.0, ONNX/CPU) type la
   faute d'après la nature de l'édition qu'il propose pour le mot de
   l'élève : changement de mot entier / accent → lexicale (``3``),
   changement d'ending / de forme verbale / de casse → grammaticale
   (``4``), rien de détecté → ``9``.

L'**alignement** (spans d'items dans la transcription) reste tolérant
(normalisation sans accents/casse : robuste aux fautes d'écriture), avec
prolongement des spans aux insertions du même mot (« soir » → « soire »).
La décision du code distingue ensuite : le « correct » est **strict**
(accents et majuscules comptent, comme dans la grille DEPP) et la
recherche de faute connue est **tolérante** (les formes de la grille sont
des classes d'erreurs).

Le classifieur est un tagger de séquence : pour chaque mot du texte il
propose **une édition** (conserver, remplacer, changer l'ending, remettre
l'accent, la casse…). On n'exécute qu'un passage sur la transcription brute
(accents et majuscules tels que transcrits) ; les positions caractères des
mots sont mappées sur les spans des items via l'alignement (déjà utilisé
par le mode ``alignment``).

Seuls les poids du modèle sont téléchargés (Hugging Face) ; les textes
analysés ne quittent jamais la machine. Les primitives de tokenisation /
d'inférence sont portées de ``quickstart.py`` du dépôt Proofbird
(Apache-2.0, Patrick Andrew Hartnett — huggingface.co/proofbird/gector-bert-fr).
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from .. import metrics, registry
from .coding import (
    CODE_ERREUR_AUTRE,
    CODE_ERREUR_GRAMMATICALE,
    CODE_ERREUR_LEXICALE,
    _hyp_span,
    _item_spans,
    normalize_grid,
)

# ----------------------------------------------------------------------
# Convention experts (convention 2 du dépôt)
# ----------------------------------------------------------------------

#: Code « correct » de la convention experts.
EXPERT_CORRECT = 1
#: Code « item absent (omission) » de la convention experts.
EXPERT_ABSENT = 0

#: Correspondance des codes complets vers le schéma simplifié experts (1/9/0).
_EXPERT_SIMPLIFIEE = {1: 1, 0: 0, 3: 9, 4: 9, 5: 9, 9: 9}


def _expert_simplify(code: int, scheme: str) -> int:
    """Aplatit un code complet experts vers le schéma demandé."""
    if scheme == "simplifiee" and code in _EXPERT_SIMPLIFIEE:
        return _EXPERT_SIMPLIFIEE[code]
    return code


def _tag_to_code(label: str) -> int:
    """Traduit un tag d'édition GECToR en type de faute (convention experts).

    - remplacement / ajout / suppression / fusion de mot, accents
      (orthographe) → lexicale (``3``) ;
    - ending, forme verbale, casse, accord (accord grammatical,
      conjugaison, élision, majuscule) → grammaticale (``4``) ;
    - tout le reste → autre (``9``).
    """
    if label.startswith(("$REPLACE_", "$APPEND_", "$MERGE_", "$TRANSFORM_DIA_")) or label in (
        "$DELETE",
        "$TRANSFORM_SPLIT_HYPHEN",
    ):
        return CODE_ERREUR_LEXICALE
    if label.startswith(
        ("$TRANSFORM_SUF_", "$TRANSFORM_VERB_", "$TRANSFORM_CASE_", "$TRANSFORM_AGREEMENT_")
    ):
        return CODE_ERREUR_GRAMMATICALE
    return CODE_ERREUR_AUTRE


# ----------------------------------------------------------------------
# Classifieur GECToR (ONNX/CPU)
# ----------------------------------------------------------------------

#: Mot (avec une apostrophe au plus) ou ponctuation seule.
_WORD = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
#: Lettres devant lesquelles un article s'élise.
_ELISION_STARTS = "aeiouhàèéìíòóùú"

#: Bundle chargé, mis en cache par (repo, revision) :
#: ``(session, tokenizer, labels, keep_idx, incorrect_idx,
#: keep_confidence, min_error_prob, strip, glued)``.
_GECTOR_CACHE: dict[tuple[str, str | None], tuple] = {}


def _word_spans(text: str, glued: set[str]) -> list[tuple[str, int, int]]:
    """Découpe le texte en mots avec positions caractères.

    Un article collé au mot suivant par une apostrophe (liste du bundle)
    est séparé en deux mots, comme dans les données d'entraînement :
    ``l'arbre`` → ``l'`` + ``arbre``.

    Args:
        text: texte déjà réduit à des apostrophes droites.
        glued: articles que le modèle lit comme deux mots (liste du bundle,
            ``language-rules.json``).

    Returns:
        ``[(mot, debut, fin)]`` — positions dans ``text``.
    """
    out: list[tuple[str, int, int]] = []
    for m in _WORD.finditer(text):
        article, sep, rest = m.group().partition("'")
        if (
            sep
            and rest
            and article.lower() in glued
            and rest[0].lower() in _ELISION_STARTS
            and all(
                not c.isalpha() or "a" <= c.lower() <= "z" or c.lower() in _ELISION_STARTS
                for c in rest
            )
            and not (article[0].isupper() and rest[0].isupper())
        ):
            first = article + "'"
            out += [(first, m.start(), m.start() + len(first))]
            out += [(rest, m.end() - len(rest), m.end())]
        else:
            out.append((m.group(), m.start(), m.end()))
    return out


def _softmax(x):
    """Softmax numériquement stable sur le dernier axe (numpy, import différé).

    Args:
        x: tableau numpy ``[n, k]`` de logits.

    Returns:
        Tableau numpy ``[n, k]`` de probabilités (même forme).
    """
    import numpy as np

    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _load_gector(repo: str, revision: str | None) -> tuple:
    """Charge (ou récupère du cache) le modèle GECToR + son tokenizer.

    Args:
        repo: identifiant Hugging Face du dépôt, ou dossier local.
        revision: version épinglée du dépôt (``None`` = la plus récente).

    Returns:
        Le bundle décrit par :data:`_GECTOR_CACHE`.
    """
    key = (repo, revision)
    if key not in _GECTOR_CACHE:
        import os

        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        path = repo if os.path.isdir(repo) else snapshot_download(repo, revision=revision)

        def _read_json(name: str) -> dict:
            fp = os.path.join(path, name)
            if os.path.exists(fp):
                with open(fp, encoding="utf-8") as f:
                    return json.load(f)
            return {}

        defaults = _read_json("gector-meta.json").get("defaults") or {}
        cfg = _read_json("config.json")
        id2label = cfg.get("id2label", {})
        labels = [id2label[str(i)] for i in range(len(id2label))]
        keep_idx = labels.index(cfg.get("keep_label", "$KEEP"))
        d_id2label = {v: int(k) for k, v in cfg.get("d_id2label", {}).items()}
        incorrect_idx = d_id2label.get(cfg.get("incorrect_label", "$INCORRECT"), 1)
        rules = _read_json("language-rules.json")
        strip = rules.get("stripTerminators", ".!?") if rules.get("stripTrailingTerminator") else ""
        glued = set(
            (rules.get("elision") or {}).get("nonElidingArticles")
            or rules.get("nonElidingArticles")
            or []
        )
        tokenizer = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        session = ort.InferenceSession(
            os.path.join(path, "model.onnx"), providers=["CPUExecutionProvider"]
        )
        _GECTOR_CACHE[key] = (
            session,
            tokenizer,
            labels,
            keep_idx,
            incorrect_idx,
            float(defaults.get("keep_confidence", 0.0)),
            float(defaults.get("min_error_prob", 0.0)),
            strip,
            glued,
        )
    return _GECTOR_CACHE[key]


class GectorClassifier:
    """Classifieur de type de faute via un modèle GECToR local (ONNX/CPU).

    Le modèle est chargé une seule fois par processus et mis en cache
    (chargement lourd : téléchargement HF + session ONNX). Les textes
    analysés restent sur la machine.

    Args:
        repo: identifiant Hugging Face (défaut : le modèle ``gector-bert-fr``
            du registre) ou dossier local.
        revision: version épinglée du dépôt (défaut : celle du registre).
    """

    def __init__(self, repo: str | None = None, revision: str | None = None):
        if repo is None:
            spec = registry.get_model("gector-bert-fr")
            repo = spec.hf_id or "gector-bert-fr"
            revision = revision or spec.params.get("revision")
        self._bundle = _load_gector(repo, revision)

    def tag_text(self, text: str) -> list[dict]:
        """Passe une fois le tagger sur le texte.

        Args:
            text: texte à analyser (transcription d'élève, fautes incluses).

        Returns:
            Une entrée par mot du texte : ``{"word", "start", "end",
            "tag", "prob", "wrong"}`` — ``start``/``end`` en positions
            caractères dans ``text`` ; ``tag`` est l'édition proposée par
            le modèle (``$KEEP`` quand il n'est pas assez sûr, d'après son
            réglage de confiance propre) ; ``prob`` la probabilité de
            l'édition et ``wrong`` la probabilité que le mot soit erroné.
        """
        (
            session,
            tokenizer,
            labels,
            keep_idx,
            incorrect_idx,
            keep_confidence,
            min_error_prob,
            strip,
            glued,
        ) = self._bundle
        core = text[:-1] if strip and text and text[-1] in strip else text
        plain = core.replace("’", "'")  # le modèle est entraîné sur apostrophes droites
        spans = _word_spans(plain, glued)
        words = [w for w, _, _ in spans]
        if not words:
            return []
        enc = tokenizer.encode(words, is_pretokenized=True)
        import numpy as np

        input_ids = np.array([enc.ids], dtype=np.int64)
        logits_labels, logits_d = session.run(
            ["logits_labels", "logits_d"],
            {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)},
        )
        probs = _softmax(logits_labels[0])
        probs[:, keep_idx] += keep_confidence
        wrong = _softmax(logits_d[0])[:, incorrect_idx]
        # Un tag par mot, lu sur son premier token (les suivants sont des
        # subwords de WordPiece). Le mot 0 est le $START fictif du tagger.
        entries: list[tuple[int, int, float, float]] = []
        seen: set[int] = set()
        for t, w in enumerate(enc.word_ids):
            word_idx = 0 if t == 0 else (None if w is None else w)
            if word_idx is None or word_idx in seen or word_idx == 0:
                continue
            seen.add(word_idx)
            best = int(probs[t].argmax())
            entries.append((word_idx, best, float(probs[t, best]), float(wrong[t])))
        # Réglage de confiance du modèle (gector-meta.json) : si aucun mot
        # n'est « assez erroné », le passage entier est ignoré.
        gate_ok = max(e[3] for e in entries) >= min_error_prob
        out: list[dict] = []
        for word_idx, best, prob, wrong_prob in entries:
            label = labels[best] if gate_ok and prob >= min_error_prob else "$KEEP"
            word, start, end = spans[word_idx]
            out.append(
                {
                    "word": word,
                    "start": start,
                    "end": end,
                    "tag": label,
                    "prob": prob,
                    "wrong": wrong_prob,
                }
            )
        return out


# ----------------------------------------------------------------------
# Complétion de la grille (convention experts)
# ----------------------------------------------------------------------


def load_grid(path: str | Path) -> dict:
    """Charge une grille d'évaluation JSON (format DEPP ou format interne).

    Args:
        path: chemin du fichier JSON (ex.
            ``evaluation/configs/grille_dictee_2015.json``).

    Returns:
        La grille brute (``normalize_grid`` s'applique au besoin).
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _clean_form(form: str) -> str:
    """Nettoie la forme brute d'un item.

    L'intervalle brut (via l'alignement) peut absorber la ponctuation
    voisine (tirets de dialogue, points, virgules) : on la retire aux
    extrémités. L'apostrophe d'élision est conservée (elle porte le code).

    Args:
        form: tranche brute de la transcription correspondant à l'item.

    Returns:
        La forme nettoyée (vide si l'item est omis).
    """
    form = form.strip()
    form = re.sub(r"^[^\w]+", "", form)
    form = re.sub(r"[^\w']+$", "", form)
    return form


def _extend_word_span(opcodes: list, hyp: str, pa: int, pb: int) -> tuple[int, int]:
    """Prolonge l'intervalle aux insertions adjacentes du même mot.

    L'alignement caractère par caractère rattache parfois un suffixe (ou
    préfixe) ajouté par l'élève à un opcode « insert » non rattaché à
    aucun item : « soir » → « soire », « n' » → « ne ». On prolonge
    l'intervalle tant que l'insertion adjacente ne contient pas d'espace
    (même mot ; un mot en plus — « soir belle » — conserve son espace et
    n'est pas absorbé).

    Args:
        opcodes: opcodes de :meth:`SequenceMatcher.get_opcodes`
            (attendu → transcription normalisée).
        hyp: transcription normalisée (texte des positions ``k``).
        pa, pb: bornes de l'intervalle dans ``hyp``.

    Returns:
        L'intervalle prolongé ``(pa, pb)``.
    """
    for tag, _i0, _i1, k0, k1 in opcodes:
        if tag != "insert" or re.search(r"\s", hyp[k0:k1]):
            continue
        if k0 == pb:
            pb = k1
        elif k1 == pa:
            pa = k0
    return pa, pb


def _tag_for_span(tags: list[dict], ha: int, hb: int) -> dict | None:
    """Tag GECToR du mot qui chevauche le plus l'intervalle ``[ha, hb)``.

    Args:
        tags: entrées de :meth:`GectorClassifier.tag_text`.
        ha, hb: bornes (positions caractères) dans la transcription brute.

    Returns:
        Le tag du mot au meilleur chevauchement, ou ``None`` s'il est
        ``$KEEP`` (aucune erreur détectée) ou si aucun mot ne chevauche.
    """
    best: tuple[int, dict] | None = None
    for t in tags:
        overlap = min(t["end"], hb) - max(t["start"], ha)
        if overlap > 0 and (best is None or overlap > best[0]):
            best = (overlap, t)
    if best is None or best[1]["tag"] == "$KEEP":
        return None
    return best[1]


def complete_grid(
    transcription: str,
    grid: dict,
    *,
    scheme: str = "complete",
    classifier: GectorClassifier | None = None,
) -> dict:
    """Complète la grille d'évaluation d'une dictée (convention experts).

    Étant donnée la transcription d'une copie, renvoie pour chaque item de
    la grille son code **convention experts** (``1`` = correct,
    ``0`` = absent, ``3`` = erreur lexicale, ``4`` = erreur grammaticale,
    ``5`` = les deux, ``9`` = autre), la forme attendue et une confiance.

    Voir le docstring du module pour la stratégie : alignement tolérant sur
    la grille, comparaison des formes **stricte** (accents et majuscules
    comptent, comme dans la grille DEPP), fautes connues de la grille
    (référence officielle) puis classifieur GECToR pour le reste.

    Args:
        transcription: texte de la copie tel que transcrit (les fautes de
            l'élève sont conservées — aucune correction orthographique).
        grid: grille d'évaluation — format DEPP brut (``reference_text`` +
            ``items`` avec ``attendu`` / ``ex_*``) ou format interne
            (``mot`` / ``fautes``).
        scheme: ``complete`` (codes ``1/3/4/5/9/0``, défaut) ou
            ``simplifiee`` (``3/4/5`` aplaties en ``9``).
        classifier: :class:`GectorClassifier` à utiliser ; ``None`` =
            instancié paresseusement (modèle par défaut du registre)
            seulement s'il y a des fautes hors grille.

    Returns:
        ``{"kind": "items", "convention": "expert", "scheme": str,
        "codes": [{"id", "attendu", "transcrit", "code", "code_complet",
        "correction", "confidence", "source"}], "texte_corrige": str}`` —
        ``codes`` dans l'ordre de la grille ; ``transcrit`` est la forme
        brute lue dans la transcription (accents/casse tels que transcrits,
        ``""`` si omis) ; ``texte_corrige`` est le texte attendu de la
        grille. ``source`` vaut ``"ok" | "omission" | "faute_connue" |
        "gector" | "hors_grille"``.

    Raises:
        ValueError: si ``scheme`` est inconnu.
    """
    if scheme not in ("complete", "simplifiee"):
        raise ValueError(
            f"schéma de codes inconnu : {scheme!r} (attendu : 'complete' ou 'simplifiee')."
        )
    g = normalize_grid(grid)
    items = g["items"]
    expected_full, pairs = _item_spans(items, metrics.norm_tolerant)
    # Deux alignements complémentaires : attendu→normalisé (spans d'items)
    # et normalisé→brut (positions caractères dans la transcription, pour
    # la forme brute de l'élève et le classifieur, qui doit voir le texte
    # d'origine, accents compris).
    hyp = metrics.norm_tolerant(transcription)
    op_expected = SequenceMatcher(None, expected_full, hyp, autojunk=False).get_opcodes()
    op_raw = SequenceMatcher(None, hyp, transcription, autojunk=False).get_opcodes()

    _tags: list[dict] | None = None

    def get_tags() -> list[dict]:
        nonlocal _tags
        if _tags is None:
            _tags = (classifier or GectorClassifier()).tag_text(transcription)
        return _tags

    out: list[dict] = []
    # Intervalle brut de chaque item dans la transcription + forme brute.
    spans_raw: list[tuple[dict, int, int]] = []
    raw_forms: list[str] = []
    for it, (a, b) in pairs:
        pa, pb = _extend_word_span(op_expected, hyp, *_hyp_span(op_expected, a, b))
        ha, hb = _hyp_span(op_raw, pa, pb)
        spans_raw.append((it, ha, hb))
        raw_forms.append(transcription[ha:hb])
    # Groupes d'élision : « n'étaient » est un seul mot écrit mais deux
    # items de la grille (``n'`` + ``étaient``). L'apostrophe est une
    # ponctuation que l'alignement peut attribuer au mot voisin (ou perdre
    # entre les deux intervalles) : on la rattrape sur l'item de
    # l'apostrophe, et le mot élidable garde sa partie après l'apostrophe.
    for i, (it, _ha, hb) in enumerate(spans_raw):
        if not it["mot"].endswith("'"):
            continue
        if "'" not in raw_forms[i] and transcription[hb : hb + 1] == "'":
            raw_forms[i] += "'"
        elif "'" in raw_forms[i]:
            raw_forms[i] = raw_forms[i][: raw_forms[i].index("'") + 1]
        if i + 1 >= len(spans_raw):
            continue
        next_mot = spans_raw[i + 1][0]["mot"]
        if not next_mot or next_mot[:1].lower() not in _ELISION_STARTS:
            continue  # pas de mot élidable juste après
        if raw_forms[i + 1].lstrip()[:1] == "'":
            raw_forms[i + 1] = raw_forms[i + 1].lstrip()[1:]
        elif "'" in raw_forms[i + 1]:
            raw_forms[i + 1] = raw_forms[i + 1].split("'")[-1]
    forms = [_clean_form(f) for f in raw_forms]

    for (it, ha, hb), transcrit in zip(spans_raw, forms, strict=True):
        attendu = it["mot"]
        # Les fautes connues de la grille sont des « classes » d'erreurs
        # (formes écrites en orthographe normale) : la recherche est
        # tolérante (insensible aux accents/casse). Le « correct » reste
        # strict : la grille DEPP code les accents et les majuscules.
        known = {metrics.norm_tolerant(f["forme"]): f["code"] for f in it.get("fautes", [])}
        if not transcrit:
            code, confidence, src = EXPERT_ABSENT, 1.0, "omission"
        elif metrics.norm_strict(transcrit) == metrics.norm_strict(attendu):
            code, confidence, src = EXPERT_CORRECT, 1.0, "ok"
        elif (code_known := known.get(metrics.norm_tolerant(transcrit))) is not None:
            code, confidence, src = code_known, 0.9, "faute_connue"
        else:  # hors grille : GECToR type la faute
            tag = _tag_for_span(get_tags(), ha, hb)
            if tag is None:
                code, confidence, src = CODE_ERREUR_AUTRE, 0.3, "hors_grille"
            else:
                code, confidence, src = _tag_to_code(tag["tag"]), round(tag["wrong"], 3), "gector"
        out.append(
            {
                "id": it.get("id"),
                "attendu": attendu,
                "transcrit": transcrit,
                "code": _expert_simplify(code, scheme),
                "code_complet": code,
                "correction": attendu,
                "confidence": confidence,
                "source": src,
            }
        )
    return {
        "kind": "items",
        "convention": "expert",
        "scheme": scheme,
        "codes": out,
        "texte_corrige": g.get("reference_text", ""),
    }
