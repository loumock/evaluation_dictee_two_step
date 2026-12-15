"""Tests de la complétion de grille (convention experts), sans modèle.

Le classifieur GECToR est injecté (fausse classe avec ``tag_text``) : on
teste le wiring — alignement, formes brutes, élision, codes, schémas,
convention. L'inférence ONNX n'est pas couverte ici (elle exigerait le
téléchargement du modèle : ``--extra grammar``).
"""

from __future__ import annotations

import re

import pytest

from evaluation_dictee.models.grammar import _tag_to_code, complete_grid


def _item(item_id: str, attendu: str, **ex: list[str]) -> dict:
    """Item de grille DEPP pour les tests."""
    return {
        "id": item_id,
        "attendu": attendu,
        "type": "mot",
        "ex_lexicale": ex.get("ex_lexicale", []),
        "ex_grammaticale": ex.get("ex_grammaticale", []),
        "ex_les_deux": ex.get("ex_les_deux", []),
    }


_GRID = {
    "reference_text": "Le soir tombait. Leur chemin.",
    "items": [
        _item("1", "Le", ex_grammaticale=["le"]),
        _item("2", "soir", ex_lexicale=["soire"]),
        _item("3", "tombait", ex_grammaticale=["tombé"]),
        _item("4", "Leur"),
        _item("5", "chemin"),
    ],
}


class _FakeClassifier:
    """Faux classifieur : les mots donnés reçoivent le tag imposé, le reste ``$KEEP``."""

    def __init__(self, tagged: dict[str, tuple[str, float]]):
        self._tagged = tagged

    def tag_text(self, text: str) -> list[dict]:
        out = []
        for m in re.finditer(r"\w+(?:'\w+)?|[^\w\s]", text):
            word = m.group()
            tag, wrong = self._tagged.get(word, ("$KEEP", 0.0))
            out.append(
                {
                    "word": word,
                    "start": m.start(),
                    "end": m.end(),
                    "tag": tag,
                    "prob": 1.0,
                    "wrong": wrong,
                }
            )
        return out


def _codes(res: dict) -> dict:
    return {c["id"]: c for c in res["codes"]}


def test_tag_to_code() -> None:
    """Nature de l'édition GECToR → type de faute (convention experts)."""
    assert _tag_to_code("$REPLACE_tombait") == 3
    assert _tag_to_code("$APPEND_s") == 3
    assert _tag_to_code("$DELETE") == 3
    assert _tag_to_code("$MERGE_de") == 3
    assert _tag_to_code("$TRANSFORM_DIA_1e") == 3  # accent = orthographe
    assert _tag_to_code("$TRANSFORM_SPLIT_HYPHEN") == 3
    assert _tag_to_code("$TRANSFORM_SUF__e") == 4  # ending = accord
    assert _tag_to_code("$TRANSFORM_CASE_CAPITAL") == 4
    assert _tag_to_code("$TRANSFORM_AGREEMENT_PLURAL") == 4
    assert _tag_to_code("$TRANSFORM_VERB_x") == 4  # conjugaison
    assert _tag_to_code("$KEEP") == 9
    assert _tag_to_code("$INCONNU") == 9


def test_complete_grid_codes() -> None:
    """Codes convention experts : correct / faute connue / gector."""
    transcription = "le soire tombait leur chemin."
    res = complete_grid(
        transcription,
        _GRID,
        classifier=_FakeClassifier({"leur": ("$TRANSFORM_CASE_CAPITAL", 0.9)}),
    )
    codes = _codes(res)
    assert res["convention"] == "expert"
    assert res["scheme"] == "complete"
    assert res["texte_corrige"] == _GRID["reference_text"]
    assert codes["1"]["code_complet"] == 4 and codes["1"]["source"] == "faute_connue"
    assert codes["1"]["confidence"] == 0.9
    assert codes["2"]["code_complet"] == 3 and codes["2"]["source"] == "faute_connue"
    assert codes["3"]["code_complet"] == 1 and codes["3"]["source"] == "ok"
    assert codes["4"]["code_complet"] == 4 and codes["4"]["source"] == "gector"
    assert codes["4"]["confidence"] == 0.9
    assert codes["5"]["code_complet"] == 1
    assert codes["3"]["correction"] == "tombait"


def test_complete_grid_omission() -> None:
    """Item omis → code 0 (absent), sans charger le classifieur."""
    transcription = "Le soir tombait. chemin."
    res = complete_grid(transcription, _GRID)  # classifier=None : pas de hors-grille
    codes = _codes(res)
    assert codes["4"]["code_complet"] == 0 and codes["4"]["source"] == "omission"
    assert codes["4"]["transcrit"] == ""
    assert codes["1"]["code_complet"] == 1
    assert codes["5"]["code_complet"] == 1


def test_complete_grid_elision() -> None:
    """« n'étaient » = deux items de la grille, un seul mot écrit."""
    grid = {
        "reference_text": "Ils n'étaient pas là.",
        "items": [
            _item("1", "Ils"),
            _item("2", "n'"),
            _item("3", "étaient"),
        ],
    }
    res = complete_grid("Ils n'étaient pas là.", grid)
    codes = _codes(res)
    assert codes["2"]["transcrit"] == "n'" and codes["2"]["code_complet"] == 1
    assert codes["3"]["transcrit"] == "étaient" and codes["3"]["code_complet"] == 1
    # Élision mal faite : « ne étaient » — l'item « n' » est hors grille.
    res = complete_grid("Ils ne étaient pas là.", grid, classifier=_FakeClassifier({}))
    codes = _codes(res)
    assert codes["2"]["transcrit"] == "ne"
    assert codes["2"]["code_complet"] == 9 and codes["2"]["source"] == "hors_grille"
    assert codes["3"]["transcrit"] == "étaient" and codes["3"]["code_complet"] == 1


def test_complete_grid_simplifiee() -> None:
    """Schéma simplifié : 3/4/5 aplaties en 9, 1 et 0 conservés."""
    transcription = "le soire tombait leur chemin."
    res = complete_grid(transcription, _GRID, scheme="simplifiee", classifier=_FakeClassifier({}))
    codes = _codes(res)
    assert codes["1"]["code"] == 9
    assert codes["2"]["code"] == 9
    assert codes["3"]["code"] == 1
    assert codes["4"]["code"] == 9  # hors grille → 9 dans les deux schémas


def test_complete_grid_scheme_invalide() -> None:
    with pytest.raises(ValueError, match="schéma"):
        complete_grid("Le soir.", _GRID, scheme="autre")
