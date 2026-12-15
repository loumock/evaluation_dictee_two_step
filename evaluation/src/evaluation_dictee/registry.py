"""Registre des modèles du projet.

C'est la pièce maîtresse de l'architecture : elle découple **quel modèle**
on utilise de **comment la pipeline tourne**. Ajouter un modèle = ajouter une
entrée dans :data:`REGISTRY` (et éventuellement un chargeur dans
:mod:`evaluation_dictee.models`), sans toucher au runner ni à la CLI.

Les modèles ne sont **jamais codés en dur** dans la pipeline : le runner lit
toujours son plan dans un :class:`RunConfig`, qui référence des modèles par
leur nom de registre.

Quatre familles de modèles (``kind``) :

- ``vision``      : VLM multimodal, servi par llm.lab (lecture/codage pleine page).
- ``transcriber`` : HTR local (TrOCR), téléchargé depuis Hugging Face.
- ``segmenter``   : découpage de page en lignes (Kraken), local.
- ``classifier``  : typage de fautes local (GECToR, ONNX/CPU), hors pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Familles de modèles reconnues, dans l'ordre de la pipeline.
KINDS: tuple[str, ...] = ("vision", "transcriber", "segmenter", "classifier")


@dataclass(frozen=True)
class ModelSpec:
    """Déclaration d'un modèle du registre.

    Attributes:
        name: identifiant unique (celui qu'on passe en CLI / YAML).
        kind: ``vision`` | ``transcriber`` | ``segmenter``.
        hf_id: identifiant Hugging Face, pour les modèles locaux.
        served: nom du modèle servi par llm.lab, pour les modèles servis.
        params: paramètres par défaut (dépassés par la config d'expérience).
        notes: commentaire lisible (affiché par ``--list-models``).
    """

    name: str
    kind: str
    hf_id: str | None = None
    served: str | None = None
    params: dict = field(default_factory=dict)
    notes: str = ""

    def source(self) -> str:
        """D'où vient le modèle (pour l'affichage)."""
        if self.served:
            return f"servi (llm.lab : {self.served})"
        if self.hf_id:
            return f"local (HF : {self.hf_id})"
        return "local (bibliothèque)"


#: Presets de segmentation Kraken.
#:
#: Chaque preset est le dictionnaire de paramètres transmis à
#: :func:`evaluation_dictee.models.segment.segment_page`. Les presets
#: ``blla_*`` proviennent du balayage de ``notebooks/kraken_param_sweep.ipynb``
#: (``blla`` bat ``legacy`` ; ``blla`` par défaut est le point d'équilibre).
SEGMENT_PRESETS: dict[str, dict] = {
    # Point d'équilibre recommandé : bon CER ET écart de lignes raisonnable.
    "blla_default": dict(
        seg_method="blla",
        min_line_height=15,
        min_line_width=40,
        line_pad=8,
        mask_outside_polygon=True,
    ),
    # Presque identique au défaut, masque du contour désactivé.
    "blla_mask_off": dict(
        seg_method="blla",
        min_line_height=15,
        min_line_width=40,
        line_pad=8,
        mask_outside_polygon=False,
    ),
    # Meilleur CER pur au balayage, mais sur-segmente (+10 lignes).
    "blla_filt_off": dict(
        seg_method="blla",
        min_line_height=0,
        min_line_width=0,
        line_pad=8,
        mask_outside_polygon=True,
    ),
    # Segmenter legacy : à éviter (CER plus haut et plus lent, surtout avec scale).
    "legacy_default": dict(
        seg_method="legacy",
        scale=None,
        no_hlines=True,
        min_line_height=15,
        min_line_width=40,
        line_pad=8,
        mask_outside_polygon=False,
    ),
}


def _default_htr_params() -> dict:
    return dict(num_beams=4, max_new_tokens=128, batch_size=16)


#: Registre principal. Le runner ne connaît que ces noms.
REGISTRY: dict[str, ModelSpec] = {
    # ------------------------------------------------------------------
    # Vision (VLM) — servis par llm.lab, jamais de données envoyées hors
    # SSP Cloud (seuls les appels vont au service interne).
    # ------------------------------------------------------------------
    "qwen3-vl": ModelSpec(
        "qwen3-vl",
        "vision",
        served="qwen3-vl",
        notes="VLM multimodal : lecture + codage pleine page en une passe (end2end) "
        "ou transcription seule (two_stage). Hors service au routeur llm.lab depuis "
        "2026-12 (404 « model not found » malgré le catalogue) — préférer "
        "gemma4-26b-moe.",
    ),
    "gemma4-26b-moe": ModelSpec(
        "gemma4-26b-moe",
        "vision",
        served="gemma4-26b-moe",
        notes="VLM multimodal (MoE) : transcription pleine page ; déjà utilisé dans "
        "les expérimentations end2end du projet. Réponse directe (sans chaîne de "
        "raisonnement) : fidèle aux fautes, contrairement aux modèles reasoning.",
    ),
    "paddleocr-vl": ModelSpec(
        "paddleocr-vl",
        "vision",
        served="paddleocr-vl",
        notes="OCR vision-langage ; baseline de comparaison.",
    ),
    # ------------------------------------------------------------------
    # Transcripteurs HTR — locaux, Hugging Face.
    # ------------------------------------------------------------------
    "trocr-large-en": ModelSpec(
        "trocr-large-en",
        "transcriber",
        hf_id="microsoft/trocr-large-handwritten",
        params=_default_htr_params(),
        notes="TrOCR original (anglais, IAM). Baseline ; ~0.55 CER sur le français "
        "avant fine-tuning.",
    ),
    "trocr-large-fr": ModelSpec(
        "trocr-large-fr",
        "transcriber",
        hf_id="agomberto/trocr-large-handwritten-fr",
        params=_default_htr_params(),
        notes="Candidat principal pour le français (adaptation de TrOCR large).",
    ),
    "trocr-small-fr": ModelSpec(
        "trocr-small-fr",
        "transcriber",
        hf_id="personalizedrefrigerator/trocr-small-fr",
        params=_default_htr_params(),
        notes="TrOCR small fine-tuné sur un jeu personnalisé (français).",
    ),
    # ------------------------------------------------------------------
    # Segmenteurs — Kraken, local.
    # ------------------------------------------------------------------
    "kraken-blla": ModelSpec(
        "kraken-blla",
        "segmenter",
        params=dict(preset="blla_default"),
        notes="Kraken BLLA (lignes de base). Recommandé : meilleur CER au balayage.",
    ),
    "kraken-legacy": ModelSpec(
        "kraken-legacy",
        "segmenter",
        params=dict(preset="legacy_default"),
        notes="Kraken legacy (boîtes binarisées). À éviter : CER plus haut et plus lent.",
    ),
    # ------------------------------------------------------------------
    # Classificateurs de type de faute — GECToR local (ONNX/CPU).
    # ------------------------------------------------------------------
    "gector-bert-fr": ModelSpec(
        "gector-bert-fr",
        "classifier",
        hf_id="proofbird/gector-bert-fr",
        params=dict(revision="v2.1.3"),
        notes="GECToR (Proofbird) : type de faute (lexicale/grammaticale) pour "
        "compléter la grille en convention experts. Extra `grammar` "
        "(models/grammar.py) ; ONNX/CPU, hors pipeline.",
    ),
}


# ----------------------------------------------------------------------
# Fonctions d'accès
# ----------------------------------------------------------------------


def list_models(kind: str | None = None) -> list[ModelSpec]:
    """Liste les modèles du registre, optionnellement filtrés par famille.

    Args:
        kind: ``vision`` | ``transcriber`` | ``segmenter``, ou None pour tous.

    Returns:
        La liste des :class:`ModelSpec`, ordonnés par famille puis par nom.
    """
    specs = [s for s in REGISTRY.values() if kind is None or s.kind == kind]
    return sorted(
        specs,
        key=lambda s: (KINDS.index(s.kind) if s.kind in KINDS else 99, s.name),
    )


def get_model(name: str) -> ModelSpec:
    """Récupère un modèle par son nom de registre.

    Args:
        name: nom du modèle (ex. ``trocr-large-fr``).

    Returns:
        Le :class:`ModelSpec` correspondant.

    Raises:
        KeyError: si le nom est inconnu.
    """
    if name not in REGISTRY:
        connus = ", ".join(sorted(REGISTRY))
        raise KeyError(f"Modèle inconnu : {name!r}. Modèles disponibles : {connus}")
    return REGISTRY[name]


def get_preset(name: str) -> dict:
    """Récupère un preset de segmentation par son nom.

    Args:
        name: nom du preset (ex. ``blla_default``).

    Returns:
        Une copie du dictionnaire de paramètres du preset.

    Raises:
        KeyError: si le nom est inconnu.
    """
    if name not in SEGMENT_PRESETS:
        connus = ", ".join(sorted(SEGMENT_PRESETS))
        raise KeyError(f"Preset de segmentation inconnu : {name!r}. Disponibles : {connus}")
    return dict(SEGMENT_PRESETS[name])


def preset_names() -> list[str]:
    """Liste les noms de presets de segmentation disponibles."""
    return sorted(SEGMENT_PRESETS)


def segment_params(spec: ModelSpec, preset: str | None = None) -> dict:
    """Paramètres de segmentation effectifs pour un segmenter.

    Le preset est celui passé explicitement, sinon celui déclaré dans le
    ``params`` de l'entrée de registre.

    Args:
        spec: :class:`ModelSpec` d'un segmenter.
        preset: nom de preset, ou None pour prendre le défaut du modèle.

    Returns:
        Le dictionnaire de paramètres de segmentation.
    """
    preset_name = preset or spec.params.get("preset")
    if preset_name is None:
        preset_name = "blla_default"
    return get_preset(preset_name)
