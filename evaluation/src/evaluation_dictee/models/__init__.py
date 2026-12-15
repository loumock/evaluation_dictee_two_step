"""Modèles de la pipeline : segmentation, HTR, vision (servi), codage.

Les imports lourds (torch, transformers, kraken) sont différés dans chaque
module : l'import de ce package reste léger.
"""

from .coding import (
    AlignmentCoder,
    CorrectionCoder,
    HybridCoder,
    LLMCoder,
    align_items,
    correct_with_llm,
    make_coder,
    normalize_grid,
)
from .grammar import GectorClassifier, complete_grid, load_grid
from .htr import TrOCRTranscriber
from .segment import KrakenSegmenter, Line
from .vision import ServedModelError, ServedVisionModel

__all__ = [
    "AlignmentCoder",
    "CorrectionCoder",
    "GectorClassifier",
    "HybridCoder",
    "KrakenSegmenter",
    "LLMCoder",
    "Line",
    "ServedModelError",
    "ServedVisionModel",
    "TrOCRTranscriber",
    "align_items",
    "complete_grid",
    "correct_with_llm",
    "load_grid",
    "make_coder",
    "normalize_grid",
]
