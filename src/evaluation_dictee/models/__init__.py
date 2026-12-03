"""Modèles de la pipeline : segmentation, HTR, vision (servi), codage.

Les imports lourds (torch, transformers, kraken) sont différés dans chaque
module : l'import de ce package reste léger.
"""

from .coding import AlignmentCoder, HybridCoder, LLMCoder, align_items, make_coder
from .htr import TrOCRTranscriber
from .segment import KrakenSegmenter, Line
from .vision import ServedModelError, ServedVisionModel

__all__ = [
    "AlignmentCoder",
    "HybridCoder",
    "LLMCoder",
    "KrakenSegmenter",
    "Line",
    "ServedModelError",
    "ServedVisionModel",
    "TrOCRTranscriber",
    "align_items",
    "make_coder",
]
