"""Transcription HTR ligne par ligne (TrOCR).

Étape 2 de la pipeline ``three_stage``. TrOCR est conçu pour des **images
d'une seule ligne** : c'est la raison d'être de l'étape 1 (découpage).

Le modèle est chargé une seule fois par processus et mis en cache (chargement
lourd : poids + décodage). La transcription n'est **jamais corrigée** : on lit
les fautes des élèves telles quelles pour pouvoir les évaluer.
"""

from __future__ import annotations

# Cache de modèles chargés (par identifiant HF + device) : évite de recharger
# les poids à chaque run dans le même processus.
# Valeur : tuple ``(processor, model)``.
_MODEL_CACHE: dict[tuple[str, str], tuple] = {}


def _load_trocr(hf_id: str, device: str):
    """Charge (ou récupère du cache) le modèle + processeur TrOCR.

    Returns:
        (processor, model) prêts sur ``device``.
    """
    key = (hf_id, device)
    if key not in _MODEL_CACHE:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(hf_id)
        model = VisionEncoderDecoderModel.from_pretrained(hf_id).to(device).eval()
        _MODEL_CACHE[key] = (processor, model)
    return _MODEL_CACHE[key]


class TrOCRTranscriber:
    """Transcripteur HTR basé sur TrOCR.

    Args:
        hf_id: identifiant Hugging Face du modèle.
        device: ``cuda`` ou ``cpu``.
        params: ``num_beams``, ``max_new_tokens``, ``batch_size``.
    """

    def __init__(self, hf_id: str, device: str, params: dict | None = None):
        self.hf_id = hf_id
        self.device = device
        self.params = dict(params or {})
        self.params.setdefault("num_beams", 4)
        self.params.setdefault("max_new_tokens", 128)
        self.params.setdefault("batch_size", 16)
        self._processor, self._model = _load_trocr(hf_id, device)

    def transcribe(self, crops) -> list[str]:
        """Transcrit une liste d'images de lignes.

        Args:
            crops: liste d'images PIL (une par ligne).

        Returns:
            Liste de chaînes (une par ligne), espaces compressés.
        """
        texts: list[str] = []
        for i in range(0, len(crops), self.params["batch_size"]):
            batch = crops[i : i + self.params["batch_size"]]
            pv = self._processor(images=batch, return_tensors="pt").pixel_values.to(self.device)
            ids = self._model.generate(
                pv,
                num_beams=self.params["num_beams"],
                max_new_tokens=self.params["max_new_tokens"],
            )
            texts += self._processor.batch_decode(ids, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def transcribe_lines(self, crops) -> list[str]:
        """Alias lisible de :meth:`transcribe`."""
        return self.transcribe(crops)
