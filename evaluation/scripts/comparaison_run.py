"""Lancer un run de la comparaison avec TrOCR batch 64 (dépôt inchangé).

Deux patches **en mémoire** avant de lancer la CLI — le dépôt n'est pas
modifié, le run reste reproductible depuis sa seule config YAML :

1. ``batch_size`` 16 → 64 sur les transcribeurs TrOCR (paramètre purement
   performant : le résultat du beam search ne dépend pas du batch).
2. Le repo HF ``personalizedrefrigerator/trocr-small-fr`` est **incomplet**
   (aucun fichier de tokenizer). Son vocabulaire (64 044) est identique à
   celui de ``microsoft/trocr-large-handwritten`` : on lui emprunte donc le
   processeur (tokenizer + prétraitement image), les poids viennent du repo
   d'origine.

Usage (depuis ``evaluation/``, machine GPU SSP Cloud, ``--extra htr``) :

    uv run python scripts/comparaison_run.py \
        --config configs/comparaison_dictee2015/cmp_blla_default_trocr-large-fr.yaml
"""

from __future__ import annotations

import sys
from dataclasses import replace

from evaluation_dictee import cli, registry
from evaluation_dictee.models import htr

#: Batch HTR de la comparaison (16 par défaut dans le registre).
BATCH_SIZE = 64
SMALL_FR = "personalizedrefrigerator/trocr-small-fr"
#: Source du processeur emprunté à small-fr (vocabulaire identique : 64 044).
LOAN_SOURCE = "microsoft/trocr-large-handwritten"

_orig_load_trocr = htr._load_trocr


def _load_trocr_patched(hf_id: str, device: str):
    """Chargement TrOCR ; pour small-fr, processeur emprunté à large-en."""
    if hf_id != SMALL_FR:
        return _orig_load_trocr(hf_id, device)
    key = (hf_id, device)
    if key not in htr._MODEL_CACHE:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(LOAN_SOURCE)
        model = VisionEncoderDecoderModel.from_pretrained(hf_id).to(device).eval()
        htr._MODEL_CACHE[key] = (processor, model)
        print(f"[comparaison_run] {hf_id} : processeur emprunté à {LOAN_SOURCE}")
    return htr._MODEL_CACHE[key]


def patch_htr_batch(batch_size: int) -> None:
    """Remplace le ``batch_size`` de tous les transcribeurs du registre."""
    for name, spec in registry.REGISTRY.items():
        if spec.kind == "transcriber":
            registry.REGISTRY[name] = replace(
                spec, params={**spec.params, "batch_size": batch_size}
            )


def main() -> int:
    """Applique les patches en mémoire puis délègue à la CLI."""
    patch_htr_batch(BATCH_SIZE)
    htr._load_trocr = _load_trocr_patched
    print(f"[comparaison_run] batch_size HTR -> {BATCH_SIZE}")
    return cli.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
