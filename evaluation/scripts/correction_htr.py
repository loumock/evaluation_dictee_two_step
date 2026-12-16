"""Générer un run de correction basé sur la transcription HTR (three_stage).

Produit le run ``dictee2015_three_stage_correc_qwen3-8-27b_c40`` : la
correction LLM (codes experts + texte corrigé + confiance) appliquée à la
transcription **HTR** (Kraken ``blla_default`` + TrOCR ``trocr-large-fr``)
des 40 copies de la dictée 2015.

Pipeline : ``Kraken → TrOCR → LLM élagage → LLM correcteur``. L'élagage
(:func:`evaluation_dictee.models.coding.clean_transcript_with_llm`) retire du
texte HTR les parties **parasites** (en-têtes imprimés « Dictée » /
« Situation X », mentions institutionnelles, nom / date, bruit OCR) : le
correcteur code ensuite **à partir de la transcription élaguée**, sans être
brouillé par le parasite. La transcription brute HTR est conservée dans le
record (champ ``transcription``), l'élaguée en ``transcription_elaguee``.

Pourquoi ce script : le run de correction ``three_stage`` canonique est
``Kraken → TrOCR → LLM correcteur``. La transcription HTR est **déterministe**
(même preset Kraken + même modèle TrOCR + mêmes scans) et déjà calculée dans
l'export local de la page « Copies » (``website/data_copies/copy_*.json``,
champ ``transcription_htr``) — elle y est construite exactement comme dans le
pipeline (``"\n".join(lignes)``). Ce script la **réutilise** et ne relance que
les étapes stochastiques (élagage + correction LLM) : pas de GPU, pas de
reconstruction des scans.

Usage (depuis ``evaluation/`` ; nécessite llm.lab : ``LLM_BASE_URL`` +
``LLM_API_KEY``) :

    uv run python scripts/correction_htr.py \
        --copies ../website/data_copies \
        --out /tmp/opencode/htr_correc2015

Sortie : ``<out>/runs/<run_name>_predictions.jsonl`` (+ ``_config.yaml``),
consommable par::

    uv run python scripts/coding_metrics.py --base <out> \
        --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv \
        --out ../website/data
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evaluation_dictee.metrics import error_rate, norm_tolerant
from evaluation_dictee.models.coding import (
    clean_transcript_with_llm,
    correct_with_llm,
    normalize_grid,
)
from evaluation_dictee.models.vision import ServedVisionModel

#: Nom du run produit (convention : approche + modèle de correction + taille
#: d'échantillon). Doit rester stable : le site l'utilise comme clé.
RUN_NAME = "dictee2015_three_stage_correc_qwen3-8-27b_c40"

#: Config résolue, sauvegardée à côté du JSONL (invariant : un run reproductible
#: à partir de sa seule config).
CONFIG_TEMPLATE = """\
# Run de correction three_stage dictée 2015 (HTR → LLM élagage → LLM correcteur).
# Généré par scripts/correction_htr.py : la transcription HTR est réutilisée
# depuis l'export local (déterministe), seuls l'élagage et la correction LLM
# sont relancés. L'élagage retire les parties parasites (en-têtes imprimés,
# mentions institutionnelles, bruit OCR) ; le correcteur code à partir de la
# transcription élaguée (conservée dans le record, champ transcription_elaguee)
# selon le barème de la grille (``grid.scheme`` ci-dessous).
approach: three_stage
dataset: dictee-2015
segmentation:
  model: kraken-blla
  preset: blla_default
htr:
  model: trocr-large-fr
coding:
  mode: correction
  model: qwen3-8-27b
grid:
  scheme: {scheme}
data:
  limit: 40
  seed: 0
  annotations: s3://projet-production-ecrits-depp/resultat_dictee_2015.csv
run:
  device: cpu          # la transcription HTR est réutilisée (pas de GPU)
  concurrency: 1
  run_name: dictee2015_three_stage_correc_qwen3-8-27b_c40
"""


def _charger_copies(dossier: Path) -> list[tuple[str, str]]:
    """Charge (copy_id, transcription_htr) depuis l'export local de la page Copies.

    Args:
        dossier: dossier ``data_copies`` contenant ``copy_*.json``.

    Returns:
        Les paires ``(id, transcription)`` des copies ayant une transcription
        HTR non vide, triées par id.

    Raises:
        FileNotFoundError: si aucune copie n'a de ``transcription_htr``.
    """
    paires: list[tuple[str, str]] = []
    for f in sorted(dossier.glob("copy_*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        txt = (doc.get("transcription_htr") or "").strip()
        if txt:
            paires.append((doc["id"], doc.get("transcription_htr") or ""))
    if not paires:
        raise FileNotFoundError(
            f"aucune transcription_htr non vide dans {dossier} — "
            "vérifier que l'export de la page Copies a été généré avec --extra htr."
        )
    return paires


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : génère le run de correction HTR."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copies",
        required=True,
        type=Path,
        help="Dossier de l'export local (data_copies) source des transcription_htr.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Dossier de travail de sortie (le JSONL va dans <out>/runs/).",
    )
    parser.add_argument(
        "--grille",
        type=Path,
        default=Path("configs/grille_dictee_2015.json"),
        help="Grille JSON normalisée (défaut : configs/grille_dictee_2015.json).",
    )
    parser.add_argument(
        "--grid-scheme",
        default="complete",
        choices=["complete", "simplifiee"],
        help="Schéma de codes du correcteur : complete = barème DEPP complet "
        "1/3/4/5/9/0 (défaut — codes experts), simplifiee = 1/9/0.",
    )
    parser.add_argument(
        "--model",
        default="qwen3-8-27b",
        help="Nom du LLM correcteur servi par llm.lab (défaut : qwen3-8-27b).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Appels LLM servis en parallèle (défaut : 4, comme le run VLM).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Ne traiter que les N premières copies (0 = toutes) — test rapide.",
    )
    args = parser.parse_args(argv)

    paires = _charger_copies(args.copies)
    if args.limit and 0 < args.limit < len(paires):
        paires = paires[: args.limit]
    print(f"[correction-htr] {len(paires)} copies avec transcription HTR")

    grid = normalize_grid(json.loads(args.grille.read_text(encoding="utf-8")))
    # Le schéma de la config commande le vocabulaire du prompt LLM et les codes
    # attendus (mêmes règles que ``runner._grid``). Par défaut : barème DEPP
    # complet 1/3/4/5/9/0 — sinon le correcteur retombe sur le défaut
    # ``simplifiee`` (1/9/0) et n'émet jamais 3/4/5.
    grid["scheme"] = args.grid_scheme
    # Texte attendu de la dictée (grille), normalisation tolérante : sert de
    # référence pour la garde-fou anti-hallucination de l'élagage.
    ref_t = norm_tolerant(grid.get("reference_text", ""))
    model = ServedVisionModel(args.model)

    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    pred_path = runs_dir / f"{RUN_NAME}_predictions.jsonl"

    def _corriger(copy_id: str, transcription: str) -> dict:
        """Correction d'une copie (1 retry en cas d'échec), retourne le record.

        Pipeline par copie : élagage LLM (retirer les parties parasites de la
        transcription HTR) puis correction LLM **sur la transcription élaguée**.
        La transcription brute est conservée (``transcription``), l'élaguée en
        ``transcription_elaguee`` — la correction porte sur l'élaguée.
        """
        for essai in (1, 2):
            try:
                elaguee = clean_transcript_with_llm(model, transcription)
                # Garde-fou anti-amputation : la sortie élaguée doit rester
                # proche du texte attendu de la grille (CER tolérant < 0.6).
                # Sinon le LLM a trop supprimé (ex. ne garde que le titre
                # « Dictée », CER ≈ 0.98) et on retombe sur la transcription
                # brute plutôt que de coder un texte amputé. (La réécriture /
                # l'hallucination est déjà bloquée par la fidélité par
                # sous-suite de mots, dans clean_transcript_with_llm ; une
                # comparaison *relative* élaguée/brute serait ici trompeuse :
                # sur une copie dont la brute est noyée de bruit OCR, le bruit
                # abaisse artificiellement le CER de la brute.)
                if error_rate(ref_t, norm_tolerant(elaguee)) > 0.6:
                    print(
                        f"[correction-htr] {copy_id} élagage trop éloigné du texte "
                        "attendu (CER > 0.6) → on retombe sur la transcription brute",
                        file=sys.stderr,
                    )
                    elaguee = transcription
                coding = correct_with_llm(model, elaguee, grid)
                return {
                    "id": copy_id,
                    "transcription": transcription,
                    "transcription_elaguee": elaguee,
                    "coding": coding,
                }
            except Exception as exc:  # noqa: BLE001 — loguer et réessayer une fois.
                print(
                    f"[correction-htr] {copy_id} essai {essai} échec : {exc}",
                    file=sys.stderr,
                )
        # Deux échecs : record sans codes (détecté plus bas), le run ne plante pas.
        return {
            "id": copy_id,
            "transcription": transcription,
            "transcription_elaguee": transcription,
            "coding": {"kind": "items", "codes": [], "convention": "expert"},
        }

    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = {
            ex.submit(_corriger, copy_id, transcription): copy_id
            for copy_id, transcription in paires
        }
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            results[rec["id"]] = rec
            n_codes = len(rec["coding"].get("codes", []))
            if i % 5 == 0 or i == len(futures):
                print(
                    f"[correction-htr] {i}/{len(futures)} — {rec['id']} "
                    f"(codes={n_codes}, t={time.perf_counter() - t0:.0f}s)"
                )

    n_ok = sum(1 for r in results.values() if r["coding"].get("codes"))
    n_vide = len(results) - n_ok
    with pred_path.open("w", encoding="utf-8") as out:
        for copy_id in sorted(results):
            out.write(json.dumps(results[copy_id], ensure_ascii=False) + "\n")

    (runs_dir / f"{RUN_NAME}_config.yaml").write_text(
        CONFIG_TEMPLATE.format(scheme=args.grid_scheme), encoding="utf-8"
    )
    print(
        f"[correction-htr] écrit {pred_path} ({n_ok} codes, {n_vide} vides, "
        f"t={time.perf_counter() - t0:.0f}s)"
    )
    if n_vide:
        print(
            f"[correction-htr] ATTENTION : {n_vide} copie(s) sans codes — la réponse "
            "LLM était probablement tronquée (budget de tokens) ou illisible.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
