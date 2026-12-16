"""Étape 2 du pipeline HTR : repositionnement des mots intercalés.

Post-traitement de l'export local de la page « Copies » : pour chaque copie,
recherche les **mots intercalés** (l'élève écrit un mot oublié sur une ligne à
part + flèche / caret vers sa place, invisible au HTR texte) et les repositionne
juste avant le mot cible dans la transcription élaguée.

Le signal visuel (flèche / caret) est détecté par un VLM servi sur le scan
(recadrage autour du mot isolé) ; le déplacement lui-même est déterministe.
Garde-fou de fidélité : le multisous-ensemble de mots reste inchangé (aucun mot
créé / supprimé / corrigé) — sinon retombée sur l'élaguée sans déplacement.

Ce script **ne relance ni l'élagage ni la correction LLM** : il lit
``transcription_elaguee`` + ``segmentation`` + l'image de l'export
(``data_copies``), n'appelle que le VLM (les mots isolés uniquement), et écrit
dans chaque ``copy_*.json`` les champs ``transcription_repositionnee`` et
``repositionnements`` (métadonnées : mot, cible, direction, appliqué). Ces
champs alimentent le visionneuse (les transcriptions à chaque étape).

Usage (depuis ``evaluation/`` ; nécessite llm.lab : ``LLM_BASE_URL`` +
``LLM_API_KEY``) :

    uv run python scripts/repositionnement.py \
        --copies ../website/data_copies \
        --model gemma4-26b-moe
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evaluation_dictee.models.reposition import est_mot_isole, repositionner_mots_intercales
from evaluation_dictee.models.vision import ServedVisionModel


def _candidats(dossier: Path) -> list[tuple[str, Path]]:
    """Copies ayant au moins une ligne « mot isolé » dans la segmentation.

    Args:
        dossier: dossier ``data_copies``.

    Returns:
        ``(copy_id, chemin du JSON)`` des copies à traiter (triées).
    """
    out: list[tuple[str, Path]] = []
    for f in sorted(dossier.glob("copy_*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        lignes = (doc.get("segmentation") or {}).get("lines") or []
        if any(est_mot_isole(ligne.get("text", "")) for ligne in lignes):
            out.append((doc["id"], f))
    return out


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : repositionne les mots intercalés dans l'export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copies",
        required=True,
        type=Path,
        help="Dossier de l'export local (data_copies) à mettre à jour.",
    )
    parser.add_argument(
        "--model",
        default="gemma4-26b-moe",
        help="VLM servi par llm.lab (défaut : gemma4-26b-moe).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Appels VLM en parallèle (défaut : 4).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Ne traiter que les N premières copies (0 = toutes) — test rapide.",
    )
    args = parser.parse_args(argv)

    cibles = _candidats(args.copies)
    if args.limit and 0 < args.limit < len(cibles):
        cibles = cibles[: args.limit]
    print(f"[repositionnement] {len(cibles)} copies avec au moins un mot isolé")
    if not cibles:
        return 0

    model = ServedVisionModel(args.model)
    t0 = time.perf_counter()
    n_deplaces = 0
    n_copies_maj = 0

    def _traiter(copy_id: str, chemin: Path) -> dict:
        doc = json.loads(chemin.read_text(encoding="utf-8"))
        elaguee = doc.get("transcription_elaguee") or ""
        lignes = (doc.get("segmentation") or {}).get("lines") or []
        img = args.copies / (doc.get("image") or f"images/{copy_id}.png")
        if not elaguee or not lignes:
            return {
                "id": copy_id,
                "deplaces": 0,
                "ok": False,
                "raison": "pas d'élagué/segmentation",
            }
        if not img.exists():
            return {"id": copy_id, "deplaces": 0, "ok": False, "raison": f"image absente {img}"}
        try:
            repositionnee, repositionnements = repositionner_mots_intercales(
                model, elaguee, lignes, img
            )
        except Exception as exc:  # noqa: BLE001 — loguer, ne pas planter le lot
            return {"id": copy_id, "deplaces": 0, "ok": False, "raison": str(exc)}
        doc["transcription_repositionnee"] = repositionnee
        doc["repositionnements"] = repositionnements
        chemin.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        deplaces = sum(1 for r in repositionnements if r.get("applied"))
        return {"id": copy_id, "deplaces": deplaces, "ok": True, "n": len(repositionnements)}

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = {ex.submit(_traiter, cid, p): cid for cid, p in cibles}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            n_copies_maj += 1 if r["ok"] else 0
            n_deplaces += r.get("deplaces", 0)
            stat = (
                f"mots déplacés={r.get('deplaces', 0)} (détections={r.get('n', 0)})"
                if r["ok"]
                else f"IGNORED : {r.get('raison')}"
            )
            print(f"[repositionnement] {i}/{len(futures)} {r['id']} : {stat}", file=sys.stderr)

    print(
        f"[repositionnement] {n_copies_maj}/{len(cibles)} copies traitées, "
        f"{n_deplaces} mot(s) déplacé(s), t={time.perf_counter() - t0:.0f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
