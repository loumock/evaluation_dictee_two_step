"""Exporter les copies de la dictée 2015 pour la page « Copies » du site.

Le site public (GitHub Pages) ne peut contenir **aucune donnée d'élève**
(scans, transcriptions). Cette page interactive repose donc sur un export
**local uniquement** (``website/data_copies/``, gitignorré) que la page
``copies.qmd`` synchronise dans ``_site/`` au rendu — sur le site public,
l'export est absent et la page affiche un message d'aide.

L'export assemble, pour chaque copie du run de correction (40 copies,
graine 0) :

- le **scan** converti en PNG lisible par le navigateur (les fichiers
  fournis sont des TIFF bi-level, que les navigateurs n'affichent pas) ;
- la **segmentation** (boîtes de lignes Kraken, preset ``blla_default``)
  et la **transcription HTR** ligne à ligne (``trocr-large-fr``) — la
  combinaison recommandée du site ;
- la **transcription VLM** pleine page (du run de correction, two_stage) ;
- le **codage** : codes modèle par item (convention experts) + codes
  experts (CSV DEPP) + texte corrigé ;
- le **classement de difficulté** (nombre d'erreurs experts par copie)
  avec les copies repères : meilleure, quartiles, médiane, pire.

Usage (depuis ``evaluation/`` ; ``--extra htr`` pour la segmentation/HTR) :

    uv run python scripts/copies_export.py \
        --base /tmp/opencode/correction2015 \
        --scans /tmp/opencode/dictee2015/scans \
        --refs /tmp/opencode/dictee2015/ref \
        --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv \
        --out ../website/data_copies

Sans GPU (images + textes + codes seulement, sans segmentation) :
ajouter ``--no-htr``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from evaluation_dictee.data import DataAccess, load_expert_codes
from evaluation_dictee.models.coding import normalize_grid

#: Batch HTR (pur paramètre performant : le beam search ne dépend pas du batch).
BATCH_SIZE = 64
#: Codes experts comptés comme erreur (convention experts : 1 = correct,
#: i = illisible, exclu — les autres codes sont des erreurs).
ERREURS_EXPERT = {"0", "3", "4", "5", "9"}


def _charge_predictions(base: Path) -> tuple[str, list[dict]]:
    """Charge les records du run de correction (dernier ``*_predictions.jsonl``).

    Args:
        base: dossier du run (ou dossier contenant ``runs/``).

    Returns:
        ``(run_name, records)``.

    Raises:
        FileNotFoundError: si aucun fichier de prédictions.
    """
    dossier = base / "runs" if (base / "runs").is_dir() else base
    fichiers = sorted(dossier.glob("*_predictions.jsonl"))
    if not fichiers:
        raise FileNotFoundError(f"aucun *_predictions.jsonl dans {dossier}")
    predf = fichiers[-1]
    run = predf.name[: -len("_predictions.jsonl")]
    lignes = predf.read_text(encoding="utf-8").splitlines()
    records = [json.loads(ligne) for ligne in lignes if ligne]
    return run, records


def _erreurs_expert(codes: dict[str, str]) -> int:
    """Nombre d'erreurs experts d'une copie (``i`` = illisible, exclu)."""
    return sum(1 for c in codes.values() if c in ERREURS_EXPERT)


def _quartiles(valeurs: list[int]) -> tuple[int, int, int]:
    """Q1 / médiane / Q3 par position (suffisant pour 40 copies)."""
    v = sorted(valeurs)
    n = len(v)

    def take(q: float) -> int:
        return v[min(n - 1, int(round(q * (n - 1))))]

    return take(0.25), take(0.5), take(0.75)


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : exporte les copies vers le dossier ``--out``."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base",
        required=True,
        type=Path,
        help="Dossier du run de correction (…_predictions.jsonl).",
    )
    parser.add_argument(
        "--scans",
        required=True,
        type=Path,
        help="Dossier local des scans dictee-2015 (TIFF bi-level).",
    )
    parser.add_argument(
        "--refs",
        type=Path,
        default=None,
        help="Dossier local des références vote_400 (.txt, optionnel).",
    )
    parser.add_argument(
        "--experts",
        required=True,
        type=str,
        help="CSV de codes experts (local ou s3://…). str volontaire : "
        "Path('s3://…') réduirait le double slash.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("../website/data_copies"),
        help="Dossier de sortie (défaut : ../website/data_copies, gitignorré).",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=None,
        help="Grille JSON (défaut : configs/grille_dictee_2015.json).",
    )
    parser.add_argument(
        "--transcriber",
        default="trocr-large-fr",
        help="Transcribeur HTR du registre (défaut : trocr-large-fr).",
    )
    parser.add_argument(
        "--segment-preset",
        default="blla_default",
        help="Preset de segmentation Kraken (défaut : blla_default).",
    )
    parser.add_argument(
        "--no-htr",
        action="store_true",
        help="Sauter Kraken + TrOCR (pas de segmentation) — test sans GPU.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limiter au N premières copies (test)."
    )
    args = parser.parse_args(argv)

    run, records = _charge_predictions(args.base)
    experts = load_expert_codes(args.experts)
    grille_f = (
        args.grid or Path(__file__).resolve().parent.parent / "configs" / "grille_dictee_2015.json"
    )
    grid = normalize_grid(json.loads(grille_f.read_text(encoding="utf-8")))
    items_grille = grid.get("items") or []
    reference_text = grid.get("reference_text", "")

    # Copies du run avec leur nombre d'erreurs experts (clé de classement).
    copies: list[dict] = []
    for r in records:
        exp = experts.get(r["id"], {})
        if not exp:
            print(
                f"[copies] avertissement : {r['id']} absente des codes experts, écartée",
                file=sys.stderr,
            )
            continue
        copies.append({"record": r, "experts": exp, "n_err_expert": _erreurs_expert(exp)})
    copies.sort(key=lambda c: (c["n_err_expert"], c["record"]["id"]))
    if not copies:
        raise ValueError(
            "aucune copie du run n'est présente dans les codes experts : "
            "vérifier --base et --experts (mêmes identifiants de copie ?)"
        )
    if args.limit:
        copies = copies[: args.limit]
    print(f"[copies] {len(copies)} copies (run {run})")

    out: Path = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)

    # Segmenteurs/transcribeurs (registre) — imports lourds différés.
    segmenter = transcriber = None
    if not args.no_htr:
        from evaluation_dictee import envfix, registry
        from evaluation_dictee.models import KrakenSegmenter, TrOCRTranscriber

        envfix.prepare_environment()
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        seg_spec = registry.get_model("kraken-blla")
        seg_params = registry.segment_params(seg_spec, args.segment_preset)
        segmenter = KrakenSegmenter(seg_params, device)
        htr_spec = registry.get_model(args.transcriber)
        transcriber = TrOCRTranscriber(
            htr_spec.hf_id, device, {**htr_spec.params, "batch_size": BATCH_SIZE}
        )

    da = DataAccess("dictee-2015", scans=str(args.scans))
    pairs = {pid: sp for pid, sp, _ in da.list_pairs()}
    refs_dir: Path | None = args.refs

    index_copies: list[dict] = []
    t0 = time.perf_counter()
    for i, cop in enumerate(copies, 1):
        rec, exp, n_err_e = cop["record"], cop["experts"], cop["n_err_expert"]
        cid = rec["id"]
        scan_path = pairs.get(cid)
        if scan_path is None:
            print(f"[copies] avertissement : scan introuvable pour {cid}, écartée", file=sys.stderr)
            continue
        im = da.load_image(scan_path)
        im.convert("L").save(out / "images" / f"{cid}.png")

        seg_lines: list[dict] | None = None
        if segmenter is not None:
            lines = segmenter.segment(im)
            crops = [segmenter.crop(im, line) for line in lines]
            texts = transcriber.transcribe(crops) if crops else []
            seg_lines = [
                {"bbox": list(line.bbox), "text": texts[k] if k < len(texts) else ""}
                for k, line in enumerate(lines)
            ]

        # Codes par item : modèle (convention experts, schéma simplifiée) × expert.
        codes_m = {c["id"]: c for c in (rec.get("coding") or {}).get("codes") or []}
        items: list[dict] = []
        n_accord = n_desaccord = n_exclus = 0
        n_err_m = 0
        for it in items_grille:
            iid = it["id"]
            cm = codes_m.get(iid, {})
            code_m = cm.get("code")
            code_e = exp.get(iid, "")
            err_m = code_m is not None and code_m != "1"
            err_e = code_e in ERREURS_EXPERT
            n_err_m += 1 if err_m else 0
            if code_e == "i":
                n_exclus += 1
                accord = None
            else:
                accord = err_m == err_e
                n_accord += 1 if accord else 0
                n_desaccord += 0 if accord else 1
            items.append(
                {
                    "id": iid,
                    "attendu": it.get("mot", ""),
                    "code_modele": code_m,
                    "code_expert": code_e,
                    "correction": cm.get("correction"),
                    "confiance": cm.get("confidence"),
                    "accord": accord,
                }
            )

        ref_txt = ""
        if refs_dir is not None:
            ref_f = refs_dir / f"{cid}.txt"
            ref_txt = ref_f.read_text(encoding="utf-8").strip() if ref_f.exists() else ""

        copy_doc = {
            "id": cid,
            "image": f"images/{cid}.png",
            "img_w": im.width,
            "img_h": im.height,
            "n_err_expert": n_err_e,
            "n_err_modele": n_err_m,
            "n_items": len(items),
            "n_accord": n_accord,
            "n_desaccord": n_desaccord,
            "n_exclus": n_exclus,
            "segmentation": (
                {"preset": args.segment_preset, "transcriber": args.transcriber, "lines": seg_lines}
                if seg_lines is not None
                else None
            ),
            "transcription_vlm": rec.get("transcription") or "",
            "transcription_htr": (
                "\n".join(ligne["text"] for ligne in seg_lines) if seg_lines is not None else None
            ),
            "items": items,
            "texte_corrige": (rec.get("coding") or {}).get("texte_corrige") or "",
            "reference_texte": reference_text,
            "reference_vote400": ref_txt,
        }
        (out / f"copy_{cid}.json").write_text(
            json.dumps(copy_doc, ensure_ascii=False), encoding="utf-8"
        )
        index_copies.append(
            {
                "id": cid,
                "n_err_expert": n_err_e,
                "n_err_modele": n_err_m,
                "n_desaccord": n_desaccord,
            }
        )
        if i % 5 == 0 or i == len(copies):
            print(f"[copies] {i}/{len(copies)} — {cid} (t={time.perf_counter() - t0:.0f}s)")

    # Copies repères : meilleure / pire / médiane / quartiles (plus proche de la valeur).
    q1, q2, q3 = _quartiles([c["n_err_expert"] for c in copies])

    def proche(v: int) -> dict:
        """Copie dont le nombre d'erreurs experts est le plus proche de ``v``."""
        return min(copies, key=lambda c: (abs(c["n_err_expert"] - v), c["n_err_expert"]))

    repères = {
        "meilleure": copies[0]["record"]["id"],
        "pire": copies[-1]["record"]["id"],
        "moyenne": proche(q2)["record"]["id"],
        "q1": proche(q1)["record"]["id"],
        "q3": proche(q3)["record"]["id"],
    }
    index = {
        "run": run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_copies": len(index_copies),
        "classement": "n_err_expert croissant (plus facile → plus difficile)",
        "quartiles": {"q1": q1, "médiane": q2, "q3": q3},
        "repères": repères,
        "segmentation": (
            {"preset": args.segment_preset, "transcriber": args.transcriber}
            if not args.no_htr
            else None
        ),
        "copies": index_copies,
    }
    (out / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"[copies] écrit dans {out} ({len(index_copies)} copies, {time.perf_counter() - t0:.0f}s)"
    )
    print(f"[copies] repères : {repères}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
