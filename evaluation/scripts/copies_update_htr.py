"""Re-coder l'export local de la page « Copies » avec un run de correction HTR.

L'export ``data_copies/`` est initialement produit par ``copies_export.py`` à
partir d'un run de correction (par défaut le run VLM two_stage). Ce script le
**re-code** avec les codes d'un run de correction basé sur la transcription
HTR (produit par ``scripts/correction_htr.py``), sans recalculer l'HTR ni les
images (les scans d'origine ne sont plus nécessaires) :

- les ``items[].code_modele`` / ``correction`` / ``confiance`` sont remplacés
  par ceux du run HTR ;
- l'accord et les effectifs (``n_err_modele`` / ``n_accord`` / ``n_desaccord`` /
  ``n_exclus``) sont recalculés contre les codes experts (inchangés) ;
- ``texte_corrige`` est remplacé par le texte corrigé du run HTR ;
- ``transcription_elaguee`` est remplacé par la transcription HTR élaguée du
  run HTR (le parasite retiré par l'LLM, fautes de l'élève conservées) ;
- ``transcription_vlm`` est vidé (la transcription de référence est désormais
  la HTR, déjà présente dans ``transcription_htr``).

Usage (depuis ``evaluation/``) :

    uv run python scripts/copies_update_htr.py \
        --out ../website/data_copies \
        --run /tmp/opencode/htr_correc2015
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: Codes experts comptés comme erreur (convention experts : 1 = correct,
#: i = illisible exclu ; les autres codes sont des erreurs). Identique à
#: ``copies_export.ERREURS_EXPERT``.
ERREURS_EXPERT = {"0", "3", "4", "5", "9"}


def _charger_records(dossier_run: Path) -> dict[str, dict]:
    """Charge, par copie, le record complet du run (``{copy_id: record}``).

    Le record porte ``coding`` (les codes) et, depuis l'élagage,
    ``transcription_elaguee`` (la HTR dont les parties parasites ont été
    retirées par l'LLM, fautes de l'élève conservées).

    Args:
        dossier_run: dossier du run (ou dossier contenant ``runs/``).

    Returns:
        ``copy_id -> record`` (``{"coding": …, "transcription_elaguee": …, …}``).

    Raises:
        FileNotFoundError: si aucun ``*_predictions.jsonl``.
    """
    dossier = dossier_run / "runs" if (dossier_run / "runs").is_dir() else dossier_run
    fichiers = sorted(dossier.glob("*_predictions.jsonl"))
    if not fichiers:
        raise FileNotFoundError(f"aucun *_predictions.jsonl dans {dossier}")
    out: dict[str, dict] = {}
    for ligne in fichiers[-1].read_text(encoding="utf-8").splitlines():
        if ligne:
            rec = json.loads(ligne)
            rec["coding"] = rec.get("coding") or {}
            out[rec["id"]] = rec
    return out


def _recoder_items(items: list[dict], codes: dict[str, dict]) -> tuple[int, int, int, int]:
    """Remplace les codes modèle d'une copie et recalcule l'accord.

    Args:
        items: items de la copie (ordre grille), à mettre à jour en place.
        codes: ``item_id -> {"code", "correction", "confidence"}`` du run HTR.

    Returns:
        ``(n_err_modele, n_accord, n_desaccord, n_exclus)`` recalculés.
    """
    n_err_m = n_accord = n_desaccord = n_exclus = 0
    for it in items:
        c = codes.get(it["id"], {})
        code_m = c.get("code")
        code_m = str(code_m).strip() if code_m not in (None, "") else None
        code_e = it.get("code_expert", "")
        it["code_modele"] = code_m
        it["correction"] = c.get("correction")
        it["confiance"] = c.get("confidence")
        err_m = code_m is not None and code_m != "1"
        err_e = code_e in ERREURS_EXPERT
        n_err_m += 1 if err_m else 0
        if code_e == "i":
            it["accord"] = None
            n_exclus += 1
        else:
            accord = err_m == err_e
            it["accord"] = accord
            n_accord += 1 if accord else 0
            n_desaccord += 0 if accord else 1
    return n_err_m, n_accord, n_desaccord, n_exclus


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : re-code l'export Copies avec un run HTR."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Dossier de l'export local (data_copies) à mettre à jour.",
    )
    parser.add_argument(
        "--run",
        required=True,
        type=Path,
        help="Dossier du run HTR (…_predictions.jsonl, de correction_htr.py).",
    )
    args = parser.parse_args(argv)

    records_par_copie = _charger_records(args.run)
    print(f"[copies-htr] {len(records_par_copie)} copies codées dans le run HTR")

    copies_f = sorted(args.out.glob("copy_*.json"))
    if not copies_f:
        raise FileNotFoundError(f"aucun copy_*.json dans {args.out}")

    n_maj = 0
    index_copies: list[dict] = []
    for f in copies_f:
        doc = json.loads(f.read_text(encoding="utf-8"))
        cid = doc["id"]
        rec = records_par_copie.get(cid)
        if rec is None:
            print(
                f"[copies-htr] avertissement : {cid} absente du run HTR, ignorée", file=sys.stderr
            )
            continue
        coding = rec["coding"]
        codes = {c["id"]: c for c in coding.get("codes", [])}
        n_err_m, n_accord, n_desaccord, n_exclus = _recoder_items(doc.get("items", []), codes)
        doc["n_err_modele"] = n_err_m
        doc["n_accord"] = n_accord
        doc["n_desaccord"] = n_desaccord
        doc["n_exclus"] = n_exclus
        doc["texte_corrige"] = coding.get("texte_corrige") or ""
        # Transcription HTR élaguée (parasite retiré par l'LLM, fautes
        # conservées) — le visionneuse la montre à côté du texte attendu.
        doc["transcription_elaguee"] = rec.get("transcription_elaguee") or ""
        doc["transcription_vlm"] = ""  # la référence est désormais la HTR
        f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        n_maj += 1
        index_copies.append(
            {
                "id": cid,
                "n_err_expert": doc.get("n_err_expert"),
                "n_err_modele": n_err_m,
                "n_desaccord": n_desaccord,
            }
        )

    # index.json : mettre à jour n_err_modele / n_desaccord (classement et
    # repères reposent sur n_err_expert, inchangé).
    index_f = args.out / "index.json"
    if index_f.exists():
        index = json.loads(index_f.read_text(encoding="utf-8"))
        maj = {c["id"]: c for c in index_copies}
        for c in index.get("copies", []):
            if c["id"] in maj:
                c["n_err_modele"] = maj[c["id"]]["n_err_modele"]
                c["n_desaccord"] = maj[c["id"]]["n_desaccord"]
        index_f.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[copies-htr] {n_maj} copies re-codées avec le run HTR dans {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
