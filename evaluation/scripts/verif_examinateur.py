"""Vérifier la fidélité du LLM de correction sur la transcription de référence.

Donne au LLM correcteur la **transcription de référence** de la copie —
``reference_vote400`` de l'export local, la lecture fidèle du travail réel de
l'élève **sans bruit HTR** — et vérifie que les codes produits **collent aux
codes experts** (``code_expert`` de la même copie).

Logique : sur une transcription propre (celle que l'examinateur lit), un LLM
fidèle doit coder comme l'examinateur. Si c'est le cas, l'écart observé sur le
run réel (HTR) provient du **bruit de reconnaissance**, pas du raisonnement de
codage du LLM. C'est donc un test d'isolation de la compétence de codage.

Pas d'étape d'élagage : la transcription de référence est déjà propre.

Usage (depuis ``evaluation/`` ; llm.lab : ``LLM_BASE_URL`` + ``LLM_API_KEY``) :

    uv run python scripts/verif_examinateur.py \
        --copies ../website/data_copies \
        --out /tmp/opencode/verif_examinateur --concurrency 4

Sans LLM, à partir des métriques d'un run existant (export pour le site) :

    uv run python scripts/verif_examinateur.py \
        --metrics <out>/runs/verif_examinateur_metrics.json \
        --export-website ../website/data

Sortie (dans ``<out>/runs/``) :
    - ``verif_examinateur_predictions.jsonl`` — 1 ligne/copie : transcription de
      référence, codes LLM, codes experts, accord item par item ;
    - ``verif_examinateur_metrics.json`` — agrégats (accord exact + binaire,
      kappa, matrice de confusion, accord par item).

Export ``--export-website <dossier>`` : écrit ``verif_examinateur.json`` dans
le dossier (``website/data/``) — **métriques seules, aucune donnée d'élève**,
rechargé au rendu par la section « Fidélité du correcteur » de la page
« Codage » du site.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evaluation_dictee.models.coding import correct_with_llm, normalize_grid
from evaluation_dictee.models.vision import ServedVisionModel

RUN_NAME = "verif_examinateur"
CODES_BARREME = ("1", "3", "4", "5", "9", "0")


def _expert_codes(copy: dict) -> dict[str, str]:
    """Codes experts par id d'item (``code_expert`` de l'export local).

    Args:
        copy: contenu d'un ``copy_*.json``.

    Returns:
        ``{id_item: code_expert}`` (codes ``1/3/4/5/9/0`` ou ``i`` illisible).
    """
    return {
        str(it["id"]): str(it.get("code_expert", "")).strip()
        for it in copy.get("items", [])
        if it.get("id") is not None
    }


def _kappa(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> float:
    """Kappa de Cohen sur des paires (vrai, prédit), multi-classes.

    Args:
        pairs: paires ``(code_expert, code_llm)``.
        labels: ensemble de classes pour la matrice.

    Returns:
        Le kappa (0 = chance, 1 = accord parfait) ; 0.0 si non défini.
    """
    if not pairs:
        return 0.0
    n = len(pairs)
    labels = tuple(labels)
    idx = {c: i for i, c in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for a, b in pairs:
        if a in idx and b in idx:
            mat[idx[a]][idx[b]] += 1
    po = sum(mat[i][i] for i in range(len(labels))) / n
    row = [sum(mat[i]) for i in range(len(labels))]
    col = [sum(mat[i][j] for i in range(len(labels))) for j in range(len(labels))]
    pe = sum(row[i] * col[i] for i in range(len(labels))) / (n * n)
    return 0.0 if pe >= 1 else (po - pe) / (1 - pe)


def _confusion(pairs: list[tuple[str, str]]) -> list[list[int]]:
    """Matrice de confusion (lignes = experts, colonnes = LLM), ordre barème."""
    labels = [c for c in CODES_BARREME]
    idx = {c: i for i, c in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for a, b in pairs:
        if a in idx and b in idx:
            mat[idx[a]][idx[b]] += 1
    return mat


def exporter_site(metrics: dict, dossier: Path) -> Path:
    """Écrit l'agrégat « site » (métriques seules, aucune donnée d'élève).

    Le JSON slim ``verif_examinateur.json`` est versionné avec le site
    (``website/data/``) et **rechargé au rendu** par la section « Fidélité
    du correcteur » de la page « Codage » : seules les métriques y figurent
    (aucune transcription, aucun code par copie — les microdonnées restent
    sur S3, jamais en Git).

    Args:
        metrics: agrégats complets du run (contenu de
            ``verif_examinateur_metrics.json``).
        dossier: dossier de destination (typiquement ``website/data``).

    Returns:
        Le chemin du fichier ``verif_examinateur.json`` écrit.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    slim = {
        "model": metrics.get("model"),
        "n_copies": metrics.get("n_copies"),
        "n_items": metrics.get("n_items"),
        "accord_exact": metrics.get("accord_exact"),
        "accord_binaire": metrics.get("accord_binaire"),
        "kappa_exact": metrics.get("kappa_exact"),
        "kappa_binaire": metrics.get("kappa_binaire"),
        "confusion_expert_x_llm": metrics.get("confusion_expert_x_llm"),
        "per_item": metrics.get("per_item", []),
        "genere_le": datetime.date.today().isoformat(),
    }
    chemin = dossier / f"{RUN_NAME}.json"
    chemin.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : compare le codage LLM (référence) au codage expert."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copies",
        type=Path,
        default=None,
        help="Dossier de l'export local (data_copies) : transcription de "
        "référence + codes experts. (indispensable sans --metrics)",
    )
    parser.add_argument(
        "--ref-field",
        default="reference_vote400",
        help="Champ de la transcription de référence (défaut reference_vote400).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Dossier de travail de sortie (les sorties vont dans <out>/runs/). "
        "(indispensable sans --metrics)",
    )
    parser.add_argument(
        "--grille",
        type=Path,
        default=Path("configs/grille_dictee_2015.json"),
        help="Grille JSON normalisée (défaut configs/grille_dictee_2015.json).",
    )
    parser.add_argument(
        "--model",
        default="qwen3-8-27b",
        help="Nom du LLM correcteur servi par llm.lab (défaut qwen3-8-27b).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Appels LLM servis en parallèle (défaut 4).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Ne traiter que les N premières copies (0 = toutes) — test rapide.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        metavar="CHEMIN",
        help="Métriques d'un run existant (verif_examinateur_metrics.json) : "
        "aucun appel LLM ; sert l'export site avec --export-website.",
    )
    parser.add_argument(
        "--export-website",
        type=Path,
        default=None,
        metavar="DOSSIER",
        help="Écrire l'agrégat « site » (verif_examinateur.json, métriques "
        "seules) dans ce dossier (typiquement ../website/data).",
    )
    args = parser.parse_args(argv)

    if args.metrics is not None:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        if args.export_website is not None:
            chemin = exporter_site(metrics, args.export_website)
            print(f"[verif-exam] agrégat site écrit : {chemin}")
        return 0
    if args.copies is None or args.out is None:
        parser.error("--copies et --out sont indispensables sans --metrics")

    grid = normalize_grid(json.loads(args.grille.read_text(encoding="utf-8")))
    grid["scheme"] = "complete"  # barème DEPP complet, comme les experts.
    model = ServedVisionModel(args.model)

    copies = []
    for f in sorted(args.copies.glob("copy_*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        ref = (doc.get(args.ref_field) or "").strip()
        if ref and doc.get("id"):
            copies.append((doc["id"], ref, _expert_codes(doc)))
    if args.limit and 0 < args.limit < len(copies):
        copies = copies[: args.limit]
    if not copies:
        raise FileNotFoundError(f"aucune {args.ref_field} non vide dans {args.copies}.")
    print(f"[verif-exam] {len(copies)} copies avec transcription de référence")

    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    pred_path = runs_dir / f"{RUN_NAME}_predictions.jsonl"

    def _verifier(copy_id: str, ref: str, expert: dict[str, str]) -> dict:
        """Corrige une transcription de référence, compare aux codes experts."""
        for essai in (1, 2):
            try:
                coding = correct_with_llm(model, ref, grid)
                break
            except Exception as exc:  # noqa: BLE001 — loguer et réessayer une fois.
                print(f"[verif-exam] {copy_id} essai {essai} échec : {exc}", file=sys.stderr)
        else:
            coding = {"kind": "items", "codes": [], "convention": "expert"}

        llm = {str(c["id"]): c["code"] for c in coding.get("codes", [])}
        items = []
        for iid, ecode in expert.items():
            lcode = llm.get(iid, "")
            if ecode.lower() == "i" or not ecode:  # illisible : hors jugement.
                continue
            items.append(
                {
                    "id": iid,
                    "expert": ecode,
                    "llm": lcode,
                    "accord_exact": ecode == lcode,
                }
            )
        return {
            "id": copy_id,
            "ref_field": args.ref_field,
            "transcription_ref": ref,
            "coding": coding,
            "expert_codes": expert,
            "items": items,
        }

    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = {ex.submit(_verifier, cid, ref, expert): cid for cid, ref, expert in copies}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            results[rec["id"]] = rec
            if i % 5 == 0 or i == len(futures):
                print(
                    f"[verif-exam] {i}/{len(futures)} — {rec['id']} "
                    f"(t={time.perf_counter() - t0:.0f}s)"
                )

    # Agrégats.
    pairs_exact: list[tuple[str, str]] = []
    pairs_bin: list[tuple[str, str]] = []
    per_item: dict[str, dict[str, int]] = {}
    n_ok = 0
    for rec in results.values():
        if not rec["items"]:
            continue
        n_ok += 1
        for it in rec["items"]:
            pairs_exact.append((it["expert"], it["llm"]))
            a_err = it["expert"] != "1"
            b_err = it["llm"] != "1" if it["llm"] else True
            pairs_bin.append(("1" if not a_err else "9", "1" if not b_err else "9"))
            st = per_item.setdefault(it["id"], {"n": 0, "exact": 0, "bin": 0})
            st["n"] += 1
            st["exact"] += int(it["accord_exact"])
            st["bin"] += int(a_err == b_err)

    n = len(pairs_exact)
    metrics = {
        "ref_field": args.ref_field,
        "model": args.model,
        "n_copies": n_ok,
        "n_items": n,
        "accord_exact": round(sum(1 for a, b in pairs_exact if a == b) / n, 4) if n else None,
        "accord_binaire": round(sum(1 for a, b in pairs_bin if a == b) / n, 4) if n else None,
        "kappa_exact": round(_kappa(pairs_exact, CODES_BARREME), 4) if n else None,
        "kappa_binaire": round(_kappa(pairs_bin, ("1", "9")), 4) if n else None,
        "confusion_expert_x_llm": {
            "labels": list(CODES_BARREME),
            "matrix": _confusion(pairs_exact),
        },
        "per_item": [
            {
                "id": iid,
                "n": st["n"],
                "accord_exact": round(st["exact"] / st["n"], 4),
                "accord_binaire": round(st["bin"] / st["n"], 4),
            }
            for iid, st in per_item.items()
        ],
    }

    with pred_path.open("w", encoding="utf-8") as out:
        for copy_id in sorted(results):
            out.write(json.dumps(results[copy_id], ensure_ascii=False) + "\n")
    (runs_dir / f"{RUN_NAME}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[verif-exam] écrit {pred_path} + {runs_dir / (RUN_NAME + '_metrics.json')}")
    print(f"[verif-exam] {n_ok} copies, {n} items jugés")
    print(
        f"[verif-exam] accord exact = {metrics['accord_exact']} | "
        f"kappa exact = {metrics['kappa_exact']}"
    )
    print(
        f"[verif-exam] accord binaire = {metrics['accord_binaire']} | "
        f"kappa binaire = {metrics['kappa_binaire']}"
    )
    if args.export_website is not None:
        chemin = exporter_site(metrics, args.export_website)
        print(f"[verif-exam] agrégat site écrit : {chemin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
