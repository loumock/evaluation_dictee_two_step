"""Métriques de la comparaison segmenteurs × transcribeurs (dictée 2015).

Compare les transcriptions de chaque run (``<base>/runs/<run>_predictions.jsonl``)
à la référence par vote (``<base>/ref/<id>.txt``) avec les fonctions du
paquet (``evaluation_dictee.metrics``) :

- CER/WER strict (NFC, apostrophes typographiques, espaces)
- CER/WER tolérant (+ minuscules, sans accents/ponctuation) — le WER est un
  vrai WER (distance de Levenshtein au niveau du mot), car la primitive
  ``error_rate`` du projet est au niveau caractère
- Décomposition SDI (taux de substitution / suppression / insertion)
- Taux de longueur (hypothèse / référence)
- Temps de pipeline (t_seg, t_htr, t_total) et nombre de lignes détectées

Deux gardes-fous d'égalité de périmètre :

1. **Alignement d'en-tête** — la référence ne contient pas l'en-tête de la
   copie ; l'hypothèse est alignée avant comparaison (``strip_header``).
2. **Références quasi vides exclues** — quelques copies ont une référence
   de 1–8 caractères (l'ensemble de VLM n'a pas pu les lire) ; contre elles
   le CER diverge, elles sont exclues de tous les runs (traitement identique).

L'échantillon comparé est l'**intersection des copies** de tous les runs :
un run sur tout le corpus cohabite sans biais avec des runs de 40 copies
(son agrégat sur le corpus complet est en plus rapporté sous
``<run>@corpus``).

Agrégation : moyenne par run + IC 95 % par bootstrap (1 000 itérations,
graine 42, tirage des copies — les copies sont l'unité d'indépendance).

Usage (depuis ``evaluation/``) :

    uv run python scripts/comparaison_metrics.py --base /chemin/dossier_travail
    # → <base>/results/{metrics.json, metrics.csv, per_copy.csv}

    # export des agrégats pour le site (métriques seules, aucune donnée d'élève)
    uv run python scripts/comparaison_metrics.py --base <…> --out ../website/data

Sorties :

- ``metrics.json`` — agrégats par run avec IC 95 % ;
- ``metrics.csv``  — idem, format table ;
- ``per_copy.csv`` — une ligne par (run, copie) : métriques, lignes, temps.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation_dictee.metrics import error_rate, norm_strict, norm_tolerant, sdi_counts

#: Paramètres du bootstrap (fixés : des IC comparables exigent le même protocole).
N_BOOT = 1000
SEED = 42
CI = 95
#: Longueur minimale (normalisation stricte) d'une référence exploitable.
#: Les références plus courtes sont exclues de tous les runs.
MIN_REF_LEN = 100

#: Clés des métriques de transcription (ordre des sorties).
METRIC_KEYS = (
    "cer_strict",
    "wer_strict",
    "cer_tolerant",
    "wer_tolerant",
    "sub_rate",
    "del_rate",
    "ins_rate",
    "len_ratio",
)
TIMING_KEYS = ("t_seg", "t_htr", "t_total")


def strip_header(hypothesis: str, reference: str) -> str:
    """Retire de l'hypothèse les lignes d'en-tête de la copie (avant la dictée).

    La référence vote_400 ne contient que le texte de la dictée (les VLM
    sautent l'en-tête de la feuille, ex. « Situation 9 »). Pour comparer à
    périmètre égal, on repère dans l'hypothèse la 1re ligne qui partage un
    mot significatif avec la référence (début de la dictée) et on supprime
    tout ce qui précède. Si aucune ligne ne chevauche (transcription très
    erronée), on ne retire rien.
    """
    ref_words = {w for w in norm_tolerant(reference).split() if len(w) > 2}
    if not ref_words:
        return hypothesis
    lines = hypothesis.splitlines()
    for i, line in enumerate(lines):
        if ref_words & set(norm_tolerant(line).split()):
            return "\n".join(lines[i:])
    return hypothesis


def word_error_rate(ref: str, hyp: str) -> float:
    """Vrai WER : distance de Levenshtein sur les suites de mots / nb mots réf.

    La primitive ``error_rate`` du projet est au niveau caractère ; appliquée
    à des chaînes déjà sans espaces vides, elle ne distingue pas CER de WER.
    Ici la distance est comptée entre séquences de mots (WER standard HTR).
    """
    rw, hw = ref.split(), hyp.split()
    if not rw:
        return 0.0
    prev = list(range(len(hw) + 1))
    for i, w in enumerate(rw, 1):
        cur = [i]
        for j, w2 in enumerate(hw, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (w != w2)))
        prev = cur
    return prev[-1] / len(rw)


def per_copy_metrics(transcription: str, reference: str) -> dict[str, float]:
    """Métriques d'une transcription contre la référence (normalisation projet).

    Args:
        transcription: texte produit par le run (lignes pré-dictée retirées).
        reference: transcription de référence (vote de 3 VLM).

    Returns:
        Dictionnaire des 8 métriques de transcription (cf. ``METRIC_KEYS``).
    """
    transcription = strip_header(transcription or "", reference)
    rs, hs = norm_strict(reference), norm_strict(transcription)
    rt, ht = norm_tolerant(reference), norm_tolerant(transcription)
    sub, dele, ins = sdi_counts(rs, hs)
    n = max(len(rs), 1)
    return {
        "cer_strict": error_rate(rs, hs),
        "wer_strict": word_error_rate(rs, hs),
        "cer_tolerant": error_rate(rt, ht),
        "wer_tolerant": word_error_rate(rt, ht),
        "sub_rate": sub / n,
        "del_rate": dele / n,
        "ins_rate": ins / n,
        "len_ratio": len(hs) / n,
    }


def bootstrap(values: list[float]) -> tuple[float, float, float]:
    """(moyenne, borne basse, borne haute) par bootstrap percentile."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        means[i] = rng.choice(v, size=len(v), replace=True).mean()
    lo, hi = np.percentile(means, [(100 - CI) / 2, (100 + CI) / 2])
    return float(v.mean()), float(lo), float(hi)


def lignes_copie(
    records: list[dict], ref: Path, common_ids: set[str] | None
) -> tuple[list[dict], Counter]:
    """Calcule les lignes par copie d'un run.

    Args:
        records: records du run (``<run>_predictions.jsonl``).
        ref: dossier des références (``<id>.txt``).
        common_ids: copies retenues (None = toutes les copies du run).

    Returns:
        ``(lignes, n_bad_refs)`` : lignes métriques par copie retenue et
        compteur des références quasi vides rencontrées.
    """
    lignes: list[dict] = []
    n_bad_refs: Counter = Counter()
    for rec in records:
        if common_ids is not None and rec["id"] not in common_ids:
            continue
        ref_path = ref / f"{rec['id']}.txt"
        if not ref_path.exists():
            print(f"[métriques] référence absente pour {rec['id']} — ignorée")
            continue
        texte = ref_path.read_text(encoding="utf-8")
        if len(norm_strict(texte)) < MIN_REF_LEN:
            n_bad_refs[rec["id"]] += 1
            continue
        ligne = per_copy_metrics(rec.get("transcription") or "", texte)
        ligne.update(
            {
                "id": rec["id"],
                "n_lines": rec.get("n_lines") or 0,
                "t_seg": rec.get("t_seg") or 0.0,
                "t_htr": rec.get("t_htr") or 0.0,
                "t_total": rec.get("t_total") or 0.0,
            }
        )
        lignes.append(ligne)
    return lignes, n_bad_refs


def agrégats(lignes: list[dict]) -> dict:
    """Agrège les lignes par copie : moyenne + IC 95 % par métrique."""
    agg: dict = {"n_copies": len(lignes)}
    for key in (*METRIC_KEYS, "n_lines", *TIMING_KEYS):
        mean, lo, hi = bootstrap([ligne[key] for ligne in lignes])
        agg[key] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return agg


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée : agrège tous les runs de ``<base>/runs``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        required=True,
        type=Path,
        help="Dossier de travail contenant runs/ et ref/ (ex. /tmp/opencode/dictee2015).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Dossier de sortie (défaut : <base>/results).",
    )
    args = parser.parse_args(argv)

    runs = args.base / "runs"
    ref = args.base / "ref"
    out = args.out if args.out is not None else args.base / "results"
    out.mkdir(parents=True, exist_ok=True)
    if not runs.is_dir() or not ref.is_dir():
        raise FileNotFoundError(f"--base doit contenir runs/ et ref/ : {runs} / {ref} introuvables")

    run_records: dict[str, list[dict]] = {}
    for pred_path in sorted(runs.glob("*_predictions.jsonl")):
        run = pred_path.name[: -len("_predictions.jsonl")]
        run_records[run] = [
            json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line
        ]
    if not run_records:
        raise FileNotFoundError(f"aucun *_predictions.jsonl dans {runs}")

    # Échantillon commun à tous les runs (un run peut contenir plus de copies
    # — ex. un run sur tout le corpus ; on aligne sur l'intersection).
    id_sets = {run: {r["id"] for r in recs} for run, recs in run_records.items()}
    common_ids = set.intersection(*id_sets.values())
    print(
        f"[métriques] échantillon commun : {len(common_ids)} copies "
        f"(runs : {', '.join(f'{r}={len(s)}' for r, s in id_sets.items())})"
    )

    summary: dict[str, dict] = {}
    per_copy_rows: list[dict] = []
    n_bad_refs: Counter = Counter()

    for run, records in run_records.items():
        lines, bad = lignes_copie(records, ref, common_ids)
        n_bad_refs.update(bad)
        if not lines:
            continue
        for ligne in lines:
            per_copy_rows.append({"run": run, **ligne})
        summary[run] = agrégats(lines)
        print(
            f"[métriques] {run}: {len(lines)} copies, "
            f"CER strict = {summary[run]['cer_strict']['mean']:.4f}"
        )

        # Bonus : si ce run contient plus de copies que l'échantillon commun
        # (ex. run sur tout le corpus), ses agrégats sur le corpus complet.
        if len(records) > len(common_ids):
            lines_full, _ = lignes_copie(records, ref, None)
            if lines_full:
                summary[f"{run}@corpus"] = agrégats(lines_full)
                print(
                    f"[métriques] {run}@corpus: {len(lines_full)} copies, "
                    f"CER strict = {summary[f'{run}@corpus']['cer_strict']['mean']:.4f}"
                )

    if n_bad_refs:
        ids = sorted(n_bad_refs)
        print(
            f"[métriques] {len(ids)} copie(s) avec référence vide/brève "
            f"(<{MIN_REF_LEN} car) exclues de tous les runs : {ids}"
        )

    (out / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(out / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "n_copies", *METRIC_KEYS, "n_lines", *TIMING_KEYS])
        for run, agg in summary.items():
            writer.writerow(
                [
                    run,
                    agg["n_copies"],
                    *[agg[k]["mean"] for k in METRIC_KEYS],
                    agg["n_lines"]["mean"],
                    *[agg[k]["mean"] for k in TIMING_KEYS],
                ]
            )
    with open(out / "per_copy.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "id", *METRIC_KEYS, "n_lines", *TIMING_KEYS])
        writer.writeheader()
        for row in per_copy_rows:
            writer.writerow(row)

    print(f"[métriques] écrits : {out}/metrics.json, metrics.csv, per_copy.csv")


if __name__ == "__main__":
    main()
