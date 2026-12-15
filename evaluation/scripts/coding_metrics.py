"""Métriques de codage (codes modèle vs codes experts) — dictée 2015.

Complète ``comparaison_metrics.py`` (fidélité de transcription) : ici on
compare les **codes produits** par le pipeline (runs en mode de codage
``correction`` — ``alignment``/``llm``/``hybrid`` sont aussi joignables) aux
**codes experts** du CSV de correction, avec la grille de la dictée comme
repère d'items.

Métriques (conventions du site public InseeFrLab/evaluation_dictee) :

- accord brut, kappa de Cohen (matrice de confusion), F1 pondéré ;
- rappel des erreurs, précision, sur-correction (1 − rappel), sur-détection
  (lecture binaire : erreur ⟺ code ≠ ``1``) ;
- ECE (B = 10) et courbe de renvoi humain (confiance par item) ;
- CER/WER (strict / normalisé) du **texte corrigé** par rapport au texte
  attendu de la grille (micro-moyenne : le corpus est traité comme un seul
  texte, une copie longue pèse plus).

Intervalles de confiance (règles du site public) :

- **Wilson + design effect de Kish** pour les proportions — un design effect
  par indicatrice (accord, rappel, précision, sur-correction, sur-détection) ;
- **bootstrap par grappes** (1 000 tirages, graine 42, centiles 2,5/97,5)
  pour le kappa ;
- **Wilson simple** (deff = 1) pour la prévalence par item (une observation
  par copie, observations indépendantes).

Garde-fous d'égalité de périmètre (mêmes que ``comparaison_metrics``) :

1. **Échantillon commun** — l'intersection des copies de tous les runs ; un
   run sur plus de copies cohabite sans biais (agrégat complet sous
   ``<run>@corpus``) ;
2. **Items inévaluables exclus** — code expert ``i`` (illisible) ou vide :
   l'expert n'a pas rendu de jugement, l'item est écarté de tous les runs.

Usage (depuis ``evaluation/``) :

    uv run python scripts/coding_metrics.py --base /chemin/dossier_travail \\
        --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv
    # → <base>/results/

    # export des agrégats pour le site (métriques seules, aucune donnée d'élève)
    uv run python scripts/coding_metrics.py --base <…> --experts <…> \\
        --out ../website/data

Le dossier ``--base`` contient ``runs/`` (les ``<run>_predictions.jsonl`` du
runner) ; le CSV experts est donné par ``--experts`` (local ou S3) et la
grille par ``--grille`` (défaut ``configs/grille_dictee_2015.json``).

Sorties :

- ``coding_metrics.json`` — agrégats par run avec IC 95 % ;
- ``coding_metrics.csv``  — idem, format table ;
- ``per_item.csv``        — une ligne par (run, item) : prévalences (IC
  Wilson simple), accord, kappa, sur-correction/sur-détection, biais net
  (+ IC sur la différence appariée), confiance moyenne ;
- ``per_copy_coding.csv`` — une ligne par (run, copie) : effectifs d'erreurs
  totaux et par classe (code 9 / code 0), confusion binaire VP/FN/FP/VN,
  accord, CER/WER du texte corrigé ;
- ``referral_curve.csv``  — courbe de renvoi humain par run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from evaluation_dictee.coding_metrics import (
    design_effect,
    ece,
    est_erreur,
    est_evaluable,
    kappa_bootstrap_grappes,
    local_code_to_expert,
    referral_curve,
    scoring,
    simplify_expert_code,
    wilson_interval,
)
from evaluation_dictee.data import load_expert_codes
from evaluation_dictee.metrics import error_rate, norm_strict, norm_tolerant, word_error_rate
from evaluation_dictee.models import normalize_grid

#: Paramètres du bootstrap (fixés : des IC comparables exigent le même protocole).
N_BOOT = 1000
SEED = 42
CI = 95

#: Clés des métriques de codage (ordre des sorties).
METRIC_KEYS = (
    "accord_brut",
    "kappa",
    "rappel",
    "precision",
    "sur_correction",
    "sur_detection",
    "f1_pondere",
    "ece",
    "cer_corrige_strict",
    "cer_corrige_norm",
    "wer_corrige_strict",
    "wer_corrige_norm",
)

#: Seuils de la courbe de renvoi humain (0,0 à 1,0 par pas de 0,05).
SEUILS_RENVOI = [i / 20 for i in range(21)]


def r4(x: float | None) -> float | None:
    """Arrondi à 4 décimales ; NaN/None → None (affiché « — » par le site)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), 4)


def charger_runs(dossier: Path) -> dict[str, list[dict]]:
    """Charge les records de tous les ``<run>_predictions.jsonl`` du dossier."""
    runs: dict[str, list[dict]] = {}
    for pred_path in sorted(dossier.glob("*_predictions.jsonl")):
        run = pred_path.name[: -len("_predictions.jsonl")]
        runs[run] = [
            json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line
        ]
    return runs


def _code_modele(coding: dict, item_id: str) -> tuple[str | None, float | None]:
    """(code, confiance) d'un item dans la sortie d'un run, en convention experts.

    ``None`` si le run ne produit pas de codes par item ou si l'item n'y figure
    pas. La convention de sortie est portée par le record : ``correction``
    codifie déjà en convention experts (``convention: "expert"``), les autres
    modes utilisent la convention locale (0 = correct, 1 = omission).
    """
    if coding.get("kind") != "items":
        return None, None
    convention = coding.get("convention", "local")
    for c in coding.get("codes", []):
        if c.get("id") == item_id:
            code = str(c.get("code", "")).strip()
            if not code:
                return None, c.get("confidence")
            if convention == "expert":
                return simplify_expert_code(code), c.get("confidence")
            return local_code_to_expert(code), c.get("confidence")
    return None, None


def lignes_item(
    records: list[dict],
    experts: dict[str, dict[str, str]],
    items: list[dict],
    common_ids: set[str] | None,
) -> tuple[list[dict], int, int]:
    """Lignes par item d'un run (jointure codes modèle × codes experts).

    Args:
        records: records du run (``<run>_predictions.jsonl``).
        experts: ``copy_id -> {item_id: code expert}`` (codes bruts).
        items: items de la grille, dans l'ordre de la dictée (``_position``).
        common_ids: copies retenues (None = toutes les copies du run).

    Returns:
        ``(lignes, n_illisible, n_manquants)`` : une ligne par (copie, item
        évalué) et compteurs des items écartés (expert illisible/vide ; code
        modèle manquant).
    """
    lignes: list[dict] = []
    n_illisible = 0
    n_manquants = 0
    for rec in records:
        copy_id = rec["id"]
        if common_ids is not None and copy_id not in common_ids:
            continue
        exp = experts.get(copy_id)
        if not exp:
            print(f"[codage] codes experts absents pour {copy_id} — copie ignorée", file=sys.stderr)
            continue
        coding = rec.get("coding", {})
        for it in items:
            item_id = it["id"]
            code_exp = exp.get(item_id, "")
            if not est_evaluable(code_exp):
                n_illisible += 1
                continue
            y_pred, conf = _code_modele(coding, item_id)
            if y_pred is None:
                n_manquants += 1
                continue
            lignes.append(
                {
                    "id": copy_id,
                    "item_id": item_id,
                    "position": it.get("_position", 0),
                    "attendu": it.get("mot", ""),
                    "y_true": simplify_expert_code(code_exp),
                    "y_pred": y_pred,
                    "confidence": conf,
                }
            )
    return lignes, n_illisible, n_manquants


def lignes_copie(
    records: list[dict],
    experts: dict[str, dict[str, str]],
    items: list[dict],
    reference_text: str,
    common_ids: set[str] | None,
) -> list[dict]:
    """Lignes par copie d'un run : effectifs d'erreurs + texte corrigé.

    Le CER/WER du texte corrigé compare la dictée reconstruite par le run
    (``coding.texte_corrige``) au texte attendu de la grille — strict (NFC,
    espaces) et normalisé (minuscules, sans accents/ponctuation).

    Les effectifs d'erreurs sont décomposés par classe (``n_err9`` = code 9
    orthographe/grammaire, ``n_absent`` = code 0 mot absent) et la confusion
    binaire par copie (``n_vp``/``n_fn``/``n_fp``/``n_vn``) est conservée :
    c'est ce qui alimente les distributions par type d'erreur et les métriques
    d'accord selon la difficulté de la copie (page « Codage »).
    """
    lignes: list[dict] = []
    for rec in records:
        copy_id = rec["id"]
        if common_ids is not None and copy_id not in common_ids:
            continue
        exp = experts.get(copy_id)
        if not exp:
            continue
        coding = rec.get("coding", {})
        if coding.get("kind") != "items":
            continue

        n_exp = n_exp_9 = n_exp_0 = 0
        n_items = 0
        n_accord = n_vp = n_fn = n_fp = n_vn = 0
        n_mod = n_mod_9 = n_mod_0 = 0
        for it in items:
            code_exp = exp.get(it["id"], "")
            if not est_evaluable(code_exp):
                continue
            y_true = simplify_expert_code(code_exp)
            n_exp += int(est_erreur(y_true))
            n_exp_9 += int(y_true == "9")
            n_exp_0 += int(y_true == "0")
            y_pred, _ = _code_modele(coding, it["id"])
            if y_pred is None:
                continue
            n_items += 1
            n_accord += int(y_true == y_pred)
            e_exp, e_mod = est_erreur(y_true), est_erreur(y_pred)
            n_vp += int(e_exp and e_mod)
            n_fn += int(e_exp and not e_mod)
            n_fp += int(not e_exp and e_mod)
            n_vn += int(not e_exp and not e_mod)
            n_mod += int(e_mod)
            n_mod_9 += int(y_pred == "9")
            n_mod_0 += int(y_pred == "0")

        texte = str(coding.get("texte_corrige") or "")
        cer_s = error_rate(norm_strict(reference_text), norm_strict(texte)) if texte else None
        lignes.append(
            {
                "id": copy_id,
                "n_items": n_items,
                "n_err_expert": n_exp,
                "n_err9_expert": n_exp_9,
                "n_absent_expert": n_exp_0,
                "n_err_model": n_mod,
                "n_err9_model": n_mod_9,
                "n_absent_model": n_mod_0,
                "n_accord": n_accord,
                "n_vp": n_vp,
                "n_fn": n_fn,
                "n_fp": n_fp,
                "n_vn": n_vn,
                "accord": (n_accord / n_items) if n_items else None,
                "cer_corrige_strict": cer_s,
                "cer_corrige_norm": (
                    error_rate(norm_tolerant(reference_text), norm_tolerant(texte))
                    if texte
                    else None
                ),
                "wer_corrige_strict": (
                    word_error_rate(norm_strict(reference_text), norm_strict(texte))
                    if texte
                    else None
                ),
                "wer_corrige_norm": (
                    word_error_rate(norm_tolerant(reference_text), norm_tolerant(texte))
                    if texte
                    else None
                ),
                "_texte": texte,
            }
        )
    return lignes


def micro_texte(lignes_cop: list[dict]) -> dict:
    """CER/WER micro-moyennes du texte corrigé (corpus = un seul texte).

    Agrégation en micro : la distance totale divisée par la longueur totale de
    la référence — une copie longue pèse plus qu'une copie courte (convention
    du site public pour les métriques de texte).

    Args:
        lignes_cop: lignes de :func:`lignes_copie` (``_ref`` et ``_texte``
            renseignés par l'appelant).
    """
    out: dict = {}
    for cle, norm_fn, par_mots in (
        ("cer_corrige_strict", norm_strict, False),
        ("cer_corrige_norm", norm_tolerant, False),
        ("wer_corrige_strict", norm_strict, True),
        ("wer_corrige_norm", norm_tolerant, True),
    ):
        num = 0
        den = 0
        for lc in lignes_cop:
            texte = lc.get("_texte") or ""
            if not texte:
                continue
            ref_n = norm_fn(lc["_ref"])
            hyp_n = norm_fn(texte)
            if par_mots:
                rw, hw = ref_n.split(), hyp_n.split()
                num += Levenshtein.distance(rw, hw)
                den += max(len(rw), 1)
            else:
                num += Levenshtein.distance(ref_n, hyp_n)
                den += max(len(ref_n), 1)
        out[cle] = {"mean": r4(num / den) if den else None}
    return out


def agrégats_run(lignes: list[dict], lignes_cop: list[dict]) -> dict:
    """Agrégats d'un run avec intervalles de confiance (règles du site public)."""
    y_true = [lc["y_true"] for lc in lignes]
    y_pred = [lc["y_pred"] for lc in lignes]
    clusters = [lc["id"] for lc in lignes]
    confs = [lc["confidence"] for lc in lignes]

    s = scoring(y_true, y_pred)
    out: dict = {
        "n_copies": len({c for c in clusters}),
        "n_items": s["n_items"],
        "confusion": {"labels": s["labels"], "matrice": s["confusion"]},
        "vp": s["vp"],
        "fn": s["fn"],
        "fp": s["fp"],
        "vn": s["vn"],
    }

    # Accord brut — Wilson + deff de l'indicatrice d'accord (tous les items).
    ind_accord = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred, strict=True)]
    deff_accord = design_effect(ind_accord, clusters)
    p, lo, hi = wilson_interval(sum(ind_accord), len(ind_accord), CI / 100, deff=deff_accord)
    out["accord_brut"] = {"mean": r4(p), "ci95": [r4(lo), r4(hi)], "deff": r4(deff_accord)}

    # Kappa — bootstrap par grappes (le deff d'une proportion le sur-corrigerait).
    k, klo, khi = kappa_bootstrap_grappes(y_true, y_pred, clusters, N_BOOT, CI / 100, SEED)
    out["kappa"] = {"mean": r4(k), "ci95": [r4(klo), r4(khi)]}

    # Rappel — Wilson + deff sur les items en erreur chez l'expert seulement.
    idx_exp_err = [i for i, t in enumerate(y_true) if est_erreur(t)]
    det = [1.0 if est_erreur(y_pred[i]) else 0.0 for i in idx_exp_err]
    if det:
        deff_rappel = design_effect(det, [clusters[i] for i in idx_exp_err])
        p, lo, hi = wilson_interval(sum(det), len(det), CI / 100, deff=deff_rappel)
        out["rappel"] = {"mean": r4(p), "ci95": [r4(lo), r4(hi)], "deff": r4(deff_rappel)}
        # Sur-correction = 1 − rappel (mêmes items, succès = fautes non détectées).
        sc, sclo, schi = wilson_interval(len(det) - sum(det), len(det), CI / 100, deff=deff_rappel)
        out["sur_correction"] = {
            "mean": r4(sc),
            "ci95": [r4(sclo), r4(schi)],
            "deff": r4(deff_rappel),
        }
    else:
        out["rappel"] = {"mean": None, "ci95": [None, None]}
        out["sur_correction"] = {"mean": None, "ci95": [None, None]}

    # Précision — Wilson + deff sur les items en erreur chez le modèle seulement.
    idx_mod_err = [i for i, p in enumerate(y_pred) if est_erreur(p)]
    prec = [1.0 if est_erreur(y_true[i]) else 0.0 for i in idx_mod_err]
    if prec:
        deff_prec = design_effect(prec, [clusters[i] for i in idx_mod_err])
        p, lo, hi = wilson_interval(sum(prec), len(prec), CI / 100, deff=deff_prec)
        out["precision"] = {"mean": r4(p), "ci95": [r4(lo), r4(hi)], "deff": r4(deff_prec)}
    else:
        out["precision"] = {"mean": None, "ci95": [None, None]}

    # Sur-détection — part des items corrects chez l'expert sanctionnés par le
    # modèle ; Wilson + deff de l'indicatrice « le modèle code une erreur »
    # restreinte aux items corrects chez l'expert.
    idx_exp_ok = [i for i, t in enumerate(y_true) if not est_erreur(t)]
    sd = [1.0 if est_erreur(y_pred[i]) else 0.0 for i in idx_exp_ok]
    if sd:
        deff_sd = design_effect(sd, [clusters[i] for i in idx_exp_ok])
        p, lo, hi = wilson_interval(sum(sd), len(sd), CI / 100, deff=deff_sd)
        out["sur_detection"] = {"mean": r4(p), "ci95": [r4(lo), r4(hi)], "deff": r4(deff_sd)}
    else:
        out["sur_detection"] = {"mean": None, "ci95": [None, None]}

    # F1 pondéré et ECE : valeur seule (pas d'IC dans la convention du site).
    out["f1_pondere"] = {"mean": r4(s["f1_pondere"])}
    out["ece"] = {"mean": r4(ece(y_true, y_pred, confs))}

    # CER/WER du texte corrigé — micro-moyenne (corpus = un seul texte).
    out.update(micro_texte(lignes_cop))
    return out


def agrégats_item(lignes: list[dict], items: list[dict]) -> list[dict]:
    """Agrégats par item (toutes copies confondues) — alimentent les figures."""
    sortie: list[dict] = []
    for it in items:
        item_id = it["id"]
        sel = [lc for lc in lignes if lc["item_id"] == item_id]
        if not sel:
            continue
        y_true = [lc["y_true"] for lc in sel]
        y_pred = [lc["y_pred"] for lc in sel]
        clusters = [lc["id"] for lc in sel]

        # Prévalence d'erreur chez l'expert — une observation par copie :
        # observations indépendantes, Wilson simple (deff = 1).
        n_err_exp = sum(1 for t in y_true if est_erreur(t))
        p, lo, hi = wilson_interval(n_err_exp, len(sel), CI / 100)

        n_err_mod = sum(1 for c in y_pred if est_erreur(c))
        pm, pm_lo, pm_hi = wilson_interval(n_err_mod, len(sel), CI / 100)
        ind_accord = [1.0 if t == c else 0.0 for t, c in zip(y_true, y_pred, strict=True)]
        deff = design_effect(ind_accord, clusters)
        pa, a_lo, a_hi = wilson_interval(sum(ind_accord), len(ind_accord), CI / 100, deff=deff)
        k, klo, khi = kappa_bootstrap_grappes(y_true, y_pred, clusters, N_BOOT, CI / 100, SEED)

        fautes = [i for i, t in enumerate(y_true) if est_erreur(t)]
        surc = sum(1 for i in fautes if not est_erreur(y_pred[i])) / len(fautes) if fautes else None
        corrects = [i for i, t in enumerate(y_true) if not est_erreur(t)]
        sdet = (
            sum(1 for i in corrects if est_erreur(y_pred[i])) / len(corrects) if corrects else None
        )
        # Biais net — IC normal sur la différence **appariée** par copie
        # (modèle et expert jugent les mêmes copies ; une observation par
        # copie, copies indépendantes ⇒ deff = 1, comme la prévalence).
        diffs = [
            int(est_erreur(c)) - int(est_erreur(t)) for t, c in zip(y_true, y_pred, strict=True)
        ]
        b_net = sum(diffs) / len(diffs)
        if len(diffs) > 1:
            variance = sum((d - b_net) ** 2 for d in diffs) / (len(diffs) - 1)
            sem = math.sqrt(variance / len(diffs))
        else:
            sem = 0.0
        confs = [lc["confidence"] for lc in sel if lc["confidence"] is not None]
        sortie.append(
            {
                "item_id": item_id,
                "position": it.get("_position", 0),
                "attendu": it.get("mot", ""),
                "n": len(sel),
                "prev_expert": r4(p),
                "prev_expert_bas": r4(lo),
                "prev_expert_haut": r4(hi),
                "prev_modele": r4(pm),
                "prev_modele_bas": r4(pm_lo),
                "prev_modele_haut": r4(pm_hi),
                "accord": r4(pa),
                "accord_bas": r4(a_lo),
                "accord_haut": r4(a_hi),
                "kappa": r4(k),
                "kappa_bas": r4(klo),
                "kappa_haut": r4(khi),
                "sur_correction": r4(surc),
                "sur_detection": r4(sdet),
                "biais_net": r4(b_net),
                "biais_net_bas": r4(b_net - 1.96 * sem),
                "biais_net_haut": r4(b_net + 1.96 * sem),
                "conf_moyenne": r4(sum(confs) / len(confs)) if confs else None,
            }
        )
    return sortie


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée : agrège tous les runs de ``<base>/runs``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        required=True,
        type=Path,
        help="Dossier de travail contenant runs/ (ex. ~/htr_kraken_outputs).",
    )
    parser.add_argument(
        "--experts",
        required=True,
        type=str,
        help="CSV de codes experts (local ou s3://… ; séparateur « ; »). "
        "str volontaire : Path('s3://…') réduirait le double slash et "
        "casserait la détection S3.",
    )
    parser.add_argument(
        "--grille",
        type=Path,
        default=None,
        help="Grille JSON (défaut : configs/grille_dictee_2015.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Dossier de sortie (défaut : <base>/results ; site : ../website/data).",
    )
    args = parser.parse_args(argv)

    base: Path = args.base
    out = args.out if args.out is not None else base / "results"
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = base / "runs" if (base / "runs").is_dir() else base
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"ni {base}/runs/ ni {base} ne contient de runs")
    grille = args.grille or Path("configs/grille_dictee_2015.json")
    if not grille.is_file():
        raise FileNotFoundError(f"grille introuvable : {grille}")

    grid = normalize_grid(json.loads(grille.read_text(encoding="utf-8")))
    items = grid["items"]
    for i, it in enumerate(items, 1):
        it["_position"] = i
    reference_text = grid["reference_text"]

    experts = load_expert_codes(str(args.experts))
    print(f"[codage] experts chargés : {len(experts)} copies")

    run_records = charger_runs(runs_dir)
    if not run_records:
        raise FileNotFoundError(f"aucun *_predictions.jsonl dans {runs_dir}")

    # Échantillon commun à tous les runs (copies ayant un codage par item).
    id_sets = {
        run: {r["id"] for r in recs if r.get("coding", {}).get("kind") == "items"}
        for run, recs in run_records.items()
    }
    id_sets = {run: s for run, s in id_sets.items() if s}
    if not id_sets:
        raise ValueError("aucun run ne produit de codes par item (coding.kind != 'items')")
    common_ids = set.intersection(*id_sets.values())
    print(
        f"[codage] échantillon commun : {len(common_ids)} copies "
        f"(runs : {', '.join(f'{r}={len(s)}' for r, s in id_sets.items())})"
    )

    summary: dict[str, dict] = {}
    item_rows: list[dict] = []
    copy_rows: list[dict] = []
    referral_rows: list[dict] = []

    for run, records in run_records.items():
        cibles = [(run, common_ids)]
        if len(id_sets[run]) > len(common_ids):
            cibles.append((f"{run}@corpus", None))
        for cible, ids in cibles:
            lignes, n_illisible, n_manquants = lignes_item(records, experts, items, ids)
            lignes_cop = lignes_copie(records, experts, items, reference_text, ids)
            for lc in lignes_cop:
                lc["_ref"] = reference_text
            if not lignes:
                continue
            agg = agrégats_run(lignes, lignes_cop)
            agg["n_illisible"] = n_illisible
            agg["n_manquants"] = n_manquants
            summary[cible] = agg
            print(
                f"[codage] {cible}: {agg['n_copies']} copies, "
                f"accord = {agg['accord_brut']['mean']}, kappa = {agg['kappa']['mean']}"
            )
            for ligne in agrégats_item(lignes, items):
                item_rows.append({"run": cible, **ligne})
            for ligne in lignes_cop:
                row = dict(ligne)
                row.pop("_texte", None)
                row.pop("_ref", None)
                copy_rows.append({"run": cible, **row})
            for point in referral_curve(
                [lc["y_true"] for lc in lignes],
                [lc["y_pred"] for lc in lignes],
                [lc["confidence"] for lc in lignes],
                SEUILS_RENVOI,
            ):
                referral_rows.append({"run": cible, **point})

    (out / "coding_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(out / "coding_metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "n_copies",
                "n_items",
                "n_illisible",
                "n_manquants",
                *METRIC_KEYS,
                "vp",
                "fn",
                "fp",
                "vn",
            ]
        )
        for run, agg in summary.items():
            writer.writerow(
                [
                    run,
                    agg["n_copies"],
                    agg["n_items"],
                    agg["n_illisible"],
                    agg["n_manquants"],
                    *[agg[k]["mean"] for k in METRIC_KEYS],
                    agg["vp"],
                    agg["fn"],
                    agg["fp"],
                    agg["vn"],
                ]
            )
    with open(out / "per_item.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "item_id",
                "position",
                "attendu",
                "n",
                "prev_expert",
                "prev_expert_bas",
                "prev_expert_haut",
                "prev_modele",
                "prev_modele_bas",
                "prev_modele_haut",
                "accord",
                "accord_bas",
                "accord_haut",
                "kappa",
                "kappa_bas",
                "kappa_haut",
                "sur_correction",
                "sur_detection",
                "biais_net",
                "biais_net_bas",
                "biais_net_haut",
                "conf_moyenne",
            ],
        )
        writer.writeheader()
        for row in item_rows:
            writer.writerow(row)
    with open(out / "per_copy_coding.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "id",
                "n_items",
                "n_err_expert",
                "n_err9_expert",
                "n_absent_expert",
                "n_err_model",
                "n_err9_model",
                "n_absent_model",
                "n_accord",
                "n_vp",
                "n_fn",
                "n_fp",
                "n_vn",
                "accord",
                "cer_corrige_strict",
                "cer_corrige_norm",
                "wer_corrige_strict",
                "wer_corrige_norm",
            ],
        )
        writer.writeheader()
        for row in copy_rows:
            writer.writerow(row)
    with open(out / "referral_curve.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["run", "seuil", "taux_renvoye", "erreur_residuelle", "n_auto"]
        )
        writer.writeheader()
        for row in referral_rows:
            writer.writerow(row)

    print(
        f"[codage] écrits : {out}/coding_metrics.json, coding_metrics.csv, "
        f"per_item.csv, per_copy_coding.csv, referral_curve.csv"
    )


if __name__ == "__main__":
    main()
