"""Évaluation d'un TrOCR (de base ou fine-tuné) sur des paires ligne/texte.

Deux usages :

1. **Baseline** : mesurer le modèle de départ sur le jeu de test **avant**
   de toucher à quoi que ce soit (``--base`` sans ``--run-dir``).
2. **Post fine-tuning** : mesurer le modèle entraîné (``--run-dir`` vers le
   dossier produit par ``trocr.train`` ; un adaptateur LoRA est fusionné).

Règle du projet (voir ``finetune/README.md``) : les configurations de
génération des modèles fine-tunés publiés sur Hugging Face portent
``no_repeat_ngram_size=3`` / ``length_penalty=2.0`` / ``max_length=64`` ; un
``no_repeat_ngram_size`` de 3 peut **fausser** des lignes de dictée (répétions
légitimes interdites). On fixe donc explicitement :

- ``no_repeat_ngram_size=0`` (désactivé) ;
- ``length_penalty=1.0`` (neutre) ;
- ``max_new_tokens=64`` (longueur max de séquence).

Le ``generation_config`` du modèle chargé est affiché **avant** génération
pour vérifier qu'aucun réglage hérité n'est surprenant.

Métriques produites : CER/WER strict et tolérant (moyennes des lignes),
CER par élève + intervalle de confiance par **bootstrap des élèves** (pas des
lignes), fidélité aux fautes (si une référence corrigée est fournie) et les
20 pires lignes (pour analyse manuelle, en local).

Usage :
    uv run python -m evaluation_dictee.finetune.trocr.eval \
        --base trocr-large-fr --pairs <test> \
        [--run-dir <checkpoint>] [--corrected corrected.jsonl] \
        [--num-beams 1] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ... import metrics, registry
from ..fidelity import fidelity_metrics, per_student_bootstrap
from ..pairs import load_pairs
from .dataset import resize_line
from .train import setup_special_tokens

#: Réglages de génération imposés par le projet (voir docstring du module).
GEN_OVERRIDES: dict = dict(no_repeat_ngram_size=0, length_penalty=1.0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--base", required=True, help="nom de registre du modèle de base (ex. trocr-large-fr)"
    )
    p.add_argument(
        "--pairs", required=True, help="dossier de paires à évaluer (save_pairs), ex. le test figé"
    )
    p.add_argument(
        "--run-dir",
        default=None,
        help="checkpoint (full ou LoRA) produit par trocr.train ; "
        "omis = évaluation du modèle de base (baseline)",
    )
    p.add_argument(
        "--corrected",
        default=None,
        help="JSONL {image, text_correct} : référence corrigée "
        "(Scoledit normalisé) pour la fidélité aux fautes",
    )
    p.add_argument(
        "--num-beams", type=int, default=1, help="1 = greedy ; 4 = beam search (comparer les deux)"
    )
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--max-width", type=int, default=800)
    p.add_argument("--device", default="auto")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="fichier JSON de sortie (défaut : affichage seul)")
    return p


def load_model(base_registry: str, run_dir: str | None, device: str):
    """Charge le modèle + processeur à évaluer (de base ou fine-tuné).

    Args:
        base_registry: nom de registre du modèle de base.
        run_dir: checkpoint produit par ``trocr.train`` (None = modèle de base).
        device: ``cuda`` ou ``cpu``.

    Returns:
        Tuple ``(processor, model)`` prêt à générer, avec les jetons spéciaux
        du décodeur fixés comme à l'entraînement.

    Raises:
        FileNotFoundError: si ``run_dir`` est fournie mais introuvable.
    """
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    spec = registry.get_model(base_registry)

    if run_dir is None:
        processor = TrOCRProcessor.from_pretrained(spec.hf_id)
        model = VisionEncoderDecoderModel.from_pretrained(spec.hf_id)
    else:
        run = Path(run_dir).expanduser()
        if not run.exists():
            raise FileNotFoundError(f"checkpoint introuvable : {run}")
        # Le processeur est sauvegardé avec le run ; repli sur le base sinon.
        processor = (
            TrOCRProcessor.from_pretrained(str(run))
            if (run / "preprocessor_config.json").exists()
            else TrOCRProcessor.from_pretrained(spec.hf_id)
        )
        # Un adaptateur LoRA est chargé puis fusionné : le modèle évalué est
        # un TrOCR standard, sans dépendance peft au moment de générer.
        is_lora = (run / "adapter_config.json").exists()
        model = VisionEncoderDecoderModel.from_pretrained(spec.hf_id)
        if is_lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(run))
            model = model.merge_and_unload()
    model = model.to(device).eval()
    model = setup_special_tokens(model, processor)
    return processor, model


def _generate_batch(model, processor, images, num_beams: int, max_new_tokens: int) -> list[str]:
    """Génère un lot de lignes (réglages du projet, pas ceux hérités)."""
    import torch

    pv = processor(images=images, return_tensors="pt").pixel_values
    pv = pv.to(model.device)
    with torch.no_grad():
        ids = model.generate(
            pv,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            **GEN_OVERRIDES,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)


def _safe_generation_config(model) -> dict:
    """Résumé du ``generation_config`` du modèle (pour la trace du run).

    Facultatif : une absence d'attribut ne doit jamais bloquer l'évaluation.
    """
    try:
        gc = model.generation_config
        return {
            "no_repeat_ngram_size": getattr(gc, "no_repeat_ngram_size", None),
            "length_penalty": getattr(gc, "length_penalty", None),
            "max_length": getattr(gc, "max_length", None),
            "num_beams": getattr(gc, "num_beams", None),
        }
    except (AttributeError, ValueError):
        return {}


def evaluate(
    processor,
    model,
    pairs_dir: str,
    num_beams: int = 1,
    max_new_tokens: int = 64,
    batch_size: int = 16,
    height: int = 48,
    max_width: int = 800,
    corrected: dict[str, str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Évalue un modèle sur des paires et agrège les métriques.

    Args:
        processor: ``TrOCRProcessor``.
        model: modèle prêt à générer (sur son device).
        pairs_dir: dossier de paires (``save_pairs``).
        num_beams: 1 (greedy) ou 4 (beam search) — comparer les deux sur la
            fidélité (hypothèse à tester, pas un résultat établi).
        max_new_tokens: longueur max de génération (64 par défaut).
        batch_size: lot de lignes par génération.
        height, max_width: redimensionnement des lignes (comme à l'entraînement).
        corrected: ``{clé_d_image: texte_corrigé}`` pour la fidélité
            (None = désactivée) ; la clé est le champ ``image`` ou ``page_id``
            du manifest.
        n_boot, seed: bootstrap par élève (IC sur la moyenne CER).

    Returns:
        Dictionnaire de métriques (voir docstring du module).
    """
    pairs = list(load_pairs(pairs_dir))
    images = [resize_line(im, height, max_width) for im, _t, _c, _m in pairs]

    hyps: list[str] = []
    for i in range(0, len(images), batch_size):
        hyps += _generate_batch(
            model, processor, images[i : i + batch_size], num_beams, max_new_tokens
        )

    per_line: list[dict] = []
    for (_im, text, _cer, meta), hyp in zip(pairs, hyps, strict=True):
        ref_s, hyp_s = metrics.norm_strict(text), metrics.norm_strict(hyp)
        ref_t, hyp_t = metrics.norm_tolerant(text), metrics.norm_tolerant(hyp)
        per_line.append(
            {
                "ref": text,
                "hyp": hyp,
                "cer_strict": metrics.error_rate(ref_s, hyp_s),
                "cer_tolerant": metrics.error_rate(ref_t, hyp_t),
                "wer_strict": metrics.error_rate(" ".join(ref_s.split()), " ".join(hyp_s.split())),
                "student": meta.get("student"),
                "page_id": meta.get("page_id"),
                "fidelity": None,
            }
        )

    # Fidélité aux fautes (si référence corrigée fournie).
    if corrected:
        for (_im, text, _cer, meta), rec in zip(pairs, per_line, strict=True):
            key = meta.get("image") or meta.get("page_id")
            corr = corrected.get(str(key)) if key is not None else None
            if corr:
                rec["fidelity"] = fidelity_metrics(text, corr, rec["hyp"])

    # CER moyen par élève, puis bootstrap des **élèves** (pas des lignes).
    cer_by_student: dict[str, list[float]] = {}
    for rec in per_line:
        s = rec["student"]
        if s:
            cer_by_student.setdefault(s, []).append(rec["cer_strict"])
    student_cers = {s: sum(v) / len(v) for s, v in cer_by_student.items()}
    ci = per_student_bootstrap(student_cers, n_boot=n_boot, seed=seed)

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in per_line if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    out: dict = {
        "n_lines": len(per_line),
        "cer_strict": _mean("cer_strict"),
        "cer_tolerant": _mean("cer_tolerant"),
        "wer_strict": _mean("wer_strict"),
        "cer_strict_per_student": {
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "n_students": ci["n_students"],
        },
        "num_beams": num_beams,
        "generation": {
            "max_new_tokens": max_new_tokens,
            **GEN_OVERRIDES,
            "model_generation_config": _safe_generation_config(model),
        },
    }

    if corrected:
        fid = [r["fidelity"] for r in per_line if r["fidelity"]]
        n_faults = sum(f["n_faults"] for f in fid)
        preserved = sum(f["faults_preserved"] for f in fid)
        false_corr = sum(f["false_corrections"] for f in fid)
        out["fidelity"] = {
            "n_faults": n_faults,
            "faults_preserved": preserved,
            "false_corrections": false_corr,
            "preservation_rate": preserved / n_faults if n_faults else None,
            "false_correction_rate": false_corr / n_faults if n_faults else None,
        }

    worst = sorted(per_line, key=lambda r: r["cer_strict"], reverse=True)[:20]
    out["worst_lines"] = [
        {
            "ref": w["ref"],
            "hyp": w["hyp"],
            "cer_strict": round(w["cer_strict"], 4),
            "student": w["student"],
            "page_id": w["page_id"],
        }
        for w in worst
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    corrected: dict[str, str] | None = None
    if args.corrected:
        with open(args.corrected, encoding="utf-8") as f:
            corrected = {
                rec["image"]: rec["text_correct"] for line in f if (rec := json.loads(line))
            }

    processor, model = load_model(args.base, args.run_dir, device)

    # Règle du projet : afficher le generation_config AVANT de générer.
    print("[trocr.eval] generation_config du modèle chargé :", _safe_generation_config(model))
    print(f"[trocr.eval] overrides du projet : {GEN_OVERRIDES}")

    result = evaluate(
        processor,
        model,
        args.pairs,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        height=args.height,
        max_width=args.max_width,
        corrected=corrected,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    summary = {k: v for k, v in result.items() if k != "worst_lines"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[trocr.eval] métriques + 20 pires lignes -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
