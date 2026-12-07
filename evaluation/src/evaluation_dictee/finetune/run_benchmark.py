"""Orchestration du fine-tuning : paires → split → entraînement → évaluation → archivage.

Met en œuvre l'ordre de travail du projet (voir ``finetune/README.md``) :

1. ``build-pairs`` : paires ligne/texte par **alignement** (le goulot) ;
2. ``split`` : découpage **par élève** — le jeu de test est **figé** et ne
   sera plus jamais réglé ;
3. ``baseline`` : mesurer le modèle de départ sur le test **avant** toute
   modification ;
4. ``trocr`` / ``kraken`` : entraînement avec **N graines**, évaluation sur le
   test, archivage d'un run (poids, config, commit Git, graine, métriques).

Règle : **une modification à la fois**, et au moins 3 graines pour distinguer
un vrai gain du hasard.

Usage (depuis ``evaluation/``) :
    uv run python -m evaluation_dictee.finetune.run_benchmark build-pairs \\
        --dataset scoledit-cm2 --segmenter kraken-blla --transcriber trocr-large-fr \\
        --max-cer 0.3 --out ~/htr_kraken_outputs/finetune/pairs
    uv run python -m evaluation_dictee.finetune.run_benchmark split \\
        --pairs ~/htr_kraken_outputs/finetune/pairs --out ~/htr_kraken_outputs/finetune/splits
    uv run python -m evaluation_dictee.finetune.run_benchmark baseline \\
        --base trocr-large-fr --test ~/htr_kraken_outputs/finetune/splits/test
    uv run python -m evaluation_dictee.finetune.run_benchmark trocr \\
        --base trocr-large-fr --mode lora \\
        --train ~/htr_kraken_outputs/finetune/splits/train \\
        --val ~/htr_kraken_outputs/finetune/splits/val \\
        --test ~/htr_kraken_outputs/finetune/splits/test \\
        --seeds 0 1 2 --out ~/htr_kraken_outputs/finetune
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import registry
from .archive import archive_run
from .pairs import build_training_pairs, save_pairs
from .splits import derive_student_id, student_split


def _resolve_device(device: str) -> str:
    """Résout ``auto`` en ``cuda`` ou ``cpu``.

    Args:
        device: ``auto``, ``cuda`` ou ``cpu``.

    Returns:
        Le device effectif.
    """
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------
# build-pairs
# ----------------------------------------------------------------------


def _build_pairs(args: argparse.Namespace) -> int:
    """Construit les paires ligne/texte par alignement sur tout le corpus.

    Args:
        args: arguments de la sous-commande ``build-pairs``.

    Returns:
        Code de retour (0 = succès).
    """
    from tqdm import tqdm

    from ..data import DataAccess
    from ..models.htr import TrOCRTranscriber
    from ..models.segment import KrakenSegmenter

    device = _resolve_device(args.device)
    seg_spec = registry.get_model(args.segmenter)
    segmenter = KrakenSegmenter(registry.segment_params(seg_spec, args.preset), device)
    htr_spec = registry.get_model(args.transcriber)
    transcriber = TrOCRTranscriber(htr_spec.hf_id, device, htr_spec.params)

    da = DataAccess(args.dataset, args.scans, args.annotations)
    pages = da.list_pairs()
    pages = da.select(pages, args.limit, seed=args.seed)
    print(f"[build-pairs] {len(pages)} pages, seuil CER = {args.max_cer}")

    pairs = []
    for page in tqdm(pages):
        pairs += build_training_pairs(page, da, segmenter, transcriber, max_cer=args.max_cer)
    if not pairs:
        print(
            "[build-pairs] avertissement : aucune paire sous le seuil — le "
            "découpage est peut-être le goulot, ou le seuil est trop bas."
        )

    manifest = save_pairs(pairs, args.out)
    n_students = len({meta.get("student") for _im, _t, _c, meta in pairs})
    print(f"[build-pairs] {len(pairs)} paires, {n_students} élèves -> {manifest}")
    return 0


# ----------------------------------------------------------------------
# split
# ----------------------------------------------------------------------


def _split(args: argparse.Namespace) -> int:
    """Découpe les paires en train/val/test **par élève** et fige le test.

    Args:
        args: arguments de la sous-commande ``split``.

    Returns:
        Code de retour (0 = succès).
    """
    from .pairs import load_pairs

    pairs_dir = Path(args.pairs).expanduser()
    out = Path(args.out).expanduser()

    # Un élève = une unité de découpage ; les deux faces a/b d'une copie
    # doivent rester du même côté (derive_student_id est le point d'adaptation
    # si le format réel du corpus diffère).
    records = list(load_pairs(pairs_dir))
    students = sorted(
        {(m.get("student") or derive_student_id(m.get("page_id", ""))) for _i, _t, _c, m in records}
    )
    if not students:
        raise ValueError(f"aucune paire dans {pairs_dir}")

    buckets = student_split(
        students, test_frac=args.test_frac, val_frac=args.val_frac, seed=args.seed
    )
    bucket_of = {s: b for b, ss in buckets.items() for s in ss}

    # Réécriture propre via save_pairs (images + manifest) dans un dossier par split.
    for bucket in ("train", "val", "test"):
        chunk = [
            (im, text, cer, meta)
            for im, text, cer, meta in records
            if bucket_of[meta.get("student") or derive_student_id(meta.get("page_id", ""))]
            == bucket
        ]
        save_pairs(chunk, out / bucket)

    (out / "splits.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "test_frac": args.test_frac,
                "val_frac": args.val_frac,
                "students": {b: sorted(s) for b, s in buckets.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[split] " + ", ".join(f"{b}={len(buckets[b])} élèves" for b in ("train", "val", "test")))
    print(f"[split] jeu de test FIGÉ dans {out / 'test'} (splits.json) — ne rien régler dessus.")
    return 0


# ----------------------------------------------------------------------
# baseline
# ----------------------------------------------------------------------


def _baseline(args: argparse.Namespace) -> int:
    """Mesure le modèle de départ sur le test figé (avant toute modification).

    Args:
        args: arguments de la sous-commande ``baseline``.

    Returns:
        Code de retour (0 = succès).
    """
    from .trocr import eval as trocr_eval

    argv = [
        "--base",
        args.base,
        "--pairs",
        str(Path(args.test).expanduser()),
        "--num-beams",
        str(args.num_beams),
    ]
    if args.out:
        argv += ["--out", str(Path(args.out).expanduser())]
    return trocr_eval.main(argv)


# ----------------------------------------------------------------------
# trocr (N graines)
# ----------------------------------------------------------------------


def _trocr(args: argparse.Namespace) -> int:
    """Entraîne TrOCR (lora|full) sur N graines, évalue sur le test, archive.

    Args:
        args: arguments de la sous-commande ``trocr``.

    Returns:
        Code de retour (0 = succès, 1 = échec d'au moins une graine).
    """
    from .trocr import eval as trocr_eval
    from .trocr import train as trocr_train

    out = Path(args.out).expanduser()
    spec = registry.get_model(args.base)
    failed = False
    for seed in args.seeds:
        save_dir = out / "trocr"
        trocr_argv = [
            "--base",
            args.base,
            "--mode",
            args.mode,
            "--lr",
            str(args.lr),
            "--epochs",
            str(args.epochs),
            "--data",
            str(Path(args.train).expanduser()),
            "--val",
            str(Path(args.val).expanduser()),
            "--seed",
            str(seed),
            "--save-dir",
            str(save_dir),
        ]
        if trocr_train.main(trocr_argv) != 0:
            print(f"[trocr] graine {seed} : entraînement en échec")
            failed = True
            continue
        run_dir = save_dir / f"{spec.name}_{args.mode}_seed{seed}"

        eval_out = out / "eval" / f"trocr_{args.mode}_seed{seed}.json"
        eval_argv = [
            "--base",
            args.base,
            "--run-dir",
            str(run_dir),
            "--pairs",
            str(Path(args.test).expanduser()),
            "--num-beams",
            str(args.num_beams),
            "--out",
            str(eval_out),
        ]
        if trocr_eval.main(eval_argv) != 0:
            print(f"[trocr] graine {seed} : évaluation en échec")
            failed = True
            continue

        metrics = json.loads(eval_out.read_text(encoding="utf-8"))
        weights = [p for p in run_dir.iterdir() if p.suffix in (".safetensors", ".bin")]
        run_dir_out = archive_run(
            out / "runs",
            f"trocr_{args.mode}_seed{seed}",
            {"model": args.base, "mode": args.mode, "lr": args.lr, "epochs": args.epochs},
            metrics,
            seed=seed,
            weights=weights,
        )
        print(
            f"[trocr] graine {seed} : CER strict = {metrics.get('cer_strict')} "
            f"(IC élève {metrics['cer_strict_per_student']}) -> {run_dir_out}"
        )
    return 1 if failed else 0


# ----------------------------------------------------------------------
# kraken (N graines)
# ----------------------------------------------------------------------


def _kraken(args: argparse.Namespace) -> int:
    """Entraîne la reconnaissance Kraken sur N graines, évalue, archive.

    Args:
        args: arguments de la sous-commande ``kraken``.

    Returns:
        Code de retour (0 = succès, 1 = échec d'au moins une graine).
    """
    from .kraken import eval as kraken_eval
    from .kraken import train as kraken_train

    out = Path(args.out).expanduser()
    failed = False
    for seed in args.seeds:
        seed_out = out / "kraken" / f"seed{seed}"
        train_argv = [
            "--train",
            str(Path(args.train).expanduser()),
            "--val",
            str(Path(args.val).expanduser()),
            "--out",
            str(seed_out),
            "--seed",
            str(seed),
            "--epochs",
            str(args.epochs),
            "--min-epochs",
            str(args.min_epochs),
            "--batch-size",
            str(args.batch_size),
        ]
        if args.base:
            train_argv += ["--base", args.base, "--resize", args.resize]
        if args.lrate is not None:
            train_argv += ["--lrate", str(args.lrate)]
        if args.compile:
            train_argv += ["--compile"]
        if kraken_train.main(train_argv) != 0:
            print(f"[kraken] graine {seed} : entraînement en échec")
            failed = True
            continue
        weights = kraken_train.find_final_weights(seed_out / "checkpoints")
        if weights is None:
            print(f"[kraken] graine {seed} : poids finaux introuvables")
            failed = True
            continue

        eval_out = out / "eval" / f"kraken_seed{seed}.json"
        eval_argv = [
            "--model",
            str(weights),
            "--test",
            str(Path(args.test).expanduser()),
            "--out",
            str(eval_out),
        ]
        if kraken_eval.main(eval_argv) != 0:
            print(f"[kraken] graine {seed} : évaluation en échec")
            failed = True
            continue

        metrics = json.loads(eval_out.read_text(encoding="utf-8"))
        run_dir_out = archive_run(
            out / "runs",
            f"kraken_seed{seed}",
            {
                "base": args.base or "from-scratch",
                "resize": args.resize,
                "epochs": args.epochs,
                "lrate": args.lrate,
            },
            metrics,
            seed=seed,
            weights=[weights],
        )
        print(
            f"[kraken] graine {seed} : CER = {metrics.get('cer')}, "
            f"WER = {metrics.get('wer')} -> {run_dir_out}"
        )
    return 1 if failed else 0


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("build-pairs", help="paires ligne/texte par alignement")
    sp.add_argument("--dataset", required=True, choices=sorted(registry_names_datasets()))
    sp.add_argument("--segmenter", default="kraken-blla")
    sp.add_argument("--preset", default=None)
    sp.add_argument("--transcriber", default="trocr-large-fr")
    sp.add_argument(
        "--max-cer",
        type=float,
        default=0.30,
        help="seuil de CER pour retenir une paire (défaut 0.30)",
    )
    sp.add_argument("--scans", default=None)
    sp.add_argument("--annotations", default=None)
    sp.add_argument("--limit", type=int, default=0, help="0 = tout le corpus")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=_build_pairs)

    sp = sub.add_parser("split", help="découpage par élève (test figé)")
    sp.add_argument("--pairs", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--test-frac", type=float, default=0.2)
    sp.add_argument("--val-frac", type=float, default=0.1)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_split)

    sp = sub.add_parser("baseline", help="CER du modèle de départ sur le test")
    sp.add_argument("--base", required=True)
    sp.add_argument("--test", required=True)
    sp.add_argument("--num-beams", type=int, default=1)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_baseline)

    sp = sub.add_parser("trocr", help="fine-tuning TrOCR sur N graines")
    sp.add_argument("--base", required=True)
    sp.add_argument("--mode", choices=["lora", "full"], default="lora")
    sp.add_argument("--train", required=True)
    sp.add_argument("--val", required=True)
    sp.add_argument("--test", required=True)
    sp.add_argument("--lr", type=float, default=2e-5)
    sp.add_argument("--epochs", type=int, default=5)
    sp.add_argument("--num-beams", type=int, default=1)
    sp.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=_trocr)

    sp = sub.add_parser("kraken", help="fine-tuning Kraken sur N graines")
    sp.add_argument(
        "--base", default=None, help="poids de départ (.safetensors) ; omis = from scratch"
    )
    sp.add_argument("--resize", choices=["union", "new"], default="new")
    sp.add_argument("--train", required=True)
    sp.add_argument("--val", required=True)
    sp.add_argument("--test", required=True)
    sp.add_argument("--epochs", type=int, default=40)
    sp.add_argument("--min-epochs", type=int, default=20)
    sp.add_argument("--lrate", type=float, default=None)
    sp.add_argument("--batch-size", type=int, default=32)
    sp.add_argument("--compile", action="store_true")
    sp.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=_kraken)

    return p


def registry_names_datasets() -> tuple[str, ...]:
    """Noms des jeux de données connus (défauts de ``data.DATA_ROOTS``)."""
    from ..data import DATA_ROOTS

    return tuple(DATA_ROOTS)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
