"""Entraînement / fine-tuning de la reconnaissance Kraken (``ketos train``).

Le découpage par élève est respecté **par les manifestes** : chaque split
reçoit son propre dossier path mode + son manifeste (Kraken 7 n'a plus
d'option ``--fixed-splits``). La normalisation de référence est fixée à
**NFC** partout (``normalization: NFC``).

Conseils de la doc Kraken, transcrits ici :

- au moins ``20`` époques (``min_epochs``) pour que l'arrêt anticipé ne coupe
  pas trop tôt ;
- fine-tuning depuis un modèle existant (``--load``) avec ``--resize new`` :
  le réseau oublie vite les étiquettes absentes du nouveau jeu, ``new``
  recrée la couche de sortie exactement sur le jeu d'entraînement ;
- le modèle de base doit avoir un **alphabet proche** (français, accents) —
  le catalogue HTR-United est la source de référence ;
- ``--freeze-backbone N`` : geler le tronc commun pendant les N premiers
  samples (utile sur petit jeu, évite le « désapprentissage » des accents).

Usage :
    uv run python -m evaluation_dictee.finetune.kraken.train \
        --train <paires train> --val <paires val> \
        --base <modele.safetensors> --resize new \
        --out ~/htr_kraken_outputs/kraken/run1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .prepare import compile_images, ensure_dir, read_manifest_lines, run_ketos, write_path_dataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", required=True, help="dossier de paires train (save_pairs)")
    p.add_argument("--val", required=True, help="dossier de paires val (save_pairs)")
    p.add_argument(
        "--base",
        default=None,
        help="poids de départ (.safetensors) ; omis = entraînement from scratch",
    )
    p.add_argument(
        "--resize",
        choices=["union", "new"],
        default="new",
        help="adapt. de la couche de sortie (défaut : new, recommandé en fine-tuning)",
    )
    p.add_argument("--arch", default="vgsl", help="vgsl (défaut) ou ppocrv6 (kraken ≥ 7.1)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument(
        "--min-epochs", type=int, default=20, help="minimum avant arrêt anticipé (doc : ≥ 20)"
    )
    p.add_argument(
        "--lrate",
        type=float,
        default=None,
        help="taux d'apprentissage ; omis = défaut de l'architecture",
    )
    p.add_argument(
        "--schedule",
        default="constant",
        help="constant | 1cycle | exponential | step | reduceonplateau | cosine",
    )
    p.add_argument(
        "--lag", type=int, default=5, help="évaluations sans amélioration avant arrêt anticipé"
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument(
        "--freeze-backbone",
        type=int,
        default=None,
        help="samples initiaux à backbone gelé (petit jeu)",
    )
    p.add_argument(
        "--no-augment",
        action="store_true",
        help="désactiver l'augmentation d'images (active par défaut)",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="compiler les données en binaire (plus rapide, +30 %% de taille)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="dossier de sortie du run")
    return p


def prepare_splits(args: argparse.Namespace, out: Path) -> tuple[list, list, str]:
    """Prépare les dossiers path mode + manifestes (train et val).

    Args:
        args: arguments CLI (voir :func:`build_parser`).
        out: dossier de sortie du run.

    Returns:
        ``(train_sources, val_sources, format_type)`` — sources = chemins
        passés à ``training_data`` / ``evaluation_data`` ; ``format_type`` =
        ``path`` ou ``binary`` (si compilation demandée).
    """
    train_dir = ensure_dir(args.train)
    val_dir = ensure_dir(args.val)
    data = out / "data"

    train_manifest = write_path_dataset(train_dir, data / "train", manifest="train.lst")
    val_manifest = write_path_dataset(val_dir, data / "val", manifest="val.lst")

    if not args.compile:
        return [train_manifest], [val_manifest], "path"

    # Binaire : un .arrow par split ; le manifeste pointe sur l'arrow.
    train_arrow = compile_images(
        read_manifest_lines(train_manifest),
        data / "train.arrow",
        out / "logs" / "compile_train.log",
    )
    val_arrow = compile_images(
        read_manifest_lines(val_manifest), data / "val.arrow", out / "logs" / "compile_val.log"
    )
    return [train_arrow], [val_arrow], "binary"


def write_experiment(out: Path, args: argparse.Namespace, sources: tuple) -> Path:
    """Écrit le fichier d'expérience ``ketos`` (reproductible, archivable).

    Les clés YAML sont les **noms Python** des options click de ``ketos``
    (et non les flags) : cf. doc Kraken « Experiment Files ».

    Args:
        out: dossier de sortie du run.
        args: arguments CLI.
        sources: ``(train_sources, val_sources, format_type)``.

    Returns:
        Le chemin du YAML écrit.
    """
    train_sources, val_sources, format_type = sources
    exp: dict = {"seed": args.seed}
    train: dict = {
        "arch": args.arch,
        "training_data": train_sources,
        "evaluation_data": val_sources,
        "format_type": format_type,
        # Politique de transcription unique du projet : NFC, partout.
        "normalization": "NFC",
        "normalize_whitespace": True,
        "quit": "early",
        "epochs": args.epochs,
        "min_epochs": args.min_epochs,
        "schedule": args.schedule,
        "lag": args.lag,
        "batch_size": args.batch_size,
        "accumulate_grad_batches": args.accumulate,
        "augment": not args.no_augment,
        "checkpoint_path": str(out / "checkpoints"),
        "weights_format": "safetensors",
    }
    if args.lrate is not None:
        train["lrate"] = args.lrate
    if args.freeze_backbone is not None:
        train["freeze_backbone"] = args.freeze_backbone
    if args.base:
        base = Path(args.base).expanduser()
        if not base.exists():
            raise FileNotFoundError(f"modèle de base introuvable : {base} (catalogue HTR-United)")
        train["load"] = str(base)
        train["resize"] = args.resize
    exp["train"] = train

    path = out / f"experiment_seed{args.seed}.yaml"
    path.write_text(yaml.safe_dump(exp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def find_final_weights(checkpoints: Path) -> Path | None:
    """Localise les poids finaux convertis (``model_best.safetensors``).

    Args:
        checkpoints: dossier ``checkpoint_path`` du run.

    Returns:
        Le chemin des poids, ou None si aucun (à inspecter dans le log).
    """
    best = checkpoints / "model_best.safetensors"
    if best.exists():
        return best
    candidates = sorted(checkpoints.glob("*.safetensors"))
    return candidates[-1] if candidates else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    sources = prepare_splits(args, out)
    exp_path = write_experiment(out, args, sources)
    print(f"[kraken.train] expérience -> {exp_path}")

    log = out / f"train_seed{args.seed}.log"
    code = run_ketos(["--config", str(exp_path), "train"], log)
    if code != 0:
        print(f"[kraken.train] échec (code {code}) : voir {log}")
        return 1

    weights = find_final_weights(out / "checkpoints")
    if weights is None:
        print(f"[kraken.train] fin, mais aucun poids trouvé dans {out / 'checkpoints'}")
        return 1
    print(f"[kraken.train] poids finaux : {weights}")
    print(f"[kraken.train] log complet : {log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
