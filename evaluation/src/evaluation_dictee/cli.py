"""Point d'entrée ``evaluation-dictee`` : CLI + mode interactif.

Usage :
    evaluation-dictee                          # mode interactif (si terminal)
    evaluation-dictee --list-models
    evaluation-dictee --approach three_stage \
        --segmenter kraken-blla --transcriber trocr-large-en --limit 20
    evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run
    evaluation-dictee --transcriber trocr-large-fr --limit 5 --save-config exp.yaml

L'approche est **déduite des modèles choisis** si ``--approach`` est omis.
Tout run passe par un :class:`~evaluation_dictee.config.RunConfig` résolu
(YAML de base + overrides CLI) et un
:class:`~evaluation_dictee.pipeline.PipelineRunner`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import __version__, registry
from . import config as config_mod
from .envfix import prepare_environment

BANNER = """
============================================================
 Évaluation de dictées — configuration du run
============================================================
Laissez la valeur par défaut (entre crochets) en appuyant sur Entrée.
"""


# ----------------------------------------------------------------------
# Aides d'interaction
# ----------------------------------------------------------------------


def _ask(prompt: str, default: str | None = None) -> str | None:
    """Demande une valeur à l'utilisateur (Entrée = défaut)."""
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    if not raw:
        return default
    return raw


def _ask_int(prompt: str, default: int) -> int:
    """Demande un entier, en redemandant si la saisie est invalide."""
    while True:
        raw = _ask(prompt, default=str(default))
        try:
            return int(raw)
        except (TypeError, ValueError):
            print(f"  ? Merci de saisir un entier (défaut : {default}).")


def _ask_choice(prompt: str, options: list[str], default: str | None = None) -> str:
    """Choix parmi une liste, par numéro ou par nom."""
    print(prompt)
    for i, opt in enumerate(options, 1):
        mark = " (défaut)" if opt == default else ""
        print(f"   {i}) {opt}{mark}")
    while True:
        raw = input(f"  → [{default or ' '}]: ").strip()
        if not raw and default is not None:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        print(f"  ? Choisissez un numéro entre 1 et {len(options)}, ou un nom de la liste.")


def _ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "O" if default else "n"
    raw = input(f"{prompt} [{hint}/n]: ").strip().lower()
    if not raw:
        return default
    return raw in ("o", "oui", "y", "yes")


def _ask_model(prompt: str, kind: str, allow_none: bool = False) -> str | None:
    """Choix d'un modèle du registre par famille (optionnel si allow_none)."""
    models = registry.list_models(kind)
    print(prompt)
    for i, m in enumerate(models, 1):
        print(f"   {i}) {m.name} — {m.source()}")
    if allow_none:
        print("   0) (aucun)")
    while True:
        raw = input(f"  → [{'aucun' if allow_none else models[0].name}]: ").strip()
        if not raw:
            return models[0].name if not allow_none else None
        if allow_none and raw == "0":
            return None
        if raw.isdigit():
            n = int(raw)
            if 1 <= n <= len(models):
                return models[n - 1].name
            if allow_none and n == 0:
                return None
        if raw in (m.name for m in models):
            return raw
        print(f"  ? Numéro entre 1 et {len(models)}{' ou 0' if allow_none else ''}, ou un nom.")


# ----------------------------------------------------------------------
# Mode interactif
# ----------------------------------------------------------------------


def interactive_prompt() -> dict:
    """Collecte les choix de l'expérience au clavier.

    Returns:
        Dictionnaire des valeurs (même format que les overrides CLI).
    """
    print(BANNER)
    cli: dict = {}

    # Approche : explicite ou déduite.
    approach = _ask_choice(
        " 1. Approche de la pipeline (vide = déduite des modèles) :",
        ["auto", *config_mod.APPROACHES],
        default="auto",
    )
    cli["approach"] = None if approach == "auto" else approach

    cli["dataset"] = _ask_choice(
        " 2. Jeu de données :", ["scoledit-cm2", "dictee-2015"], default="scoledit-cm2"
    )

    # Modèles — on pose toutes les questions, l'approche déduite s'adapte.
    cli["vision_model"] = _ask_model(
        " 3. Modèle de vision (VLM, servi — pour end2end / two_stage) :", "vision", allow_none=True
    )
    cli["segmenter"] = _ask_model(
        " 4. Segmenteur (découpage en lignes — pour three_stage) :", "segmenter", allow_none=True
    )
    if cli["segmenter"]:
        cli["segment_preset"] = _ask_choice(
            "     Preset de segmentation Kraken :",
            registry.preset_names(),
            default="blla_default",
        )
    else:
        cli["segment_preset"] = None
    cli["transcriber"] = _ask_model(
        " 5. Transcripteur HTR (pour two_stage / three_stage) :", "transcriber", allow_none=True
    )

    coding_mode = _ask_choice(
        " 6. Mode de codage (étape 3) :", list(config_mod.CODING_MODES), default="alignment"
    )
    cli["coding_mode"] = coding_mode
    if coding_mode in ("llm", "hybrid", "correction"):
        cli["coding_model"] = _ask(
            "     Modèle de codage (LLM servi, ex. nom llm.lab) :", default=None
        )
    else:
        cli["coding_model"] = None

    cli["grid_scheme"] = _ask_choice(
        " 7. Schéma de la grille :", list(config_mod.GRID_SCHEMES), default="simplifiee"
    )
    cli["limit"] = _ask_int(" 8. Nombre de résultats à traiter (0 = tout le corpus) :", 10)
    if cli["limit"] <= 0:
        cli["limit"] = None
    cli["seed"] = _ask_int(" 9. Graine (reproductibilité) :", 0)
    cli["device"] = _ask_choice(" 10. Device :", ["auto", "cuda", "cpu"], default="auto")
    cli["concurrency"] = _ask_int(" 11. Concurrence (copies en parallèle) :", 1)
    cli["out_dir"] = _ask(" 12. Dossier de sortie :", default="~/htr_kraken_outputs")
    return cli


# ----------------------------------------------------------------------
# Affichage
# ----------------------------------------------------------------------


def print_models() -> None:
    """Table des modèles du registre (``--list-models``)."""
    print(f"Modèles du registre ({len(registry.REGISTRY)} disponibles)\n")
    for kind in registry.KINDS:
        specs = registry.list_models(kind)
        if not specs:
            continue
        print(f"  {kind}")
        for m in specs:
            print(f"    {m.name:16} {m.source()}")
            if m.notes:
                print(f"    {'':16} {m.notes}")
        print()
    print("  presets de segmentation (Kraken) :")
    for name in registry.preset_names():
        print(f"    {name}")


def print_summary(cfg: config_mod.RunConfig) -> None:
    """Résumé lisible de la config résolue (avant exécution ou --dry-run)."""
    codage = f"codage         : {cfg.coding_mode}" + (
        f" [{cfg.coding_model}]" if cfg.coding_model else ""
    )
    runner_stages = {
        "three_stage": [
            f"segmentation   : {cfg.segmenter}"
            + (f" ({cfg.segment_preset})" if cfg.segment_preset else ""),
            f"transcription  : {cfg.transcriber}",
            codage,
        ],
        "two_stage": [
            f"transcription  : {cfg.transcriber or cfg.vision_model}",
            codage,
        ],
        "end2end": [f"vision         : {cfg.vision_model}"],
    }
    print("\n" + "=" * 60)
    print(f" Approche : {cfg.approach}")
    print(f" Jeu de données : {cfg.dataset}")
    for line in runner_stages[cfg.approach]:
        print(f" {line}")
    print(f" Grille : {cfg.grid_scheme}")
    limite = cfg.limit if cfg.limit is not None else "tout le corpus"
    print(f" Résultats : {limite} pages (seed {cfg.seed})")
    print(f" Device : {cfg.device} | concurrence : {cfg.concurrency}")
    print(f" Sortie : {Path(cfg.out_dir).expanduser()}")
    print("=" * 60)


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluation-dictee",
        description="Évaluation automatique de dictées manuscrites (DEPP × SSP Lab Insee).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--list-models", action="store_true", help="liste les modèles du registre et quitte"
    )
    p.add_argument("--interactive", action="store_true", help="force le mode interactif")

    g = p.add_argument_group("choix du pipeline")
    g.add_argument(
        "--approach",
        choices=list(config_mod.APPROACHES),
        default=None,
        help="pipeline (sinon déduite des modèles)",
    )
    g.add_argument(
        "--dataset", choices=list(config_mod.DATASETS), default=None, help="jeu de données"
    )
    g.add_argument("--vision-model", default=None, help="VLM servi (end2end / two_stage)")
    g.add_argument("--segmenter", default=None, help="segmenteur de lignes (three_stage)")
    g.add_argument("--segment-preset", default=None, help="preset Kraken (ex. blla_default)")
    g.add_argument("--transcriber", default=None, help="HTR (two_stage / three_stage)")
    g.add_argument(
        "--coding-mode",
        choices=list(config_mod.CODING_MODES),
        default=None,
        help="mode de codage (étape 3)",
    )
    g.add_argument(
        "--coding-model", default=None, help="LLM servi si coding-mode = llm/hybrid/correction"
    )
    g.add_argument(
        "--grid-scheme",
        choices=list(config_mod.GRID_SCHEMES),
        default=None,
        help="schéma de la grille",
    )

    g2 = p.add_argument_group("données / exécution")
    g2.add_argument("--limit", type=int, default=None, help="nombre de pages (0 = tout)")
    g2.add_argument("--seed", type=int, default=None, help="graine du sous-échantillon")
    g2.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None, help="device")
    g2.add_argument("--concurrency", type=int, default=None, help="copies en parallèle")
    g2.add_argument("--out-dir", default=None, help="dossier de sortie")
    g2.add_argument("--run-name", default=None, help="nom du run (défaut : dérivé des modèles)")

    g3 = p.add_argument_group("config / découverte")
    g3.add_argument("--config", default=None, help="YAML de base (configs/)")
    g3.add_argument("--save-config", default=None, help="sauvegarde la config résolue en YAML")
    g3.add_argument("--dry-run", action="store_true", help="affiche le plan résolu sans exécuter")
    return p


def _cli_overrides(args: argparse.Namespace) -> dict:
    """Valeurs CLI effectivement fournies (None = non fourni, pas de surcharge)."""
    return {
        "approach": args.approach,
        "dataset": args.dataset,
        "vision_model": args.vision_model,
        "segmenter": args.segmenter,
        "segment_preset": args.segment_preset,
        "transcriber": args.transcriber,
        "coding_mode": args.coding_mode,
        "coding_model": args.coding_model,
        "grid_scheme": args.grid_scheme,
        "limit": args.limit,
        "seed": args.seed,
        "device": args.device,
        "concurrency": args.concurrency,
        "out_dir": args.out_dir,
        "run_name": args.run_name,
    }


# ----------------------------------------------------------------------
# Point d'entrée
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de la CLI (console script ``evaluation-dictee``)."""
    # Correctifs d'environnement AVANT tout import lourd (torch/kraken).
    prepare_environment()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print_models()
        return 0

    # Mode interactif : demandé explicitement, ou si aucun argument et terminal.
    use_interactive = args.interactive or (not argv and sys.stdin.isatty())
    if use_interactive:
        cli_values = interactive_prompt()
    else:
        cli_values = _cli_overrides(args)

    # YAML de base (optionnel).
    yaml_data = None
    if args.config:
        yaml_data = yaml.safe_load(Path(args.config).expanduser().read_text(encoding="utf-8"))
        print(f"[config] base : {args.config}")

    try:
        cfg = config_mod.resolve(yaml_data, cli_values)
    except (ValueError, KeyError) as exc:
        sys.stdout.flush()
        print(f"erreur de configuration : {exc}", file=sys.stderr)
        return 2

    cfg.config_path = args.config
    print_summary(cfg)

    if args.save_config:
        path = config_mod.save_config(cfg, Path(args.save_config).expanduser())
        print(f"[config] sauvegardée : {path}")

    if args.dry_run:
        print("\n[dry-run] plan de la pipeline :")
        from .pipeline.runner import PipelineRunner

        for step in PipelineRunner(cfg).plan():
            print(f"  - {step}")
        print("[dry-run] aucune exécution.")
        return 0

    # Confirmation avant un run long (tous les corpus) — sautée en non-TTY.
    if (
        cfg.limit is None
        and sys.stdin.isatty()
        and not _ask_yes_no("\nTraiter TOUT le corpus ?", default=False)
    ):
        print("annulé.")
        return 1

    from .pipeline.runner import PipelineRunner

    try:
        PipelineRunner(cfg).run()
    except Exception as exc:  # surface proprement l'erreur pour l'utilisateur
        sys.stdout.flush()
        print(f"erreur pendant le run : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
