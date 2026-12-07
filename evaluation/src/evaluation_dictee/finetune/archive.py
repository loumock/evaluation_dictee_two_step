"""Archivage d'un run : poids, config, commit Git, graine et métriques.

Un dossier par run, pour que tout soit reproductible et traçable :

    <out_dir>/<YYYYmmdd_HHMMSS>_<run_name>/
        config.yaml
        metrics.json
        git_commit.txt
        weights/...   (copie des poids)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def archive_run(
    out_dir: str | Path,
    run_name: str,
    config: dict,
    metrics: dict,
    seed: int | None = None,
    weights: list[str | Path] | None = None,
) -> Path:
    """Archive un run dans un dossier horodaté.

    Args:
        out_dir: dossier parent (ex. ``~/htr_kraken_outputs/runs``).
        run_name: nom court du run (ex. ``trocr_lora_lr1e-5``).
        config: dictionnaire de config (écrit en YAML).
        metrics: dictionnaire de métriques (écrit en JSON).
        seed: graine (optionnel).
        weights: chemins des poids à copier dans ``weights/``.

    Returns:
        Le chemin du dossier de run créé.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(out_dir).expanduser() / f"{stamp}_{run_name}"
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)

    cfg = dict(config or {})
    cfg.update({"run_name": run_name, "seed": seed})
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics or {}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")

    for w in weights or []:
        w = Path(w).expanduser()
        if w.exists():
            shutil.copy2(w, run_dir / "weights" / w.name)
    return run_dir
