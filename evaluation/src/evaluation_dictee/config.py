"""Configuration d'une expérience : :class:`RunConfig` + résolution.

Une expérience est décrite par un YAML (``configs/``) qui sert de **base** ;
les arguments CLI **dépassent** la base. Le résolveur produit un
:class:`RunConfig` plat et validé, et **déduit l'approche** si elle n'est pas
donnée explicitement.

Convention du projet : *une expérience = un YAML*. Le run résolu est donc
exportable en YAML (``--save-config``) pour rester reproductible à partir de
sa seule config.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from . import registry

APPROACHES: tuple[str, ...] = ("end2end", "two_stage", "three_stage")
CODING_MODES: tuple[str, ...] = ("alignment", "llm", "hybrid", "correction")
#: Modes de codage qui s'appuient sur un LLM servi (exigent ``coding_model``).
CODING_MODES_LLM: tuple[str, ...] = ("llm", "hybrid", "correction")
GRID_SCHEMES: tuple[str, ...] = ("simplifiee", "complete")
DATASETS: tuple[str, ...] = ("scoledit-cm2", "dictee-2015")


@dataclass
class RunConfig:
    """Configuration plate d'un run, résolue et prête pour le runner.

    Les noms de modèles référencent le registre
    (:data:`evaluation_dictee.registry.REGISTRY`) ; rien n'est codé en dur.
    """

    approach: str = "three_stage"
    dataset: str = "scoledit-cm2"

    # Modèles (noms du registre).
    vision_model: str | None = None  # end2end / two_stage
    segmenter: str | None = None  # three_stage
    segment_preset: str | None = None  # three_stage (preset Kraken)
    transcriber: str | None = None  # two_stage / three_stage

    # Étape 3 — codage.
    coding_mode: str = "alignment"
    coding_model: str | None = None  # si coding_mode = llm / hybrid / correction
    grid_scheme: str = "simplifiee"

    # Données / exécution.
    limit: int | None = 10  # None = tout le corpus
    seed: int = 0
    scans: str | None = None  # dossier de scans (S3 ou local), sinon défaut du jeu
    annotations: str | None = None  # annotations (Scoledit) / codes experts (dictée)
    device: str = "auto"  # auto | cuda | cpu
    concurrency: int = 1
    out_dir: str = "~/htr_kraken_outputs"
    run_name: str | None = None  # None = dérivé des modèles
    config_path: str | None = None  # YAML de base, si fourni

    def resolved_device(self) -> str:
        """Device effectif : ``auto`` -> cuda si disponible, sinon cpu."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


def _coerce(value, ftype):
    """Casting minimal des valeurs YAML (None passe, les types simples sont vérifiés).

    Note : avec ``from __future__ import annotations``, ``f.type`` est une chaîne
    (ex. ``"int | None"``), pas un type : on teste donc le texte de l'annotation.
    """
    if value is None:
        return None
    if ftype is int or "int" in str(ftype):
        if not isinstance(value, int) or isinstance(value, bool):
            return int(value)
    return value


def _flatten_yaml(yaml_data: dict) -> dict:
    """Transforme le YAML (schéma du README) en champs plats de RunConfig.

    Le YAML est organisé par blocs (``segmentation``, ``htr``, ``vision``,
    ``coding``, ``grid``, ``data``, ``run``) ; on aplatit vers les noms de
    champs du :class:`RunConfig`.
    """
    flat: dict = {}
    if not yaml_data:
        return flat
    data = dict(yaml_data)

    def take(path, key):
        cur = data
        for part in path:
            if not isinstance(cur, dict):
                return
            cur = cur.get(part)
            if cur is None:
                return
        if isinstance(cur, dict) and key in cur:
            return cur[key]
        return None

    mapping = {
        "approach": ((), "approach"),
        "dataset": ((), "dataset"),
        "vision_model": (("vision",), "model"),
        "segmenter": (("segmentation",), "model"),
        "segment_preset": (("segmentation",), "preset"),
        "transcriber": (("htr",), "model"),
        "coding_mode": (("coding",), "mode"),
        "coding_model": (("coding",), "model"),
        "grid_scheme": (("grid",), "scheme"),
        "limit": (("data",), "limit"),
        "seed": (("data",), "seed"),
        "scans": (("data",), "scans"),
        "annotations": (("data",), "annotations"),
        "device": (("run",), "device"),
        "concurrency": (("run",), "concurrency"),
        "out_dir": (("run",), "out_dir"),
        "run_name": (("run",), "run_name"),
    }
    for field_name, (path, key) in mapping.items():
        value = take(path, key)
        if value is not None:
            flat[field_name] = value
    # Limites courtes à la racine (pratique).
    if "limit" not in flat and data.get("limit") is not None:
        flat["limit"] = data["limit"]
    return flat


def infer_approach(cfg: RunConfig) -> str:
    """Déduit l'approche des modèles choisis, si elle n'est pas explicite.

    Règles :
        - ``vision_model`` sans transcriber  -> ``end2end``
        - ``transcriber`` + ``segmenter``    -> ``three_stage``
        - ``transcriber`` seul               -> ``two_stage``
        - ``vision_model`` + ``transcriber`` -> ``two_stage`` (transcription VLM)

    Raises:
        ValueError: si aucune combinaison ne permet de déduire l'approche.
    """
    v, h, s = cfg.vision_model, cfg.transcriber, cfg.segmenter
    if h and s:
        return "three_stage"
    if h:
        return "two_stage"
    if v:
        return "end2end"
    raise ValueError(
        "Impossible de déduire l'approche : choisissez un modèle de vision "
        "(--vision-model), un transcripteur (--transcriber), ou précisez "
        "--approach explicitement."
    )


def _validate(cfg: RunConfig) -> None:
    """Vérifie la cohérence d'une RunConfig résolue.

    Raises:
        ValueError: si un champ est invalide ou incohérent.
    """
    if cfg.approach not in APPROACHES:
        raise ValueError(f"approach invalide : {cfg.approach!r} (attendu : {APPROACHES})")
    if cfg.dataset not in DATASETS:
        raise ValueError(f"dataset inconnu : {cfg.dataset!r} (attendu : {DATASETS})")
    if cfg.coding_mode not in CODING_MODES:
        raise ValueError(f"coding_mode invalide : {cfg.coding_mode!r} (attendu : {CODING_MODES})")
    if cfg.grid_scheme not in GRID_SCHEMES:
        raise ValueError(f"grid_scheme invalide : {cfg.grid_scheme!r} (attendu : {GRID_SCHEMES})")

    # Existence des modèles dans le registre.
    for name, kind in (
        (cfg.vision_model, "vision"),
        (cfg.segmenter, "segmenter"),
        (cfg.transcriber, "transcriber"),
    ):
        if name is None:
            continue
        spec = registry.REGISTRY.get(name)
        if spec is None:
            connus = ", ".join(sorted(m.name for m in registry.list_models(kind)))
            raise ValueError(
                f"Modèle inconnu : {name!r} (modèles {kind} : {connus}). Voir --list-models."
            )
        if spec.kind != kind:
            raise ValueError(f"le modèle {name!r} est un {spec.kind!r}, pas un {kind!r}")
    # Le modèle de codage peut être un nom servi hors registre : toléré,
    # vérifié au chargement (ServedVisionModel exige LLM_BASE_URL/LLM_API_KEY).

    # Cohérence des étapes avec l'approche.
    if cfg.approach == "end2end" and not cfg.vision_model:
        raise ValueError("end2end nécessite --vision-model")
    if cfg.approach == "two_stage" and not (cfg.transcriber or cfg.vision_model):
        raise ValueError("two_stage nécessite --transcriber ou --vision-model")
    if cfg.approach == "three_stage":
        if not cfg.segmenter:
            raise ValueError("three_stage nécessite --segmenter")
        if not cfg.transcriber:
            raise ValueError("three_stage nécessite --transcriber")
    if cfg.coding_mode in CODING_MODES_LLM and not cfg.coding_model:
        raise ValueError(f"coding_mode={cfg.coding_mode!r} nécessite --coding-model")
    # correction opère sur la transcription : impossible en end2end (pas de
    # transcription intermédiaire), et il faut une grille (dictée 2015).
    if cfg.coding_mode == "correction" and cfg.approach == "end2end":
        raise ValueError(
            "coding_mode='correction' opère sur la transcription : "
            "choisissez two_stage ou three_stage (pas end2end)."
        )
    if cfg.coding_mode == "correction" and cfg.dataset != "dictee-2015":
        raise ValueError(
            "coding_mode='correction' nécessite la grille de la dictée : "
            "choisissez --dataset dictee-2015."
        )


def resolve(yaml_data: dict | None = None, cli: dict | None = None) -> RunConfig:
    """Construit la :class:`RunConfig` finale.

    Priorité : **CLI > YAML > défauts**. Les clés ``None`` du dictionnaire CLI
    sont ignorées (un flag absent ne surcharge pas le YAML).

    Args:
        yaml_data: contenu du YAML de base (déjà chargé), ou None.
        cli: dictionnaire des valeurs CLI (seules les non-None s'appliquent).

    Returns:
        Une :class:`RunConfig` validée, avec l'approche déduite si nécessaire.

    Raises:
        ValueError: si la config résolue est incohérente.
    """
    cfg = RunConfig()
    flat_yaml = _flatten_yaml(yaml_data)
    for f in fields(RunConfig):
        if f.name in flat_yaml:
            setattr(cfg, f.name, _coerce(flat_yaml[f.name], f.type))
    if cli:
        for f in fields(RunConfig):
            if f.name in cli and cli[f.name] is not None:
                setattr(cfg, f.name, _coerce(cli[f.name], f.type))

    if cfg.limit == 0:
        cfg.limit = None  # 0 = tout le corpus

    # Approche : explicite (CLI ou YAML) sinon déduite.
    explicit = (cli or {}).get("approach") or flat_yaml.get("approach")
    if not explicit:
        try:
            cfg.approach = infer_approach(cfg)
        except ValueError as exc:
            raise ValueError(f"{exc} — et aucune approche explicite (--approach) fournie.") from exc
    else:
        cfg.approach = explicit

    _validate(cfg)
    return cfg


# ----------------------------------------------------------------------
# Export / reproductibilité
# ----------------------------------------------------------------------


def to_yaml_dict(cfg: RunConfig) -> dict:
    """Représentation YAML (schéma du README) d'une RunConfig résolue."""
    d = {
        "approach": cfg.approach,
        "dataset": cfg.dataset,
    }
    if cfg.vision_model:
        d["vision"] = {"model": cfg.vision_model}
    if cfg.segmenter:
        d["segmentation"] = {"model": cfg.segmenter}
        if cfg.segment_preset:
            d["segmentation"]["preset"] = cfg.segment_preset
    if cfg.transcriber:
        d["htr"] = {"model": cfg.transcriber}
    d["coding"] = {"mode": cfg.coding_mode}
    if cfg.coding_model:
        d["coding"]["model"] = cfg.coding_model
    d["grid"] = {"scheme": cfg.grid_scheme}
    data = {"limit": cfg.limit, "seed": cfg.seed}
    if cfg.scans:
        data["scans"] = cfg.scans
    if cfg.annotations:
        data["annotations"] = cfg.annotations
    d["data"] = data
    d["run"] = {
        "device": cfg.device,
        "concurrency": cfg.concurrency,
        "out_dir": cfg.out_dir,
    }
    if cfg.run_name:
        d["run"]["run_name"] = cfg.run_name
    if cfg.config_path:
        d["base_config"] = cfg.config_path
    return d


def save_config(cfg: RunConfig, path: str | Path) -> Path:
    """Sauvegarde la config résolue en YAML (reproductibilité)."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(to_yaml_dict(cfg), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def default_run_name(cfg: RunConfig) -> str:
    """Nom du run dérivé des modèles (le nom du fichier porte toujours le modèle).

    Le modèle de codage est ajouté quand le mode s'y appuie (llm/hybrid/
    correction) : deux configs ne s'écrasent jamais sur le même checkpoint.
    """
    parts = [cfg.approach]
    if cfg.segmenter:
        parts.append(cfg.segmenter)
    if cfg.transcriber:
        parts.append(cfg.transcriber)
    if cfg.vision_model:
        parts.append(cfg.vision_model)
    if cfg.coding_mode in CODING_MODES_LLM and cfg.coding_model:
        parts.append(f"code_{cfg.coding_model}")
    return "_".join(p for p in parts if p)
