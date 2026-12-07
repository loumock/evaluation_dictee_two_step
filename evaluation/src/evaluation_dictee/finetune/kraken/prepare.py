"""Préparation des données Kraken : path mode + manifestes + compilation.

Format d'entraînement **path mode** de Kraken ≥ 7 : chaque ligne d'écriture
est une image ``line_NNNNNN.png`` accompagnée d'un fichier ``line_NNNNNN.gt.txt``
contenant sa transcription (une seule ligne). C'est le format le plus simple
pour de l'entraînement au niveau ligne (pas de PAGE XML à produire).

Un **manifeste** (``.lst``) liste les chemins des images, un par ligne ; le
découpage train/val/test du projet (par élève) se traduit donc par un
manifeste par split, passé à ``ketos train`` / ``ketos test`` via
``-t`` / ``-e``. Kraken 7 n'a plus d'option ``--fixed-splits`` : les
manifestes séparés font le même travail et conservent la séparation par élève.

La compilation binaire (``ketos compile``) est **optionnelle** : elle accélère
l'entraînement au prix de ~30 % de taille en plus.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ..normalize import normalize_line
from ..pairs import load_pairs


def write_path_dataset(
    pairs_dir: str | Path,
    out_dir: str | Path,
    manifest: str | None = None,
) -> Path:
    """Convertit un dossier de paires (``save_pairs``) en path mode Kraken.

    Args:
        pairs_dir: dossier de paires (manifest ``pairs.jsonl`` + images).
        out_dir: dossier de destination (images ``line_*.png`` + ``.gt.txt``).
        manifest: nom du manifeste à écrire (``.lst``) ; None = pas de manifeste.

    Returns:
        Le chemin du manifeste écrit (ou ``out_dir`` si aucun).
    """
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for k, (im, text, _cer, _meta) in enumerate(load_pairs(pairs_dir)):
        name = f"line_{k:06d}"
        im.convert("RGB").save(out / f"{name}.png")
        # Une seule ligne par fichier ; forme normalisée du projet (NFC,
        # apostrophes, espaces) — les fautes d'élèves sont conservées.
        (out / f"{name}.gt.txt").write_text(normalize_line(text) + "\n", encoding="utf-8")
        lines.append(str(out / f"{name}.png"))

    if manifest:
        manifest_path = out / manifest
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return manifest_path
    return out


def read_manifest_lines(manifest: str | Path) -> list[str]:
    """Lit les chemins d'image d'un manifeste ``.lst``.

    Args:
        manifest: manifeste écrit par :func:`write_path_dataset`.

    Returns:
        La liste des chemins (un par ligne).

    Raises:
        FileNotFoundError: si le manifeste est absent.
    """
    p = Path(manifest).expanduser()
    if not p.is_file():
        raise FileNotFoundError(
            f"manifeste introuvable : {p} — produire d'abord les données Kraken "
            "(`run_benchmark kraken-prepare` ou `kraken.train`)."
        )
    return [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_ketos(args: list[str], log_path: str | Path) -> int:
    """Lance ``ketos`` en sous-processus, en streaming la sortie (console + log).

    Args:
        args: arguments de ``ketos`` (sans le nom du programme).
        log_path: fichier de log (créé, puis complété).

    Returns:
        Le code de retour du processus.

    Raises:
        FileNotFoundError: si ``ketos`` n'est pas sur le PATH
            (``uv sync --extra htr``).
    """
    cmd = ["ketos", *args]
    print(f"[kraken] $ {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "« ketos » introuvable sur le PATH : installer Kraken avec "
            "``uv sync --extra htr`` (puis relancer depuis ce dossier)."
        ) from exc

    log_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        log_lines.append(line)
    code = proc.wait()
    log = Path(log_path).expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(log_lines), encoding="utf-8")
    return code


def compile_images(image_paths: list[str], out_arrow: str | Path, log_path: str | Path) -> Path:
    """Compile des images path mode en dataset binaire ``.arrow`` (optionnel).

    Args:
        image_paths: chemins des images à compiler (les ``.gt.txt`` sont
            retrouvés par tige de nom de fichier).
        out_arrow: chemin du dataset binaire de sortie.
        log_path: log de la commande ``ketos compile``.

    Returns:
        Le chemin du ``.arrow`` produit.

    Raises:
        RuntimeError: si ``ketos compile`` échoue (le log est indiqué).
    """
    out = Path(out_arrow).expanduser()
    code = run_ketos(["compile", "-f", "path", "-o", str(out), *image_paths], log_path)
    if code != 0:
        raise RuntimeError(f"ketos compile a échoué (code {code}) : voir {log_path}")
    return out


def ensure_dir(d: str | Path) -> Path:
    """Vérifie qu'un dossier existe (message lisible, pas d'exception obscure).

    Args:
        d: dossier attendu.

    Returns:
        Le chemin, s'il existe.

    Raises:
        FileNotFoundError: sinon.
    """
    p = Path(d).expanduser()
    if not p.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {p} — produire d'abord les paires "
            "(`run_benchmark build-pairs`) puis le split (`run_benchmark split`)."
        )
    return p
