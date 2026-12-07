"""Évaluation d'un modèle de reconnaissance Kraken (``ketos test``).

``ketos test`` produit un rapport avec le **CER**, le **WER** et l'exactitude
par script. La sortie brute est conservée dans un log (le format du rapport
peut évoluer entre versions de Kraken) ; les CER/WER détectés sont aussi
extraits en JSON pour les comparaisons.

La normalisation de référence est fixée à **NFC** (``-u NFC``), identique à
l'entraînement — une différence de normalisation entre entraînement et
test est un piège connu du projet.

Usage :
    uv run python -m evaluation_dictee.finetune.kraken.eval \
        --model <model_best.safetensors> --test <paires test> \
        [--out metrics.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .prepare import ensure_dir, run_ketos, write_path_dataset

#: Motifs de parsing du rapport ``ketos test`` (tolérants au format) ;
#: « character error rate » / « word error rate » ou leurs sigles CER / WER.
_CER_RE = re.compile(r"(?:character\s+error\s+rate|\bcer\b)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_WER_RE = re.compile(r"(?:word\s+error\s+rate|\bwer\b)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="poids du modèle (.safetensors ou checkpoint)")
    p.add_argument("--test", required=True, help="dossier de paires test (save_pairs)")
    p.add_argument(
        "--data-dir", default=None, help="dossier path mode de sortie (défaut : <model>/test_data)"
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default=None, help="fichier JSON de sortie (défaut : affichage seul)")
    return p


def _first(pattern: re.Pattern, text: str) -> float | None:
    """Première occurrence d'un motif ; None si absente ou pourcentage ambigu.

    Args:
        pattern: motif (groupe 1 = nombre).
        text: texte du rapport.

    Returns:
        La valeur (0-1), ou None si non trouvée ou affichée en pourcentage
        (12.34 au lieu de 0.1234) : on ne tranche pas, on renvoie None et on
        laisse le lecteur consulter le log.
    """
    m = pattern.search(text)
    if not m:
        return None
    val = float(m.group(1))
    return val if val <= 1.5 else None


def parse_report(text: str) -> dict:
    """Extrait CER/WER du rapport ``ketos test`` (valeurs None si non trouvées).

    Args:
        text: sortie brute de ``ketos test``.

    Returns:
        ``{"cer": float | None, "wer": float | None}`` (0-1).
    """
    return {"cer": _first(_CER_RE, text), "wer": _first(_WER_RE, text)}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = Path(args.model).expanduser()
    if not model.exists():
        raise FileNotFoundError(f"modèle introuvable : {model}")

    test_dir = ensure_dir(args.test)
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else model.parent / "test_data"
    manifest = write_path_dataset(test_dir, data_dir, manifest="test.lst")
    print(f"[kraken.eval] données test -> {manifest}")

    log = data_dir / "ketos_test.log"
    code = run_ketos(
        [
            "test",
            "-m",
            str(model),
            "-e",
            str(manifest),
            "-f",
            "path",
            "-u",
            "NFC",
            "-B",
            str(args.batch_size),
        ],
        log,
    )
    if code != 0:
        print(f"[kraken.eval] échec (code {code}) : voir {log}")
        return 1

    parsed = parse_report(log.read_text(encoding="utf-8"))
    result = {
        "model": str(model),
        "n_manifest_lines": len(manifest.read_text().splitlines()),
        **parsed,
        "raw_log": str(log),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[kraken.eval] -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
