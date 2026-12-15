# Comparaison segmenteurs × transcribeurs — dictée 2015

Matrice d'expérience : **3 segmentations × 3 transcribeurs** (9 combinaisons
exécutées), approche `three_stage`, sur un sous-échantillon déterministe de
**40 copies** (graine 0) de l'échantillon `vote_400`.

| YAML | Segmentation | Transcribeur |
| --- | --- | --- |
| `cmp_blla_default_trocr-large-fr.yaml` | BLLA (défaut) | TrOCR large FR |
| `cmp_blla_filt_off_trocr-large-fr.yaml` | BLLA (filtres off) | TrOCR large FR |
| `cmp_legacy_default_trocr-large-fr.yaml` | Legacy (défaut) | TrOCR large FR |
| `cmp_blla_default_trocr-large-en.yaml` | BLLA (défaut) | TrOCR large EN |
| `cmp_legacy_default_trocr-large-en.yaml` | Legacy (défaut) | TrOCR large EN |
| `cmp_blla_filt_off_trocr-large-en.yaml` | BLLA (filtres off) | TrOCR large EN |
| `cmp_blla_default_trocr-small-fr.yaml` | BLLA (défaut) | TrOCR small FR |
| `cmp_blla_filt_off_trocr-small-fr.yaml` | BLLA (filtres off) | TrOCR small FR |
| `cmp_legacy_default_trocr-small-fr.yaml` | Legacy (défaut) | TrOCR small FR |

Les combinaisons `blla_filt_off × {large-en, small-fr}` (2026-12-15) complètent
la matrice 3×3 : ce preset est une variante de `blla_default` (filtres de
taille désactivés), l'effet attendu sur des modèles hors domaine est faible.

## Dossier de travail

Les configs pointent vers un **dossier de travail** (ici
`/tmp/opencode/dictee2015/`) qui doit contenir :

- `scans/` — les 400 scans de `vote_400` (PNG, téléchargés depuis
  `s3://projet-production-ecrits-depp/dictee_2015/`) ;
- `ref/` — les 400 transcriptions de référence par vote de 3 VLM
  (`<id>.txt`) ;
- `runs/` — les sorties des runs (`<run_name>_predictions.jsonl`) ;
- `results/` — les agrégats calculés par `scripts/comparaison_metrics.py`.

## Exécution

```bash
# depuis evaluation/ (machine GPU SSP Cloud, --extra htr)
uv run python scripts/comparaison_run.py \
    --config configs/comparaison_dictee2015/cmp_blla_default_trocr-large-fr.yaml

# agrégats (CER/WER strict & tolérant, SDI, temps, IC 95 % par bootstrap)
uv run python scripts/comparaison_metrics.py --base /tmp/opencode/dictee2015
# → base/results/{metrics.json, metrics.csv, per_copy.csv}

# export des agrégats pour le site (aucune donnée d'élève, cf. website/data/README.md)
uv run python scripts/comparaison_metrics.py --base /tmp/opencode/dictee2015 \
    --out ../website/data
```

## Résultats

Publiés sur le site Quarto du dépôt : `website/` (page
[Résultats](../../../website/resultats.qmd)). Rapport complet :
`website/report/dictee2015_comparaison.pdf`.
