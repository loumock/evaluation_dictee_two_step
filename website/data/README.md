# Données versionnées du site — comparaison segmenteurs × transcribeurs

**Agrégats uniquement.** Ces fichiers ne contiennent aucune donnée
d'élève : pas de scans, pas de transcription, pas de référence — seulement
des identifiants internes de copie (`dictee_2015_XXXX`) et des métriques
numériques. Les microdonnées (scans, références vote_400, prédictions des
runs) restent sur le SSP Cloud et ne quittent jamais cet environnement.

| Fichier | Contenu |
|---|---|
| `metrics.csv` | Moyennes par run (8 lignes : 7 runs de 40 copies + le contrôle du run `blla_default × large-en` sur 394 copies) |
| `metrics.json` | Idem + intervalles de confiance 95 % (bootstrap 1 000 itérations, graine 42, au niveau des copies) |
| `per_copy.csv` | Une ligne par (run, copie) : métriques de transcription, nombre de lignes, temps |

## Provenance

- **Corpus** : dictée 2015 (CM2), sous-échantillon déterministe de
  **40 copies** (graine 0) de l'échantillon `vote_400` (400 copies
  possédant une transcription de référence par vote).
- **Référence** : transcription par vote majoritaire (niveau mot) de trois
  VLM — `qwen3-8-27b`, `gemma4-26b-moe` (lecteur de base),
  `qwen3-6-35b-moe` — produite hors dépôt.
- **Runs** : approche `three_stage` (découpage Kraken → transcription
  TrOCR), 7 combinaisons de la matrice 3 segmentations × 3 transcribeurs
  (configs : `evaluation/configs/comparaison_dictee2015/`), exécutées sur
  GPU NVIDIA H100. Le run `cmp_blla_default_trocr-large-en` a été mené sur
  les 400 copies (contrôle de robustesse ; ligne `@corpus`).
- **Métriques** : calculées par `evaluation/scripts/comparaison_metrics.py`
  (CER/WER strict & tolérant, SDI, temps ; alignement d'en-tête
  `strip_header` ; exclusion de 7 références quasi vides < 100 caractères,
  traitement identique pour tous les runs).

## Régénérer

```bash
# 1. relancer les runs (machine GPU SSP Cloud, --extra htr)
cd evaluation
uv run python scripts/comparaison_run.py --config configs/comparaison_dictee2015/<cfg>.yaml

# 2. recalculer les agrégats (--base = dossier contenant runs/ et ref/)
uv run python scripts/comparaison_metrics.py --base <dossier de travail> --out website/data
```
