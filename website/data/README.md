# Données versionnées du site — comparaison segmenteurs × transcribeurs

**Agrégats uniquement.** Ces fichiers ne contiennent aucune donnée
d'élève : pas de scans, pas de transcription, pas de référence — seulement
des identifiants internes de copie (`dictee_2015_XXXX`) et des métriques
numériques. Les microdonnées (scans, références vote_400, prédictions des
runs) restent sur le SSP Cloud et ne quittent jamais cet environnement.

| Fichier | Contenu |
|---|---|
| `metrics.csv` | Moyennes par run (10 lignes : 9 runs de 40 copies + le contrôle du run `blla_default × large-en` sur 394 copies) |
| `metrics.json` | Idem + intervalles de confiance 95 % (bootstrap 1 000 itérations, graine 42, au niveau des copies) |
| `per_copy.csv` | Une ligne par (run, copie) : métriques de transcription, nombre de lignes, temps |

## Codage (page « Codage »)

Exports du script `evaluation/scripts/coding_metrics.py` (codes modèle vs
codes experts de la dictée 2015, grille 83 items) — même principe : agrégats
seulement, aucune donnée d'élève.

| Fichier | Contenu |
|---|---|
| `coding_metrics.json` | Agrégats par run avec IC 95 % (Wilson + design effect de Kish par indicatrice ; bootstrap par grappes pour le kappa) + confusion, VP/FN/FP/VN, ECE, CER/WER du texte corrigé |
| `coding_metrics.csv` | Idem, format table (une ligne par run) |
| `per_item.csv` | Une ligne par (run, item) : prévalences expert/modèle, accord + IC, kappa + IC, sur-correction/sur-détection, biais net, confiance moyenne |
| `per_copy_coding.csv` | Une ligne par (run, copie) : nb d'erreurs expert/modèle, accord, CER/WER du texte corrigé |
| `referral_curve.csv` | Courbe de renvoi humain par run (seuil → taux de renvoi, erreur résiduelle) |
| `verif_examinateur.json` | Vérification de la fidélité du correcteur sur la **transcription de référence** (sans bruit HTR) : accord exact/binaire + kappa, confusion expert × LLM (barème complet 1/3/4/5/9/0), accord par item |

Provenance : runs de mode `correction` (config
`evaluation/configs/correction_dictee2015.yaml`), codes experts
`resultat_dictee_2015.csv` (S3, jamais versionné), grille
`evaluation/configs/grille_dictee_2015.json`.

```bash
# après les runs (SSP Cloud, LLM_BASE_URL + LLM_API_KEY) :
uv run python scripts/coding_metrics.py --base <dossier de travail> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv \
    --out ../website/data

# vérification de fidélité du correcteur (transcription de référence) :
uv run python scripts/verif_examinateur.py --metrics <dossier de \
    travail>/runs/verif_examinateur_metrics.json --export-website ../website/data
```

## Copies (page « Copies ») — hors `website/data/`

La page « Copies » (visionneuse : scan + segmentation + transcription +
correction, copie par copie) repose sur un export **local** dans
`../data_copies/` (**gitignorré** — les scans et transcriptions sont des
données d'élèves mineurs, jamais versionnées, jamais publiées). Sur le site
public, le dossier est absent et la page affiche un message d'aide ; en
local, la page `copies.qmd` synchronise le dossier dans `_site/` au rendu.

Généré par `evaluation/scripts/copies_export.py` :

| Fichier | Contenu |
|---|---|
| `index.json` | Les copies du run de correction + classement (erreurs experts) + copies repères (meilleure / quartiles / médiane / pire) |
| `copy_<id>.json` | Une copie : boîtes de segmentation (Kraken `blla_default`), transcription HTR ligne à ligne (TrOCR), transcription VLM, codes modèle × experts par item, textes corrigé/attendu/référence vote_400 |
| `images/<id>.png` | Scan converti en PNG lisible par le navigateur (TIFF bi-level d'origine) |

```bash
# machine GPU SSP Cloud (--extra htr), après le run de correction :
uv run python scripts/copies_export.py --base <dossier run de correction> \
    --scans <dossier scans> --refs <dossier refs> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv \
    --out ../website/data_copies     # + --no-htr pour un test sans GPU
```

## Provenance

- **Corpus** : dictée 2015 (CM2), sous-échantillon déterministe de
  **40 copies** (graine 0) de l'échantillon `vote_400` (400 copies
  possédant une transcription de référence par vote).
- **Référence** : transcription par vote majoritaire (niveau mot) de trois
  VLM — `qwen3-8-27b`, `gemma4-26b-moe` (lecteur de base),
  `qwen3-6-35b-moe` — produite hors dépôt.
- **Runs** : approche `three_stage` (découpage Kraken → transcription
  TrOCR), 9 combinaisons de la matrice 3 segmentations × 3 transcribeurs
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
