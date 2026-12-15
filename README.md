# Évaluation automatique de dictées manuscrites

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](evaluation/LICENSE)

Collaboration **DEPP × SSP Lab (Insee)** : évaluer la fiabilité d'un **codage
automatique** des items d'une dictée manuscrite d'élèves de primaire
(évaluations CEDRE, CM2), en comparant plusieurs pipelines sur les mêmes
métriques (accord brut, kappa de Cohen, CER/WER).

> 🤖 **Agent IA — commencez par [`AGENTS.md`](AGENTS.md).** Toute reprise de
> ce projet (agent IA ou humain) commence par ce guide : **règle d'or**
> (mise à jour du guide dans le même commit que le code), **journal
> d'avancement** (l'état du projet en continu — lire le « En cours » avant de
> commencer), structure, environnement et commandes, invariants, pièges
> connus. Le lire avant de coder, le mettre à jour avant de terminer.

> ⚠️ **Données** — les copies sont des écritures d'élèves **mineurs**. Aucune
> donnée n'est versionnée dans ce dépôt ni n'en sort : tout reste sur le SSP
> Cloud (S3). La licence MIT ne couvre que le **code**, pas les données
> (détenues par la DEPP, non sous licence ouverte).

## Trois approches comparées

| Approche | Pipeline | Modèles |
|---|---|---|
| `end2end` | un VLM servi lit l'image et code en une passe | VLM (llm.lab) |
| `two_stage` | transcription (VLM) puis codage | VLM (llm.lab) |
| `three_stage` | découpage en lignes (Kraken) → transcription HTR (TrOCR) → codage | locaux (GPU) |

## Structure du dépôt

```
evaluation_dictee_two_step/
├── AGENTS.md            # guide de travail pour les agents IA — à maintenir à jour
├── README.md            # ce fichier
├── .gitignore           # data/ et *.jsonl ignorés (sauf le paquet Python data/
│                        #   et les agrégats du site website/data/)
├── .github/workflows/   # CI : rendu du site + publication GitHub Pages
├── notebooks/           # exploration autonome (sweep Kraken, pipeline v2) — propre venv
├── website/             # site Quarto des résultats (relit website/data/ au rendu)
└── evaluation/          # la partie principale : CLI + bibliothèque
    ├── README.md        # doc détaillée : installer, configurer, exécuter
    ├── pyproject.toml   # projet uv ; extras : htr, finetune, notebooks, website,
    │                    #   tracing, grammar
    ├── .env.example     # gabarit des variables d'environnement
    ├── configs/         # une expérience = un YAML (exemples commentés, dont
    │                    #   correction_dictee2015[.yaml, _three_stage.yaml]) +
    │                    #   comparaison_dictee2015/ (matrice segmenteurs × transcribeurs)
    ├── scripts/         # opencode_chrono.py + scripts de la comparaison dictee-2015
    │                    #   (comparaison_metrics.py, coding_metrics.py)
    └── src/evaluation_dictee/   # code source
```

## Démarrage rapide

```bash
cd evaluation
uv sync --extra htr        # base + torch/transformers/kraken (three_stage, GPU)
uv run evaluation-dictee --list-models
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
```

`--list-models` et `--dry-run` tournent **sans** les extras GPU. Les approches
`end2end` / `two_stage` et le codage `llm` / `hybrid` / `correction` exigent
llm.lab (`LLM_BASE_URL` + `LLM_API_KEY`) ; `three_stage` + `alignment` tourne
en local (GPU).

**Documentation complète** (installation, secrets, options, sorties, design
méthodologique) : [`evaluation/README.md`](evaluation/README.md).

## Annotation manuelle

Le package `evaluation_dictee.annotate` est un outil web local pour annoter les
copies : découpage en lignes + transcription. Produit des données de référence
pour le fine-tuning (segmentation + HTR). Aucune dépendance externe (stdlib +
HTML/JS vanilla).

```bash
cd evaluation
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 --port 8080
# → ouvrir http://localhost:8080
```

Doc détaillée :
[`evaluation/src/evaluation_dictee/annotate/README.md`](evaluation/src/evaluation_dictee/annotate/README.md).

## Site des résultats

Le site Quarto [`website/`](website/) publie les **résultats** : comparaison
segmenteurs × transcribeurs sur la dictée 2015 (3 segmentations
× 3 transcribeurs, 40 copies, référence par vote de 3 VLM) **et le codage
contre les codes experts** (mode `correction` : accord, kappa, rappel,
sur-correction, courbe de renvoi humain, texte corrigé) : méthodologie,
métriques, tableaux et figures, discussion, rapport LaTeX complet.

Les pages **rechargent les agrégats** de `website/data/` au rendu (métriques
agrégées seules — aucune donnée d'élève n'est versionnée) : pour mettre à
jour les chiffres, on réexporte les agrégats et on repousse :

```bash
cd evaluation
uv sync --extra website                      # ipykernel + matplotlib (rendu)
uv run python scripts/comparaison_metrics.py --base <dossier de travail> --out ../website/data
uv run python scripts/coding_metrics.py --base <dossier de travail> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv --out ../website/data
uv run quarto render ../website              # vérification locale
# → push de main : le workflow .github/workflows/site.yml publie sur GitHub Pages
```

## Fine-tuning de la reconnaissance

Le package `evaluation_dictee.finetune` fine-tune TrOCR / Kraken sur Scoledit :
paires ligne/texte par alignement, découpage **par élève** (test figé),
entraînement multi-graines, fidélité aux fautes, intervalles de confiance par
bootstrap des élèves, archivage d'un run. Commandes et réglages :
[`evaluation/src/evaluation_dictee/finetune/README.md`](evaluation/src/evaluation_dictee/finetune/README.md).

## Contribuer

Les conventions de contribution et les bonnes pratiques de code sont décrites
dans [`AGENTS.md`](AGENTS.md) (règle d'or : mettre à jour ce guide à chaque
modification du code). Le code est linté et formaté avec **ruff** :

```bash
cd evaluation
uv run ruff check .    # vérifier le style
uv run ruff format .   # normaliser le formatage
```

## Licence

Code : [MIT](evaluation/LICENSE). Les données (copies scannées, annotations,
codes experts) sont la propriété de la DEPP et ne sont **pas** sous licence
ouverte : tout réemploi hors de ce cadre suppose l'accord de la DEPP.
