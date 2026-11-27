# Evaluation automatique de dictée pour des élèves de primaire.

Ce projet est la continuation d'un projet existant fait par 
(Il faut préciser en quoi je me base sur le projet deja existant, demander conseils)

Ce projet est, comme son prédécesseur, une collaboration **DEPP x SSP Lab (Insee)** destiné à tester des méthodes de correction automatiques en particulier, ici, sur la correction de l'évaluation nationale "Repères" pour des élèves de primaire. En particulier, nous traiterons ici dans un premier temps la correction de la dictée.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Les conventions et les décisions du projet précédent ont été conservées.
> **Documentation** — contexte, décisions méthodologiques et conventions :
> [CLAUDE.md](.claude/CLAUDE.md) · [`.claude/rules/`](.claude/rules) · [`docs/decisions.md`](docs/decisions.md) ·
> > [site Quarto](https://inseefrlab.github.io/evaluation_dictee/) (à faire!!!!)


## Description du projet

Observer la possibilité et la fiabilité d'un codage automatique des items d'une
dictée manuscrite, recueillie dans le cadre des évaluations
[**CEDRE**](https://www.education.gouv.fr/depp/cycle-des-evaluations-disciplinaires-realisees-sur-echantillon-cedre-en-fin-d-ecole-et-fin-de-2870).

### La brique principale du projet : l'évaluation des dictées

Deux pipelines sont disponibles pour la prédiction des codes d'évaluation d'une copie scannée, comparées sur les mêmes
métriques (dont *accord brut* et *kappa de cohen*) :

| Approche | Principe | Intérêt |
|---|---|---|
| **end2end** *(défaut)* | un modèle multimodal (VLM) lit l'image et attribue les codes en une seule passe | plus simple, aucune perte d'information entre deux étapes |
| **two step** | la copie est d'abord transcrite en texte par un modèle HTR, puis ce texte est codé par un modèle plus léger (LLM Texte) | isole les erreurs de **lecture** de celles de **jugement** |

Le choix se fait dans la configuration de l'expérience (voir
[Configuration](#configuration)).

### Autres briques du projet

- **Évaluation HTR seule** sur le corpus **Scoledit** (transcriptions humaines, fautes
  d'élèves préservées) : mesure la fidélité de lecture indépendamment du codage, et
  permet donc de savoir si un désaccord vient d'une mauvaise lecture ou d'un mauvais
  jugement.
- **Fine-tuning QLoRA** d'un VLM sur Scoledit (CP→CM2) pour spécialiser la lecture de
  l'écriture manuscrite d'élèves : produit un adaptateur léger (~50-200 Mo) et
  demande un **GPU H100**.



## Installation

### Prérequis

| | Version | Note |
|---|---|---|
| **Python** | ≥ 3.11 | installé par `uv` si absent |
| **[uv](https://docs.astral.sh/uv/)** | ≥ 0.4 | **seul** gestionnaire d'environnement du projet (pas de `pip install` ni de `conda`) |
| Accès **SSP Cloud** | — | S3 (MinIO), llm.lab, Langfuse ; voir [Configuration](#configuration) |
| `quarto` | ≥ 1.10 | uniquement pour rendre le site |
| GPU **H100** | — | uniquement pour le fine-tuning |

`uv` n'est pas installé ? `curl -LsSf https://astral.sh/uv/install.sh | sh`
(déjà présent sur les services *vscode-python* du SSP Cloud).

### Installation du repo et des dépendances du projet

```bash
git clone https://github.com/InseeFrLab/evaluation_dictee.git
cd evaluation_dictee
uv sync            # dépendances + groupe dev + mode éditable (imports evaluation_dictee)
```

Extras optionnels, à la demande :

```bash
uv sync --extra notebooks   # JupyterLab + matplotlib (analyse des résultats)
uv sync --extra website     # noyau Jupyter + matplotlib (rendu Quarto)
uv sync --extra gpu         # torch, transformers, vllm (machines GPU seulement)
```

---

## Exemple minimal

Une fois les accès configurés ([section suivante](#configuration)) :

```bash
uv run scripts/run_benchmark.py --config configs/scoring/dictee_REFERENCE.yaml --limit 5
```

Cinq copies sont codées et comparées à l'expert en quelques minutes. Résultat :
`data/processed/<name>_<modele>_predictions.jsonl`, une ligne par item × copie, et
les métriques d'accord affichées en fin de run.

> Le nom du fichier **porte toujours le modèle** de l'étape 1 (plus celui de l'étape 2
> s'il diffère), que le modèle vienne du YAML ou de `--model-name` : deux modèles
> n'écrasent jamais le même checkpoint et peuvent tourner en parallèle.

Tout est journalisé dans **Langfuse** : une *session* par run, une *trace* par copie
(entrée/sortie + score d'accord), les appels LLM en *générations* imbriquées, et les
métriques agrégées du run en Scores et metadata.



## Données

Les données sont **produites et détenues par la DEPP**, qui les met
à disposition du SSP Lab pour ce projet. Elles ne sont **couvertes ni par la licence
de ce dépôt** ([MIT](LICENSE), qui ne porte que sur le code) **ni par aucune licence
ouverte** : tout réemploi hors de ce cadre suppose l'accord de la DEPP.

**Aucune donnée n'est versionnée dans ce dépôt**, et ce n'est pas négociable : les
copies sont des **écritures d'élèves mineurs**; elles ne quittent jamais le SSP Cloud.

### Origine et accès

| Jeu | Emplacement | Contenu |
|---|---|---|
| **Dictée CM2 2015** - imagettes | `s3://projet-production-ecrits-depp/dictee_2015/` | ~3 469 copies scannées |
| **Dictée CM2 2015** - codes experts | `s3://projet-production-ecrits-depp/resultat_dictee_2015.csv` | *gold standard*, 83 items par copie |
| [**Scoledit**](https://e-calm.huma-num.fr/) (HTR) | `s3://projet-production-ecrits-depp/scoledit/{scans,annotation}/<niveau>/` | transcriptions humaines CP→CM2, fautes préservées |
| **Grille de codage** | [`configs/grille_dictee_2015.json`](configs/grille_dictee_2015.json) | *versionné* : mot attendu + fautes connues, par item |
| **Prédictions exportées** | `$S3_PREDICTIONS_PREFIX` (défaut `…/predictions`) | sorties de run, relues par les notebooks et le site |

Les chemins d'entrée vivent **dans le YAML de chaque expérience**, pas dans `.env` :
un run reste ainsi reproductible à partir de sa seule config. L'accès S3 est
transparent sur Onyxia (identifiants injectés), un chemin `s3://…` se lit comme un
chemin local.

### Format attendu

- Les fichiers `.png` fournis sont en réalité des **TIFF bi-level 1 bit** (compression
  G4, 1594×2044). `src/evaluation_dictee/data/loaders.py` normalise le format en
  entrée : ne pas court-circuiter ce chargeur.
- La binarisation 1 bit détruit les nuances de gris, ce qui rend **les accents
  difficiles à lire** : c'est une cause connue d'une part des désaccords modèle/expert.
- Les annotations sont des **codes**, pas des transcriptions mot à mot. Fine-tuner un
  HTR demande un *ground truth* de transcription séparé (d'où **Scoledit**).



## Configuration

### Configuration des secrets

Tout passe par des **variables d'environnement** : **aucun secret ne doit être ajouté dans le code ni
dans les YAML**. Liste complète et commentée des variables d'environnement : [`.env.example`](.env.example).

| Clé | Requis pour |
|-----|-------------|
| `LLM_BASE_URL`, `LLM_API_KEY` | tout run |
| `LANGFUSE_*` (URL + clés publique et secrète) | traçage des runs |
| `S3_PREDICTIONS_PREFIX` | export des prédictions |
| `MLFLOW_TRACKING_URI` | fine-tuning |

- **Sur le SSP Cloud** : il faut stocker ces valeurs dans le **Vault Onyxia**
  (`Mon compte` → `Vault`), puis référencer le secret au lancement du service : Onyxia
  les injecte dans l'environnement. Les identifiants **S3 sont injectés
  automatiquement**, il n'y a rien à configurer pour le stockage.
- **En local** : `cp .env.example .env`, puis compléter. Ce fichier n'est jamais commité sur GitHub.

### Congiguration d'une expérience (une expérience = un YAML)

Un fichier dans `configs/` décrit une expérience reproductible, rangé par famille
(`scoring/`, `htr/`, `finetune/`). Partir de
[`configs/scoring/dictee_REFERENCE.yaml`](configs/scoring/dictee_REFERENCE.yaml),
exhaustivement commenté ; détails dans [`configs/README.md`](configs/README.md).

| Champ | Rôle |
|-------|------|
| `approach` | `end_to_end` ou `two_stage` |
| `model.name` | modèle servi par llm.lab (ex. `gemma4-26b-moe`) |
| `concurrency` | copies évaluées en parallèle (défaut 8) —> **principal levier de temps mural** |
| `data.limit` | nombre de copies ; `null` = tout le corpus |
| `grid.scheme` | `simplifiee` (1/9/0) ou `complete` (1/3/4/5/9/0) |
