# Evaluation automatique de dictée pour des élèves de primaire.
 
Ce projet reprend les conventions et les décisions du projet précédent
(`InseeFrLab/evaluation_dictee`) et poursuit la collaboration **DEPP × SSP Lab
(Insee)** : il teste des méthodes de codage automatique des items d'une dictée
manuscrite, dans le cadre de l'évaluation nationale « Repères » pour des élèves
de primaire (CM2).
 
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Documentation** — le site Quarto (contexte, décisions méthodologiques et
> conventions) est à venir ; en attendant, ce README et
> [`configs/README.md`](configs/README.md) font référence. Le guide de
> contribution et les bonnes pratiques de code sont dans [`../AGENTS.md`](../AGENTS.md).

## Comment exécuter le code

Tout se lance depuis **ce dossier** (`evaluation/`), avec **uv** comme seul
gestionnaire d'environnement (pas de `pip` ni `conda`) :

```bash
# 0. Se placer dans ce dossier (depuis la racine du dépôt)
cd evaluation

# 1. Dépendances + installation en mode éditable (une fois)
uv sync                  # base (CLI, dry-run, métriques)
uv sync --extra htr      # + torch, transformers, kraken (pipeline three_stage, GPU)
# uv sync --extra finetune   # + peft, datasets, accelerate (fine-tuning TrOCR/Kraken, avec htr)
# uv sync --extra tracing    # + langfuse (traçage ; no-op sans les clés)
# uv sync --extra notebooks  # + JupyterLab + matplotlib
# uv sync --extra grammar    # + onnxruntime, tokenizers, huggingface_hub (typage des fautes GECToR)

# 2. Secrets (hors SSP Cloud) : LLM_BASE_URL, LLM_API_KEY, … — jamais dans le code
cp .env.example .env     # puis compléter ; ou Vault Onyxia sur le SSP Cloud

# 3. Vérifier la découverte, sans rien exécuter
uv run evaluation-dictee --list-models
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run

# 4. Lancer une expérience (pipeline three_stage locale sur Scoledit CM2)
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
```

Les expériences sont décrites par des **YAML** dans [`configs/`](configs/README.md)
(une expérience = un YAML, reproductible) ; les arguments CLI dépassent le YAML.
Le run sauvegarde sa config résolue et écrit dans `out_dir` :
`<run>_predictions.jsonl` (une ligne par copie), `<run>_metrics.json` (agrégats),
`<run>_config.yaml`.

| Besoin | Commande |
|---|---|
| Découvrir les modèles | `evaluation-dictee --list-models` |
| Prévisualiser un plan | `evaluation-dictee --config configs/<exp>.yaml --dry-run` |
| Config interactif (clavier) | `evaluation-dictee` (sans argument, dans un terminal) |
| Dépasser le YAML | `evaluation-dictee --config configs/<exp>.yaml --limit 20 --transcriber trocr-large-fr` |
| Sauvegarder la config résolue | `… --save-config ma_config.yaml` |

> Les approches `end2end` / `two_stage` et le codage `llm`/`hybrid`/`correction`
> exigent llm.lab (`LLM_BASE_URL` + `LLM_API_KEY`) ; la pipeline `three_stage`
> avec `coding.mode: alignment` tourne en local (GPU) et est testable de bout
> en bout.
> Voir [Configuration](#configuration) pour les secrets et les chemins de données.

## Description du projet
 
Observer la possibilité et la fiabilité d'un codage automatique des items d'une
dictée manuscrite, recueillie dans le cadre des évaluations
[**CEDRE**](https://www.education.gouv.fr/depp/cycle-des-evaluations-disciplinaires-realisees-sur-echantillon-cedre-en-fin-d-ecole-et-fin-de-2870).
 
### La brique principale du projet : l'évaluation des dictées
 
Deux pipelines sont disponibles pour la prédiction des codes d'évaluation d'une copie scannée, comparées sur les mêmes
métriques (dont *accord brut* et *kappa de cohen*). Un troisième pipeline, **en 3 étapes**, est en cours de conception
(voir [Pipeline en 3 étapes](#pipeline-en-3-étapes-three_stage--en-projet)) :
 
| Approche | Principe | Intérêt |
|---|---|---|
| **end2end** *(défaut)* | un modèle multimodal (VLM) lit l'image et attribue les codes en une seule passe | plus simple, aucune perte d'information entre deux étapes |
| **two step** | la copie est d'abord transcrite en texte par un modèle HTR, puis ce texte est codé par un modèle plus léger (LLM Texte) | isole les erreurs de **lecture** de celles de **jugement** |
| **three stage** *(en projet)* | la copie est découpée en lignes, chaque ligne est transcrite par un modèle HTR de type TrOCR, puis les items sont codés à partir de la transcription | isole en plus les erreurs de **découpage** ; chaque étape est évaluable séparément ; transcription fidèle (fautes d'élèves préservées) |
 
Le choix se fait dans la configuration de l'expérience (voir
[Configuration](#configuration)).
 
### Pipeline en 3 étapes (`three_stage`) — en projet
 
```mermaid
flowchart LR
    A[Copie scannée] --> B["1. Découpage en lignes"]
    B --> C["2. Transcription<br/>(HTR, ligne par ligne)"]
    C --> D["3. Correction<br/>(codage des items)"]
    D --> E[Codes par item]
```
 
> **Vocabulaire.** Dans ce projet, « correction » désigne la correction au sens de la DEPP :
> attribuer un code à chaque item. La transcription n'est **jamais** corrigée ni réécrite : les
> fautes des élèves doivent être lues telles quelles pour pouvoir être détectées et codées.
 
Tous les modèles de cette pipeline sont **exécutés localement** (SSP Cloud) : les copies, qui sont des
écritures d'élèves mineurs, ne sont envoyées à aucun service externe. Seuls les poids des modèles sont
téléchargés depuis le Hugging Face Hub.
 
#### Étape 1 — Découpage en lignes
 
Les modèles de détection de lignes repèrent des formes de lignes sur la page : ils sont peu sensibles à la
langue (un modèle entraîné sur des archives nordiques reste utilisable en français). Ce qui compte, c'est le
style du document. Les candidats ci-dessous sont **tous entraînés sur des documents historiques**, pas sur des
cahiers d'élèves : leurs performances sur nos copies sont à mesurer, et un fine-tuning est à prévoir si elles sont insuffisantes.
 
| Modèle (Hugging Face) | Type | Remarques |
|---|---|---|
| `Kansallisarkisto/rfdetr_textline_textregion_detection_model` | RF-DETR (segmentation d'instances) | **premier candidat** : détecte régions de texte et lignes en une passe ; précision ≈ 0,98 et rappel ≈ 0,94 sur les lignes, annoncés par les auteurs sur leurs manuscrits historiques (non transférables tels quels) |
| `Riksarkivet/rtmdet_regions` + `Riksarkivet/rtmdet_lines` | RTMDet, deux modèles | schéma « régions puis lignes dans chaque région » ; démo disponible (Space `Riksarkivet/htr_demo`) |
| `Teklia/doc-ufcn-norhand-v1-line` | Doc-UFCN | utilisable via la bibliothèque Doc-UFCN ; entraîné sur un corpus spécifique (NorHand) |
| Kraken (segmentation BLLA), hors Hugging Face | référence du domaine | solution de repli si les modèles ci-dessus échouent |
 
Points d'attention :
 
- **Régions avant lignes** : détecter d'abord la zone de dictée (hors consignes imprimées, en-têtes, annotations) réduit les erreurs de lignes.
- **Images binarisées** : les scans sont des TIFF 1 bit (voir [Format attendu](#format-attendu)) alors que ces modèles ont été entraînés sur des images en niveaux de gris ou en couleur. À tester explicitement.
- **Ordre de lecture** : il doit être reconstitué de façon fiable, car la transcription finale est la concaténation des lignes.
#### Étape 2 — Transcription (HTR ligne par ligne)
 
TrOCR est conçu pour des **images d'une seule ligne** : c'est la raison d'être de l'étape 1.
 
| Modèle (Hugging Face) | Remarques |
|---|---|
| `agomberto/trocr-large-handwritten-fr` | **candidat principal pour le français** : adaptation de TrOCR large, d'abord sur 70 000 lignes générées, puis sur des jeux manuscrits (recensement français, archives) ; CER ≈ 0,094 annoncé par les auteurs sur leur test, présenté comme une preuve de concept |
| `personalizedrefrigerator/trocr-small-fr` | version small fine-tunée sur un jeu personnalisé ; CER ≈ 0,014 annoncé sur son propre jeu d'évaluation (**non comparable** au précédent) |
| `microsoft/trocr-large-handwritten` | modèle d'origine (anglais, IAM) : point de départ possible pour un fine-tuning sur Scoledit |
 
Points d'attention :
 
- **Domaine** : les modèles français ci-dessus viennent surtout de documents d'archives ; l'écriture d'élèves de primaire (CP→CM2) est très différente. Le **fine-tuning sur Scoledit** est la piste principale (voir [Autres briques](#autres-briques-du-projet)).
- **Fidélité aux fautes** : un modèle de transcription peut « corriger » silencieusement une faute d'élève (écrire « elles mangent » alors que l'élève a écrit « elles mange »). Ce comportement est **bloquant pour la détection de fautes** et doit être mesuré spécifiquement (voir [Évaluation des modules](#évaluation-des-modules)).
- **Confiance** : exposer un score de confiance par mot ou par ligne permet de distinguer une erreur de lecture d'une vraie faute d'élève, et de signaler les passages à relire.
- **Baselines pleine page** : les VLM déjà utilisés dans l'approche `end2end` servent de point de comparaison ; d'autres modèles OCR « vision-langage » (PaddleOCR-VL, dots.ocr, Qwen3-VL) peuvent être testés, sachant que leurs benchmarks publics portent surtout sur du texte imprimé.
#### Étape 3 — Correction (codage des items)
 
La dictée est **la même pour tous les élèves** : le texte attendu est connu. Cela permet d'éviter un « détecteur de fautes » généraliste et de s'appuyer sur la grille de codage, qui contient le mot attendu et les fautes connues par item. La grille officielle DEPP est versionnée dans `configs/grille_dictee_2015.json` (schéma `attendu` / `ex_lexicale` / `ex_grammaticale` / `ex_les_deux`, normalisé vers le format interne `mot` / `fautes` par `models.normalize_grid`) ; sans elle, les runs sur la dictée 2015 ne produisent pas de codes (les pages sont marquées `uncoded`) :
  
1. **Alignement** de la transcription (lignes concaténées dans l'ordre de lecture) sur le texte de référence de la dictée.
2. **Extraction** du segment transcrit correspondant à chaque item.
3. **Codage** de l'item en le comparant au mot attendu et aux fautes connues de la grille.
Quatre modes sont envisagés (paramètre `coding.mode`) :
  
| Mode | Principe | Intérêt / limite |
|---|---|---|
| `alignment` | alignement + règles de comparaison à la grille | déterministe, reproductible, rapide ; peut être mis en échec par un mauvais alignement ou par des fautes hors grille |
| `llm` | un LLM texte reçoit la transcription et la grille, et renvoie les codes | plus souple sur les cas ambigus ; moins reproductible, risque de jugement erroné |
| `hybrid` | règles pour les cas non ambigus, LLM pour le reste | compromis ; plus complexe à évaluer |
| `correction` | un LLM texte joue le **correcteur expert** : code (convention experts 1/9/0), correction (forme attendue) et **confiance** par item ; le texte corrigé est une sortie du codage (la transcription d'origine est conservée) | le plus proche du travail de la DEPP ; permet la courbe de renvoi humain (confiance) et la mesure du texte corrigé (CER/WER) |
  
Les items dont la lecture est incertaine (faible confiance de l'étape 2) peuvent être signalés à part, pour ne pas confondre erreur de lecture et faute de l'élève.

**Mesure contre les codes experts** (après les runs, sans toucher aux copies) :

```bash
uv run python scripts/coding_metrics.py --base <dossier runs> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv
# → <base>/results/ (agrégats par run/item/copie + courbe de renvoi)
# export pour le site (page « Codage ») :
uv run python scripts/coding_metrics.py --base <dossier runs> --experts <…> --out ../website/data
```

Métriques : accord brut, kappa de Cohen, F1 pondéré, rappel/précision,
sur-correction (1 − rappel), sur-détection (lecture binaire : erreur ⟺ code ≠
« 1 »), ECE, courbe de renvoi humain, CER/WER du texte corrigé — avec les
intervalles de confiance du site public (Wilson + design effect de Kish par
indicatrice, bootstrap par grappes pour le kappa). Formules et conventions :
`src/evaluation_dictee/coding_metrics.py` et la page [Évaluation &
métriques](https://inseefrlab.github.io/evaluation_dictee/) du site public.
 
### Autres briques du projet
 
- **Évaluation HTR seule** sur le corpus **Scoledit** (transcriptions humaines, fautes
  d'élèves préservées) : mesure la fidélité de lecture indépendamment du codage, et
  permet donc de savoir si un désaccord vient d'une mauvaise lecture ou d'un mauvais
  jugement.
- **Fine-tuning QLoRA** d'un VLM sur Scoledit (CP→CM2) pour spécialiser la lecture de
  l'écriture manuscrite d'élèves : produit un adaptateur léger (~50-200 Mo) et
  demande un **GPU H100**.
- **Fine-tuning de TrOCR / Kraken** sur Scoledit (CP→CM2) pour la pipeline `three_stage` :
  implémenté dans le package `src/evaluation_dictee/finetune/` (paires ligne/texte par
  alignement, découpage **par élève** avec test figé, entraînement multi-graines,
  fidélité aux fautes, IC par bootstrap des élèves, archivage d'un run) — doc et
  commandes : [`src/evaluation_dictee/finetune/README.md`](src/evaluation_dictee/finetune/README.md).
- **Évaluation du découpage en lignes** : mesure de la qualité de la segmentation et de son impact sur la transcription (voir [Évaluation des modules](#évaluation-des-modules)).
## Évaluation des modules
 
Chaque module est évalué avec **sa propre vérité terrain**, puis la pipeline est évaluée de bout en bout.
Des expériences « oracle » permettent ensuite de localiser l'origine des erreurs.
 
### Métriques par module
 
| Module | Vérité terrain | Métriques principales | Données |
|---|---|---|---|
| **1. Découpage en lignes** | lignes annotées à la main (polygones ou boîtes) | précision / rappel des lignes détectées (IoU ≥ 0,5) et mAP ; taux de lignes **fusionnées** ou **coupées** ; exactitude de l'**ordre de lecture** ; impact aval : écart de CER entre segmentation automatique et segmentation manuelle | échantillon de dictées 2015 annoté (à produire) ; Scoledit si des lignes y sont disponibles |
| **2. Transcription** | transcriptions humaines, fautes préservées | **CER** et **WER** avec détail substitutions / insertions / suppressions (`jiwer`, `evaluate`) ; CER par type de caractère (accents, majuscules, ponctuation) ; taux de lignes erronées ; **fidélité aux fautes** (voir ci-dessous) ; calibration de la confiance | Scoledit (CP→CM2) ; échantillon de dictée 2015 transcrit à la main |
| **3. Correction (codage)** | codes experts (83 items par copie) | **accord brut** et **kappa de Cohen** (déjà utilisés), par item et par code ; matrice de confusion ; F1 macro par code | dictée CM2 2015 |
| **Pipeline complète** | codes experts | accord brut et kappa, comparés à `end2end` et `two step` ; temps d'exécution ; coût | dictée CM2 2015 |
 
Détails utiles :
 
- **CER / WER** : le CER est plus parlant pour l'écriture manuscrite (une lettre fausse ne rend pas tout le mot faux) ; le WER donne une idée de la lisibilité du texte obtenu. Les deux peuvent dépasser 100 % en cas d'insertions massives (texte inventé ou répété), d'où l'intérêt du détail substitutions / insertions / suppressions.
- **Fidélité aux fautes** : sur Scoledit, pour les mots où la transcription humaine s'écarte de l'orthographe standard, on mesure (a) la proportion de **fautes d'élèves conservées** par le modèle, et (b) le taux de **fausses corrections** (le modèle écrit la forme correcte alors que l'élève a écrit une faute). C'est la métrique la plus importante pour ce projet, car un HTR qui corrige efface la matière à coder.
- **Calibration de la confiance** : vérifier qu'une confiance basse correspond bien à un CER plus élevé (CER par tranche de confiance), pour pouvoir s'appuyer dessus afin de signaler les items à relire.
- **Distribution des erreurs** : en plus des moyennes, regarder médiane, percentiles et pires cas, par niveau scolaire (CP→CM2) et par écriture.
### Expériences « oracle » : localiser l'origine d'un désaccord
 
| Entrée de l'étape 3 | Ce qui est mesuré |
|---|---|
| transcription **humaine** | erreur de **jugement** seule (plafond de l'étape 3) |
| lignes **manuelles** + transcription automatique | erreur de **lecture** seule |
| découpage **automatique** + transcription automatique | pipeline complète |
 
L'écart entre deux lignes consécutives du tableau mesure la perte due à l'étape correspondante. Ces expériences
nécessitent un échantillon de dictées 2015 transcrit et découpé à la main (quelques dizaines de copies suffisent pour un premier ordre de grandeur).
 
### Précautions méthodologiques
 
- **Normalisation** : fixer à l'avance les règles de comparaison (casse, ponctuation, espaces multiples) et les appliquer de la même façon à la référence et à la prédiction. **Aucune normalisation orthographique** : les fautes d'élèves doivent être préservées.
- **Découpage des jeux de données** : séparer apprentissage et test **par élève** (pas seulement par ligne), sinon les performances sont surestimées sur des écritures jamais vues.
- **Décalage de domaine** : Scoledit et la dictée CM2 2015 n'ont pas la même distribution (supports, scans, consignes). Les scores sur Scoledit ne se transfèrent pas tels quels ; d'où l'intérêt de l'échantillon transcrit de la dictée 2015.
- **Qualité d'image** : la binarisation 1 bit dégrade la lecture des accents ; analyser séparément les erreurs liées aux accents.
- **Incertitude** : les items d'une même copie ne sont pas indépendants. Calculer les intervalles de confiance par **rééchantillonnage des copies** (bootstrap).
- **Plafond humain** : si une double correction experte est disponible sur un échantillon, l'accord entre experts donne le niveau maximal raisonnable à viser pour le kappa.
- **Traçabilité** : une *trace* Langfuse par copie, avec une étape imbriquée par module (découpage, transcription, codage), pour retrouver l'étape fautive d'un cas particulier.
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
git clone https://github.com/loumock/evaluation_dictee_two_step.git
cd evaluation_dictee_two_step/evaluation   # le code est dans ce sous-dossier
uv sync            # dépendances + groupe dev + mode éditable (imports evaluation_dictee)
```
 
Extras optionnels, à la demande :

```bash
uv sync --extra htr         # torch, transformers, kraken (three_stage, machines GPU)
uv sync --extra finetune    # peft, datasets, accelerate (fine-tuning TrOCR/Kraken, avec htr)
uv sync --extra notebooks   # JupyterLab + matplotlib (analyse des résultats)
uv sync --extra website     # matplotlib (rendu Quarto)
uv sync --extra tracing     # langfuse (traçage ; no-op sans les clés)
uv sync --extra grammar     # onnxruntime, tokenizers, huggingface_hub (typage des fautes GECToR)
```
 
> **Pipeline `three_stage`** : l'extra `--extra htr` (torch, transformers,
> kraken) couvre les modèles de découpage et d'HTR ; les bibliothèques propres
> d'autres segmenteurs (RF-DETR, RTMDet) seront ajoutées à ce même extra au
> fil de l'implémentation.
 
---
 
## Point d'entrée : `evaluation-dictee`

Toutes les expériences se lancent depuis un **unique point d'entrée**, `main`
: il résout une configuration (YAML de base + overrides CLI), la passe à un
**runner de pipeline** composé de stages interchangeables, et les modèles ne
sont jamais codés en dur — ils vivent dans un **registre**
(`src/evaluation_dictee/registry.py`).

```
evaluation-dictee (CLI + interactif)
        │  ConfigResolver (YAML + CLI)
        ▼
     RunConfig (approach, dataset, modèles, codage, limit, …)
        │
        ├──► Registre des modèles (vision / transcriber / segmenter)
        └──► PipelineRunner (stages composés selon l'approche)
                   segmentation → transcription → codage → métriques/export
```

### Lancer une expérience

```bash
uv sync --extra htr                 # une fois : dépendances + mode éditable

# Découverte, sans exécuter
evaluation-dictee --list-models
evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run

# Mode interactif (prompts au clavier ; auto si lancé sans argument dans un terminal)
evaluation-dictee

# CLI : choix du segmenteur, du transcripteur et du nombre de résultats
evaluation-dictee --approach three_stage --segmenter kraken-blla \
    --segment-preset blla_default --transcriber trocr-large-en --limit 20

# YAML de base + override CLI (le CLI dépasse le YAML)
evaluation-dictee --config configs/three_stage_scoledit.yaml --transcriber trocr-large-fr
```

L'approche est **déduite des modèles choisis** si `--approach` est omis
(`segmenter` + `transcriber` → `three_stage`, `transcriber` seul → `two_stage`,
`vision` seul → `end2end`). Chaque run **sauvegarde sa config résolue** en
YAML (`--save-config`, ou automatiquement dans le dossier de sortie) : une
expérience = un YAML, reproductible.

| Option | Valeurs | Rôle |
|---|---|---|
| `--approach` | `end2end` / `two_stage` / `three_stage` | quelle pipeline (sinon déduite) |
| `--dataset` | `scoledit-cm2` / `dictee-2015` | jeu de données |
| `--vision-model` | `qwen3-vl`, `paddleocr-vl` | VLM servi (end2end / two_stage) |
| `--segmenter` | `kraken-blla`, `kraken-legacy` | étape 1 (three_stage) |
| `--segment-preset` | `blla_default`, `blla_mask_off`, … | preset Kraken (résultat du sweep) |
| `--transcriber` | `trocr-large-en/fr`, `trocr-small-fr` | HTR (two_stage / three_stage) |
| `--coding-mode` | `alignment` / `llm` / `hybrid` / `correction` | étape 3 |
| `--coding-model` | nom du LLM servi | si `coding-mode` = `llm`/`hybrid`/`correction` |
| `--grid-scheme` | `simplifiee` / `complete` | schéma de la grille |
| `--limit` | entier (0 = tout) | **nombre de résultats à traiter** |
| `--seed`, `--device`, `--concurrency`, `--out-dir` | | reproductibilité / exécution |
| `--config`, `--save-config` | YAML | base / dump résolu |
| `--list-models`, `--dry-run`, `--interactive` | | découverte / prévisualisation |

> Les approches `end2end` / `two_stage` et le codage `llm`/`hybrid`/`correction`
> nécessitent **llm.lab** (`LLM_BASE_URL` + `LLM_API_KEY`, voir [Configuration](#configuration)) ;
> la pipeline `three_stage` avec `coding-mode alignment` tourne **en local**
> (GPU) et est celle qui est testable de bout en bout aujourd'hui.

### Architecture du code

```
src/evaluation_dictee/
├── cli.py            # point d'entrée : argparse + mode interactif
├── config.py         # RunConfig + résolveur (YAML + CLI) + approche déduite
├── registry.py       # registre des modèles + presets de segmentation
├── envfix.py         # correctifs d'env avant torch (C_INCLUDE_PATH, S3)
├── metrics.py        # CER/WER strict & tolérant, décomposition des erreurs
├── trace.py          # Langfuse (no-op si non configuré)
├── data/loaders.py   # S3 transparent, références TEI, appariement
├── models/
│   ├── segment.py    # Kraken (BLLA/legacy), presets
│   ├── htr.py        # TrOCR (chargement en cache)
│   ├── vision.py     # VLM servi (API OpenAI-compatible, stdlib)
│   └── coding.py     # codage alignment / llm / hybrid / correction
├── coding_metrics.py # métriques de codage (kappa, Wilson+deff, bootstrap)
└── pipeline/runner.py# compose les stages selon l'approche, écrit les sorties
```

Ajouter un modèle = ajouter une entrée dans `registry.py` (et un chargeur si
nécessaire) : le runner et la CLI ne changent pas.

### Exemple minimal

Une fois les accès configurés ([section suivante](#configuration)) :

```bash
evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
```

Cinq copies sont découpées (Kraken), transcrites (TrOCR) et évaluées (CER/WER)
en quelques minutes. Résultat, dans le dossier de sortie :
`<run>_predictions.jsonl` (une ligne par copie, métriques par page) et
`<run>_metrics.json` (agrégats), plus la config résolue `<run>_config.yaml`.

> Le nom du fichier **porte toujours les modèles** (segmenteur + transcripteur),
> que ceux-ci viennent du YAML ou de la CLI : deux configurations n'écrasent
> jamais le même checkpoint et peuvent tourner en parallèle.

Tout est journalisé dans **Langfuse** : une *session* par run, une *trace* par
copie, les étapes imbriquées par module, et les métriques agrégées du run en
metadata (si les clés sont configurées ; sinon le traçage est un no-op).
 
 
 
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
| **Grille de codage** | `configs/grille_dictee_2015.json` (versionnée, schéma DEPP) | mot attendu + fautes connues, par item ; 83 items ; schéma officiel `{"id", "attendu", "type", "ex_lexicale", "ex_grammaticale", "ex_les_deux"}`, normalisé vers `{"id", "mot", "fautes": [{"forme", "code"}]}` par `models.normalize_grid` |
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
- **Pour la pipeline `three_stage`**, deux vérités terrain supplémentaires sont nécessaires pour évaluer les étapes 1 et 2 sur la dictée 2015 : des **lignes annotées** et des **transcriptions manuelles** sur un échantillon de copies (voir [Évaluation des modules](#évaluation-des-modules)). Ces fichiers sont des données d'élèves : mêmes règles de stockage que ci-dessus (SSP Cloud uniquement, jamais dans le dépôt).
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
### Configuration d'une expérience (une expérience = un YAML)

Un fichier dans `configs/` décrit une expérience reproductible, commentée ;
liste dans [`configs/README.md`](configs/README.md). Le nom des modèles est
celui du registre (`evaluation-dictee --list-models`) ; les arguments CLI
dépassent les valeurs du YAML.

| Champ | Rôle |
|-------|------|
| `approach` | `end2end`, `two_stage` ou `three_stage` |
| `vision.model` | VLM servi (end2end / two_stage), ex. `qwen3-vl` |
| `segmentation.model` / `segmentation.preset` | segmenteur + preset Kraken (three_stage) |
| `htr.model` | transcripteur HTR (two_stage / three_stage), ex. `trocr-large-fr` |
| `coding.mode` | `alignment` / `llm` / `hybrid` / `correction` |
| `coding.model` | LLM servi si `coding.mode` = `llm` / `hybrid` / `correction` |
| `grid.scheme` | `simplifiee` (3 codes) ou `complete` (6 codes) ; la signification des codes suit la convention du mode (locale 0/1/9 pour `alignment` ; experts 1/9/0 pour `correction`) |
| `data.limit` | nombre de pages ; `null` = tout le corpus |
| `data.scans` / `data.annotations` | chemins des données (S3 ou local) ; sinon racines par défaut du jeu |
| `run.device` / `run.concurrency` / `run.out_dir` / `run.run_name` | exécution et sorties |

Exemple complet (`configs/three_stage_scoledit.yaml`) :

```yaml
approach: three_stage
dataset: scoledit-cm2

segmentation:                # étape 1 — découpage en lignes
  model: kraken-blla
  preset: blla_default

htr:                         # étape 2 — transcription HTR ligne à ligne
  model: trocr-large-en      # trocr-large-fr = candidat principal français

coding:                      # étape 3 — codage
  mode: alignment            # alignment (déterministe) | llm | hybrid | correction

grid:
  scheme: simplifiee         # simplifiee (3 codes) | complete (6 codes)

data:
  limit: 10                  # null = tout le corpus
  seed: 0
  # scans: s3://projet-production-ecrits-depp/scoledit/scans/CM2        # défaut du jeu
  # annotations: s3://projet-production-ecrits-depp/scoledit/annotation/CM2

run:
  device: auto               # auto | cuda | cpu
  concurrency: 1
  out_dir: ~/htr_kraken_outputs
  run_name: three_stage_scoledit
```
 
