# AGENTS.md — Guide de travail pour les agents IA (OpenCode) sur ce dépôt

> ## 🚨 Règle d'or (obligatoire)
> **Ce fichier doit être mis à jour à CHAQUE modification du code.**
> Toute modification (structure, CLI, schéma de config, conventions de données,
> commandes, dépendances) DOIT être accompagnée, **dans le même commit**, d'une
> mise à jour de la section correspondante de ce fichier. Un `AGENTS.md`
> obsolète est considéré comme un **bug** au même titre qu'un crash.

---

## 1. Ce que fait ce projet

Évaluation automatique de dictées manuscrites (élèves de primaire, CM2) —
collaboration **DEPP × SSP Lab (Insee)**. Trois approches comparées sur les
mêmes métriques (accord brut, kappa, CER/WER) :

| approche | pipeline |
|---|---|
| `end2end` | un VLM servi lit l'image et code en une passe |
| `two_stage` | transcription (VLM ou HTR) puis codage |
| `three_stage` | découpage en lignes (Kraken) → transcription HTR (TrOCR) → codage |

**Contrainte cardinale** : les copies sont des écritures d'élèves mineurs.
Aucune donnée n'est versionnée, ne quitte le SSP Cloud, et n'est envoyée à
aucun service externe (seuls les poids de modèles sont téléchargés depuis HF).

## 2. Structure du dépôt

```
evaluation_dictee_two_step/
├── AGENTS.md            ← ce fichier
├── README.md            ← structure + démarrage rapide
├── .gitignore           ← data/ et *.jsonl ignorés (sauf le paquet Python data/)
├── notebooks/           ← exploration autonome (kraken_param_sweep, pipeline v2) :
│                          propre venv `htr-kraken`, sans imports du package
└── evaluation/          ← LA PARTIE PRINCIPALE (toutes les commandes s'y exécutent)
    ├── README.md        ← doc détaillée + section « Comment exécuter le code »
    ├── pyproject.toml   ← projet uv ; extras : htr, notebooks, website, tracing
    ├── .env.example     ← gabarit des variables d'environnement (secrets)
    ├── configs/         ← une expérience = un YAML (3 exemples commentés)
    ├── scripts/opencode_chrono.py   ← garde-fous/chrono des commandes longues (stdlib seule)
    └── src/evaluation_dictee/
        ├── cli.py             ← point d'entrée `evaluation-dictee` (argparse + interactif)
        ├── config.py          ← RunConfig + résolveur (CLI > YAML > défauts) + approche déduite
        ├── registry.py        ← REGISTRE DES MODÈLES + presets de segmentation Kraken
        ├── envfix.py          ← correctifs d'env AVANT tout import torch/kraken
        ├── metrics.py         ← CER/WER strict & tolérant, décomposition SDI
        ├── trace.py           ← Langfuse (no-op silencieux si non configuré)
        ├── data/loaders.py    ← DataAccess : S3 (s3fs) ou local, appariement, TEI→texte
        ├── models/
        │   ├── segment.py     ← KrakenSegmenter (blla recommandé / legacy)
        │   ├── htr.py         ← TrOCRTranscriber (chargement mis en cache)
        │   ├── vision.py      ← ServedVisionModel (API OpenAI-compatible, stdlib)
        │   └── coding.py      ← codage alignment / llm / hybrid
        └── pipeline/runner.py ← PipelineRunner : compose les stages, écrit les sorties
```

## 3. Environnement & commandes

- Python ≥ 3.11, **uv seul** gestionnaire (jamais `pip install` / `conda`).
- Toutes les commandes se font **depuis `evaluation/`** :

```bash
cd evaluation
uv sync [--extra htr]      # base ; +torch/transformers/kraken pour three_stage
uv run evaluation-dictee --list-models
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
```

- `--list-models` et `--dry-run` tournent **sans** les extras GPU.
- `end2end`/`two_stage` et codage `llm`/`hybrid` exigent llm.lab
  (`LLM_BASE_URL` + `LLM_API_KEY`) ; `three_stage` + `alignment` tourne en local (GPU).
- Sorties dans `run.out_dir` (défaut `~/htr_kraken_outputs`) :
  `<run>_predictions.jsonl` (1 ligne/copie), `<run>_metrics.json` (agrégats),
  `<run>_config.yaml` (config résolue). Le nom de run **porte toujours les modèles**
  (deux configs n'écrasent jamais le même checkpoint).

## 4. Architecture (flux de données)

```
evaluation-dictee (cli.py)
  → config.resolve(yaml, cli) → RunConfig validé (approche déduite si omise)
  → PipelineRunner(cfg)
      → DataAccess(dataset, scans, annotations).list_pairs()
          = [(page_id, scan_path, annotation_path), ...]
      → par page : stages selon l'approche → codage → record
  → _finalize : agrégation métriques + écriture JSONL/JSON/YAML
```

- **`registry.py` est la pièce maîtresse** : les modèles ne sont **jamais codés
  en dur** dans le runner ni la CLI, qui ne connaissent que les noms du registre.
  Ajouter un modèle = une entrée dans `REGISTRY` (+ un chargeur dans `models/` si
  nécessaire).
- **Approche déduite** des modèles : `segmenter`+`transcriber` → `three_stage` ;
  `transcriber` seul → `two_stage` ; `vision` seul → `end2end`.
- **`DataAccess`** : un chemin `s3://bucket/préfixe` se lit comme un chemin local
  (s3fs, endpoint `AWS_S3_ENDPOINT`, identifiants injectés sur Onyxia) ; sinon
  chemin local. Racines par défaut dans `data.DATA_ROOTS` ; dépassées par
  `data.scans` / `data.annotations` du YAML.
- **Codage** : `alignment` = déterministe — repli des spans attendues de la grille
  sur la transcription via les opcodes de `SequenceMatcher` (`coding._hyp_span`) ;
  Scoledit n'a pas de grille → métriques de page (CER/WER) via `metrics.evaluate_page`.
- **Métriques** : `norm_strict` (NFC, apostrophes typographiques, espaces) et
  `norm_tolerant` (+ minuscules, sans accents/ponctuation).

## 5. Invariants — ne pas casser

1. **Aucune donnée d'élève versionnée** : ne jamais committer scans, annotations,
   prédictions, `.env`, logs, checkpoints (le `.gitignore` le fait exprès —
   méfiance des motifs larges : le paquet `src/evaluation_dictee/data/` est
   réinclus explicitement).
2. **La transcription n'est jamais corrigée** : les fautes d'élèves doivent être
   lues telles quelles (aucune normalisation orthographique, ni dans les métriques
   ni dans les prompts).
3. **Modèles uniquement via le registre** (pas de HF id ou nom de modèle codé en
   dur ailleurs).
4. **Secrets uniquement en variables d'environnement** (Vault Onyxia ou `.env`) :
   jamais dans le code, le YAML ou un commit.
5. **Une expérience = un YAML** : la config résolue est toujours sauvegardée ;
   un run doit rester reproductible à partir de sa seule config.
6. **Accès aux données via `DataAccess`** (normalisation TIFF bi-level, appariement,
   S3 transparent) — ne pas court-circuiter ce chargeur.
7. **Les données ne quittent jamais le SSP Cloud** (pas de scp/rsync/upload).

## 6. Conventions de données

- Jeux (noms fixes, `config.DATASETS` / `data.DATA_ROOTS`) : `scoledit-cm2`, `dictee-2015`.
- S3 : `s3://projet-production-ecrits-depp/scoledit/{scans,annotation}/CM2` ;
  `s3://projet-production-ecrits-depp/dictee_2015/` (~3 469 copies) +
  `…/resultat_dictee_2015.csv` (codes experts, 83 items/copie).
- **Annotations Scoledit** : fichiers JSON `{"tei": "<fragment TEI>"}` — extraits
  par `data.tei_to_text` (`gap`/`meta`/`figure` supprimés ; `lb`/`p`/`head`/`div`/`ab`
  → retours à la ligne). Appariement scan/annotation **par tige de fichier**.
- Les fichiers « `.png` » sont en réalité des **TIFF bi-level 1 bit** (G4,
  1594×2044) : les accents sont durs à lire (cause connue de désaccords).
- **Grille de la dictée** : `configs/grille_dictee_2015.json` (fournie par la DEPP,
  à placer) — structure `{"items": [{"id", "mot", "fautes": [{"forme", "code"}]}]}`.
  **Absente → les pages sont marquées `uncoded` (ce n'est pas une erreur)** : on ne
  calcule jamais de métriques contre une référence vide.
- **Codes** : complet `0/1/3/4/5/9` = correct / omission / orthographe / grammaire /
  syntaxe / autre ; `simplifiee` = `0/1/9` (3/4/5/9 → 9). `code_complet` conserve
  le code non aplati dans la sortie.

## 7. Pièges connus

- Avertissements Kraken (`Polygonizer failed` en blla, `Too many connected
  components` en legacy) : **non bloquants**, attendus sur l'écriture manuscrite.
- TrOCR est conçu pour des **images d'une seule ligne** (d'où l'étape 1) ;
  batch par `batch_size`, décodage beam search.
- Le traçage Langfuse est un **no-op silencieux** sans clés et ne doit **jamais**
  faire planter un run (les appels sont enveloppés par `PipelineRunner._traced`).
- Les notebooks sont **autonomes** (propre venv Python 3.12, propre accès S3,
  duplique volontairement des fonctions du package pour rester reproductibles
  hors dépôt) : ne pas y chercher de dépendance au package.
- `envfix.prepare_environment()` doit être appelé **avant tout import torch/kraken**
  (C_INCLUDE_PATH vers un Python.h uv-managé ; endpoint S3).
- Python 3.12 recommandé en GPU (kraken/torch ne suivent pas toujours le dernier
  Python).

## 8. Comment vérifier un changement

1. Rapide (sans GPU/S3) :
   `uv run evaluation-dictee --list-models` puis `--dry-run` sur les 3 YAML de `configs/`.
2. De bout en bout sans GPU/S3 : corpus local synthétique (scans PNG + annotations
   JSON `{"tei": …}`) pointé via `data.scans`/`data.annotations` + **monkeypatch des
   classes `KrakenSegmenter` / `TrOCRTranscriber` dans le module
   `evaluation_dictee.pipeline.runner`** (elles y sont importées au niveau module)
   → `PipelineRunner(cfg).run()` ; vérifier `predictions.jsonl`, `metrics.json`,
   `config.yaml`, et le cas `uncoded` (dataset dictee-2015 sans grille).
3. Le run réel (kraken + TrOCR + S3) n'est exécutable que sur une machine GPU du
   SSP Cloud avec `--extra htr`.

## 9. Maintenance de ce fichier

- Toute évolution du code → mise à jour de la section correspondante **dans le même
  commit** (règle d'or en tête de fichier).
- Si une info devient incertaine, la marquer `TODO (date) : …` plutôt que de la
  laisser fausse.
- Si la structure du dépôt change (dossiers, points d'entrée), mettre à jour
  également `README.md` (racine) et `evaluation/README.md` de façon cohérente.
