# Fine-tuning de TrOCR / Kraken sur les données du projet

Ce package (`src/evaluation_dictee/finetune/`) implémente le workflow de
fine-tuning de la **reconnaissance** (étape 2 de `three_stage`) et, en
repli, de la **segmentation** (étape 1). Les réglages proviennent de scripts
publiés par la communauté et des doc Kraken : ce sont des **points de
départ à valider sur nos données**, pas des recommandations officielles.

## Objectif et invariants

Le levier principal : le CER ligne à ligne actuel (0,3 à 0,5) est trop haut
pour que le codage automatique soit fiable. On fine-tune donc l'HTR, dans cet
ordre (le moins coûteux d'abord) :

1. **TrOCR (reconnaissance)** — le plus gros levier ;
2. **Kraken (reconnaissance CTC)** — alternative, souvent plus fidèle aux fautes ;
3. **Kraken (segmentation)** — seulement si le découpage reste le goulot.

Invariants (non négociables) :

- **Les fautes d'élèves sont conservées** : aucune normalisation
  orthographique, à l'entraînement comme à l'évaluation. Un HTR qui
  « corrige » silencieusement une faute efface la matière à coder.
- **Découpage par élève** (`student_id`), jamais par page ni par ligne ; les
  deux faces a/b d'une copie restent du même côté.
- **Le jeu de test est figé avant tout essai** : on ne règle rien dessus.
- **NFC partout** (entraînement ET évaluation).
- **Une modification à la fois**, et **au moins 3 graines** pour distinguer
  un vrai gain du hasard.
- **Les données ne quittent jamais le SSP Cloud** ; aucun poids d'élève
  n'est versionné (le `.gitignore` le fait exprès).

## Environnement

Depuis `evaluation/` :

```bash
uv sync --extra htr --extra finetune   # torch/transformers/kraken + peft/datasets/accelerate
```

## Ordre de travail (commandes)

```bash
cd evaluation
OUT=~/htr_kraken_outputs/finetune

# 0. Construire les paires ligne/texte par alignement (le goulot du projet).
#    Ne pas se limiter aux pages au bon nombre de lignes : l'alignement
#    tolère fusions/coupures et ne garde que les paires sous un seuil de CER.
uv run python -m evaluation_dictee.finetune.run_benchmark build-pairs \
    --dataset scoledit-cm2 --segmenter kraken-blla --transcriber trocr-large-fr \
    --max-cer 0.3 --out $OUT/pairs

#    → VÉRIFIER À LA MAIN un échantillon de paires (en local, sans coller de
#      texte d'élève) avant d'entraîner. Mieux : corriger quelques dizaines
#      de pages dans eScriptorium.

# 1. Découper PAR ÉLÈVE. Le test est figé (splits.json) : ne rien régler dessus.
uv run python -m evaluation_dictee.finetune.run_benchmark split \
    --pairs $OUT/pairs --out $OUT/splits --test-frac 0.2 --val-frac 0.1 --seed 0

# 2. Mesurer le modèle de départ sur le test, AVANT de toucher à quoi que ce soit.
uv run python -m evaluation_dictee.finetune.run_benchmark baseline \
    --base trocr-large-fr --test $OUT/splits/test --out $OUT/eval/baseline.json

# 3. Fine-tuner TrOCR (LoRA d'abord, plus rapide), 3 graines, test figé.
uv run python -m evaluation_dictee.finetune.run_benchmark trocr \
    --base trocr-large-fr --mode lora \
    --train $OUT/splits/train --val $OUT/splits/val --test $OUT/splits/test \
    --lr 2e-5 --epochs 5 --seeds 0 1 2 --out $OUT

# 4. Comparer à Kraken CTC (modèle de base : catalogue HTR-United, alphabet proche).
uv run python -m evaluation_dictee.finetune.run_benchmark kraken \
    --base <modele_base.safetensors> --resize new \
    --train $OUT/splits/train --val $OUT/splits/val --test $OUT/splits/test \
    --epochs 40 --min-epochs 20 --seeds 0 1 2 --out $OUT

# 5. Revenir à la segmentation seulement si le découpage reste mauvais
#    (mesurer l'écart de CER segmentation auto vs manuelle, cf. README racine).
```

Chaque run produit un dossier horodaté dans `$OUT/runs/<run>/` avec
`config.yaml`, `metrics.json`, `git_commit.txt` et `weights/` : tout est
reproductible et traçable.

## TrOCR — réglages à vérifier (points de départ)

| Réglage | Valeur | Pourquoi |
|---|---|---|
| `decoder_start_token_id` | jeton `cls` du tokenizer | convention des scripts publiés |
| `pad_token_id` | jeton padding du tokenizer | idem |
| `eos_token_id` | séparateur du tokenizer | idem |
| taille du vocabulaire | ajustée au décodeur (`resize_token_embeddings`) | idem |
| labels : positions de padding | mises à **-100** (ignorées par la perte) | convention Hugging Face ; avant de décoder les labels pour le CER, on remet -100 → pad |
| taux d'apprentissage | **1e-5 à 3e-5** (full fine-tuning, quelques milliers de lignes) | un script complet publié utilise 1,41e-5 ; un script LoRA 1e-4 + cosinus + accum 2. Trop fort = « désapprentissage » des accents |
| mémoire | ~2,2 Go (large) ; `gradient_checkpointing` + arrêt anticipé ; `--load-in-4bit` (bitsandbytes) ou version base si le GPU manque | |
| **génération** | **`no_repeat_ngram_size=0`, `length_penalty=1.0`, `max_length=64`** | les configs publiées portent `no_repeat_ngram_size=3` / `length_penalty=2.0` : un n-gram de 3 interdit des répétitions légitimes et peut **fausser** des lignes de dictée. `trocr.eval` affiche le `generation_config` **avant** de générer, puis impose les valeurs ci-dessus |
| beam search | comparer `num_beams=1` et `num_beams=4` sur la fidélité | hypothèse à tester, pas un résultat établi |
| augmentations | légères : rotations/cisaillements, contraste, flou, JPEG | pas de retournement ni de déformation qui change la forme des lettres |

Entraîner sur des lignes qui contiennent les **vraies fautes** est déjà la
principale protection de la fidélité.

## Kraken — réglages (v7, `ketos`)

- **Format path mode** : `line_NNNNNN.png` + `line_NNNNNN.gt.txt` (une ligne
  par image) ; un **manifeste `.lst` par split** — le découpage par élève se
  respecte ainsi naturellement. (Kraken 7 n'a plus `--fixed-splits` ; en
  5.x il fallait le metadata des PAGE XML.)
- **Compilation binaire** (`--compile`) : accélère l'entraînement, +30 % de
  taille ; optionnelle.
- **Fine-tuning** : `--load <base> --resize new` (le réseau oublie vite les
  étiquettes absentes du nouveau jeu ; `union` ajoute sans retirer, `new`
  recrée la couche exactement sur le jeu d'entraînement — recommandé en
  fine-tuning). Le modèle de base doit avoir un **alphabet proche** (français,
  accents) : catalogue **HTR-United**.
- **Durée** : `--min-epochs 20` minimum, sinon l'arrêt anticipé coupe trop tôt.
- **Petit jeu** : `--freeze-backbone N` (geler le tronc commun pendant les N
  premiers samples) pour éviter le désapprentissage.
- **Normalisation** : `-u NFC` à l'entraînement ET au test.
- **Évaluation** : `ketos test -m <poids> -e test.lst` (CER/WER) ; la sortie
  brute est archivée dans le log du run.

## Évaluation et suivi

- **Mesures** : CER et WER stricts (`metrics.norm_strict`), CER par élève avec
  **intervalle de confiance par bootstrap des élèves** (pas des lignes — elles
  ne sont pas indépendantes), et **fidélité aux fautes** :
  - `faults_preserved` : la prédiction garde l'écart de la référence ;
  - `false_corrections` : la référence contient une faute, la prédiction écrit
    la forme standard.
  La fidélité exige une référence **corrigée** (orthographe standard) par
  ligne — TODO (2026-12-07) : définir la source (version normalisée de
  Scoledit) et le format `corrected.jsonl` attendu par `trocr.eval --corrected`.
- **20 pires lignes** : `trocr.eval` les sort dans le JSON de sortie pour
  analyse manuelle (en local, sans coller de texte d'élève).
- **CER par niveau (CP→CM2)** : TODO (2026-12-07) — dériver le niveau de
  l'annuaire du chemin de scan (`…/scoledit/scans/<niveau>/…`) et l'ajouter
  au `meta` des paires, pour l'agrégation par niveau.

## Pièges fréquents

1. **Fuite de données** : les deux faces a/b d'un même élève des deux côtés
   du découpage — `derive_student_id` (`splits.py`) est le point de passage
   unique : l'adapter au format réel du corpus (TODO : confirmer l'extraction
   du `student_id` depuis le nom de fichier).
2. **Réutiliser pour l'évaluation des pages qui ont servi à construire
   l'appariement** : le test est figé à l'étape 1, avant tout essai.
3. **Règles de normalisation différentes entre entraînement et test** :
   NFC partout, même politique de transcription (fautes conservées, gap,
   ratures, césures). Avant d'ajouter des données externes, vérifier leur
   politique de transcription : un mélange dégrade le modèle.
4. **Taux d'apprentissage trop fort** : le modèle « désapprend » les accents
   du français. Remède : baisser le LR, ou mélanger un peu de RIMES (rejeu)
   à Scoledit.
5. **Réutiliser un jeu d'appariement déjà « mangé »** par l'entraînement :
   si l'appariement a été fait avec un modèle déjà entraîné sur une partie des
   pages, biais circulaire — reconstruire l'appariement avec le modèle de base.

## Modules

| Module | Rôle |
|---|---|
| `normalize.py` | politique de transcription unique (NFC, fautes conservées) |
| `pairs.py` | appariement ligne/texte par alignement (CER sous seuil) + persistance |
| `splits.py` | découpage par élève (test figé, anti-fuite a/b) |
| `fidelity.py` | fidélité aux fautes + bootstrap par élève |
| `archive.py` | archivage d'un run (poids, config, commit, graine, métriques) |
| `trocr/` | dataset, entraînement (lora/full), évaluation (génération corrigée) |
| `kraken/` | path mode + manifestes, `ketos train`, `ketos test` |
| `run_benchmark.py` | orchestration : build-pairs / split / baseline / trocr / kraken |
