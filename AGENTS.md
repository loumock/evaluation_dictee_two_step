# AGENTS.md — Guide de travail pour les agents IA (OpenCode) sur ce dépôt

> ## 🚨 Règle d'or (obligatoire)
> **Ce fichier doit être mis à jour à CHAQUE modification du code.**
> Toute modification (structure, CLI, schéma de config, conventions de données,
> commandes, dépendances) DOIT être accompagnée, **dans le même commit**, d'une
> mise à jour de la section correspondante de ce fichier. Un `AGENTS.md`
> obsolète est considéré comme un **bug** au même titre qu'un crash.
>
> **Transcrire les nouvelles règles au fur et à mesure** : chaque convention
> découverte ou imposée — décision de design, piège contourné, nouvel outil,
> règle de CI, feedback de revue — est ajoutée **dans le même commit**, dans la
> section qui lui correspond. On n'attend pas une refonte : ce fichier est la
> mémoire vivante du projet et s'alimente en continu.

---

## 📋 Journal d'avancement (obligatoire — à tenir à jour)

> **Obligatoire** : l'agent tient à jour le journal ci-dessous **en continu**, au
> fil du travail (et au moins à la fin de chaque séance). Il y consigne :
> 1. **Fait** — ce qui a été terminé (date + résumé en une ligne).
> 2. **En cours** — ce qui est en train d'être fait.
> 3. **Discuté / À faire** — ce qui a été discuté et reste à faire.
>
> On déplace un point « En cours » vers « Fait » dès qu'il est terminé, et on
> date chaque entrée. Le journal est la **trace** du travail : on ne l'efface
> jamais sans raison ; les entrées anciennes peuvent être condensées/archivées.
>
> **Toute demande de l'utilisateur est consignée** : dès réception d'un message
> qui demande un travail, l'agent l'ajoute au journal (« En cours » s'il le
> démarre, « Discuté / À faire » sinon) et le déplace vers « Fait » (daté)
> dès qu'il est terminé. L'utilisateur ne doit **jamais se répéter** : avant
> d'agir, l'agent consulte le journal pour retrouver l'état des demandes et
> reprend là où il s'était arrêté.

### Fait
- [2026-12-15] Journal d'avancement obligatoire ajouté en tête de AGENTS.md.
- [2026-12-15] Site Codage : les 4 graphiques par item (accord, kappa,
  sur-correction/sur-détection, biais net) sont étiquetés par le **mot
  attendu** de la grille (`attendu`) au lieu des identifiants `E…` —
  commit.
- [2026-12-15] Reprise par un agent IA : bannière « Agent IA » en tête du
  `README.md` + `CLAUDE.md` (racine) pointant vers `AGENTS.md` (pour les
  outils qui ne le lisent pas nativement) — commit.
- [2026-12-15] Typage des fautes GECToR : `models/grammar.py` (GectorClassifier
  + `complete_grid`, extra `grammar` ONNX/CPU), registre `gector-bert-fr`
  (famille `classifier`), 6 tests — commit.
- [2026-12-15] Dossier de travail dictee2015 reconstruit depuis S3 (400 scans
  vote_400 + 400 références) ; configs manquantes de la matrice créées
  (`blla_filt_off` × `trocr-large-en` / `trocr-small-fr`).
- [2026-12-15] Modèles servis corrigés : `gemma4-26b-moe` au registre (le
  `qwen3-vl` renvoie 404 au routeur), `enable_thinking=False` + garde
  `content=null` dans `ServedVisionModel`, JSON compact + budget 8192 pour le
  codage LLM — commit.
- [2026-12-15] Run `correction` 40 copies terminé (VLM `gemma4-26b-moe` + LLM
  `qwen3-8-27b`) ; agrégats de codage exportés dans `website/data/`
  (accord 77,4 %, kappa 0,473) — page « Codage » du site alimentée (3 bugs
  latents corrigés au passage : `libelle_run` absent, cellules lien dans
  `table_html`, coquille `definis`/`definies` dans `codage.qmd`).
- [2026-12-15] Matrice 3×3 complète (9/9) : runs `blla_filt_off` ×
  `trocr-large-en` (CER strict 2.454) et `× trocr-small-fr` (7.324) exécutés,
  agrégats fusionnés dans `website/data/` — page « Résultats » à jour.
- [2026-12-15] Page « Copies » du site : visionneuse locale (scan + boîtes de
  segmentation Kraken + HTR ligne à ligne + transcription VLM + correction
  item par item, classement meilleure/quartiles/médiane/pire par erreurs
  expertes) ; export local gitignorré `website/data_copies/` (jamais versionné)
  — commit.
- [2026-12-15] Site : corrections d'erreurs après relecture des 6 pages —
  sommaire Accueil (7→9 combinaisons, lignes Codage/Copies ajoutées, « le
  codage est hors périmètre » obsolète), methode (matrice 9/9, machines
  H100/T4), resultats/evaluation (notes de temps : les 2 runs « filtres off »
  tournés isolés sur T4, non comparables en absolu), codage.qmd (FutureWarning
  pandas groupby visible au rendu → `observed=True` ; coquille « détección »),
  copies.qmd (date « généré le » formatée) — commit + push.

- [2026-12-16] Page Codage + Copies : la comparaison part désormais de la
  transcription **HTR** (Kraken `blla_default` + TrOCR `trocr-large-fr`), pas du
  VLM. Nouveau run `dictee2015_three_stage_correc_qwen3-8-27b_c40` (correction
  LLM sur l'HTR, 40 copies) généré par `scripts/correction_htr.py` (réutilise la
  transcription HTR **déterministe** de l'export `data_copies`, ne relance que le
  LLM : pas de GPU, pas de scans) + `scripts/copies_update_htr.py` (re-code
  l'export Copies : remplace `code_modele`/`correction`/`confiance`/`texte_corrige`
  par ceux du run HTR, recalcule accord/effectifs, vide `transcription_vlm`).
  Agrégats réexportés dans `website/data/` (run HTR en lieu et place du run VLM) :
  **accord 57,8 % / kappa 0,294** (vs VLM 77,4 % / 0,473 — l'HTR plus bruitée
  dégrade le codage, résultat attendu). Page Copies : carte « Transcription VLM »
  retirée du visionneuse, la HTR (colonne gauche) est la référence. Fix bug latent
  `codage.qmd` (cellule sur-correction/sur-détection par item) : `errorbar` levait
  « xerr must not contain negative values » quand l'IC de Wilson recalculé depuis le
  comptage arrondi ne contient pas le taux stocké → clip à 0 (comme la cellule
  prévalence).
- [2026-12-16] Règle ajoutée au journal d'avancement : toute demande de
  l'utilisateur est consignée au journal (« En cours » → « Fait » daté) ;
  l'agent consulte le journal avant d'agir pour que l'utilisateur ne se
  répète jamais — commit.
- [2026-12-16] Pipeline HTR : **élagage LLM des parties parasites** de la
  transcription HTR (en-têtes imprimés « Dictée » / « Situation X »,
  mentions institutionnelles, nom/date, bruit OCR) **avant** le codage.
  `clean_transcript_with_llm` (`models/coding.py`) : prompt d'extraction (le
  LLM ne fait que supprimer des lignes) + **garde-fou de fidélité par
  sous-suite de mots** (la sortie doit être une sous-suite des mots de la
  brute, seuil 0.95 — sinon retombée sur la brute : bloque les hallucinations
  et les « corrections » de fautes par le LLM) ; `correction_htr.py` : 2e
  **garde-fou CER < 0.6** vs grille (sinon retombée : bloque la
  sur-amputation, ex. « Dictée » seule). Le record du run porte
  `transcription` (brute HTR) + `transcription_elaguee` ; le correcteur code
  sur l'élaguée. Run 40 copies : 39/40 élaguées, 1 retombée — **accord 58,4 %
  / kappa 0,305** (vs 57,8 % / 0,294 sans élagage — gain modeste, le bruit
  HTR reste le facteur limitant). Agrégats réexportés `website/data/`, export
  Copies re-codé, pages Codage/Copies + label du run à jour, rendu Quarto
  vérifié. Au passage : llm.lab servait l'API sous `/v1`, c'est désormais
  **`/api`** (405 sur `/v1`) — `.env.example` + docstring `vision.py` mis à
  jour, piège consigné section 10 — commit.
- [2026-12-16] Page Copies : le visionneuse montre désormais la **transcription
  HTR élaguée (LLM)** (texte de la dictée, parasite retiré, fautes conservées)
  en regard du texte attendu de la grille ; le « texte corrigé (LLM) » (dont le
  CER est 0 par construction — le prompt du correcteur contient le texte
  attendu) est replié en détail. `copies_update_htr.py` stocke
  `transcription_elaguee` dans l'export local ; re-rendu Quarto vérifié, push.
- [2026-12-16] Clé llm.lab stockée dans le Vault Onyxia (`onyxia-kv` →
  `louisonmocq/llm_lab_api_key`, champ `key`) : écrite et relue via l'API
  Vault (`VAULT_TOKEN`), valeur vérifiée identique — commit.
- [2026-12-16] Export local Copies (`data_copies`) + agrégats de codage
  reconstruits après la récréation du workspace (clone neuf, `/tmp` repart à
  zéro — dossier de travail vote_400 et runs perdus ; l'ancien run HTR n'avait
  pas été sauvegardé, les agrégats publiés ne sont donc pas reproductibles à
  l'identique). Chaîne : pool S3 `transcriptions/vote_400` (400 scans + 400
  refs) → run VLM correction c40 (bootstrap, `correction_dictee2015_c40.yaml`)
  → `copies_export.py` (Kraken + TrOCR sur T4, 40 copies, ~28 min) →
  `correction_htr.py` (élagage + correction, 40/40 sans codes vides) →
  `copies_update_htr.py` → réexport `website/data/` (**accord 58,0 % /
  kappa 0,301**, vs 58,4 % / 0,305 avant — le LLM est stochastique) →
  re-rendu, visionneuse fonctionnel — commit.
- [2026-12-16] Export local Copies sauvegardé sur S3 (`s3://projet-production-
  ecrits-depp/data_copies/`, 81 fichiers vérifiés par taille) : le workspace
  peut être recréé à tout moment (le 2026-12-16 même, cf. entrée ci-dessus) —
  la restauration est désormais une commande au lieu d'une reconstruction
  complète de ~1 h — commit.
- [2026-12-16] **Pipeline HTR en deux étapes + transcriptions à chaque étape
  sur le site** (demande utilisateur). Étape 2 = **repositionnement des mots
  intercalés** : le VLM détecte la flèche / le caret (signal visuel, invisible
  par le HTR texte) autour d'un mot isolé et donne la cible ; le **déplacement
  est déterministe** (mot inséré juste avant la cible dans l'élagué), garde-fou
  **multiset** (aucun mot créé/supprimé/corrigé). Implémenté :
  `models/reposition.py` (`repositionner_mots_intercales`) +
  `scripts/repositionnement.py` (post-traitement de l'export, n'appelle que le
  VLM sur les mots isolés, écrit `transcription_repositionnee` +
  `repositionnements` dans chaque `copy_*.json`). Le visionneuse
  (`_vueur_copies.html`) affiche les transcriptions à **chaque étape** :
  1·HTR brute → 2·Élagage → 3·Repositionnement (chips des mots déplacés) →
  Référence·Texte attendu. 40 copies traitées : **1 mot déplacé** (0014
  « Héronon » → juste avant « leurs », emplacement du « retrouvé » manquant) —
  règle précise mais faible rappel sur cet échantillon (une seule copie a une
  flèche/caret visible). Codage officiel inchangé (porte encore sur l'élaguée) ;
  le repositionnement est une étape visible/validable, à brancher sur le codage
  une fois validé. Export re-sauvegardé S3 (81 fichiers) — commit `b31cb86`.
- [2026-12-16] Règle ajoutée au guide (section « À chaque démarrage de
  session ») : ouvrir le site en prévisualisation au démarrage de chaque
  session (`uv run quarto preview ../website`) pour ancrer l'état courant des
  résultats avant d'agir — commit.
- [2026-12-16] Correction sur le **barème DEPP complet** (demande utilisateur) :
  le correcteur code désormais en `complete` 1/3/4/5/9/0 (défaut de
  `correction_htr.py`, flag `--grid-scheme`) au lieu de `simplifiee` 1/9/0 —
  les fautes connues de la grille sont transmises au LLM **avec leur code**
  (lexicale 3 / grammaticale 4 / les deux 5) et le prompt le précise. Cause du
  défaut : `correction_htr.py` contournait le runner et n'injectait pas
  `grid["scheme"]` → le correcteur retombait sur le défaut `simplifiee` et
  n'émettait jamais 3/4/5 (alors que les experts 3/4/5). Code validé localement
  (test sans LLM, `test_grammar` 6/6) ; **à régénérer sur les 40 copies**
  (llm.lab) pour refléter sur le site — commit.
- [2026-12-16] **Régénération barème complet du run `…_correc_qwen3-8-27b_c40`**
  (40 copies, llm.lab, `correction_htr.py --grid-scheme complete`) : codes 3/4/5
  émis, agrégats réexportés `website/data/` — **accord 60,2 % / kappa 0,305**
  (vs 58,0 % / 0,301 en simplifiee), export Copies re-codé, site re-rendu.
- [2026-12-16] **Vérification de la fidélité du LLM de correction** (demande
  utilisateur) : transcription de référence `reference_vote400` (lecture fidèle du
  travail réel, sans bruit HTR) donnée au LLM correcteur, codes comparés aux codes
  experts. `scripts/verif_examinateur.py` (llm.lab). **Résultat (40 copies,
  3320 items) : accord exact 82,7 % (kappa 0,596) / accord binaire 88,9 %
  (kappa 0,708)** — vs 60,2 % binaire / 0,305 sur le run HTR réel. L'écart du run
  réel vient surtout du **bruit HTR** ; reste ~11 % de bruit propre du LLM
  (sur-détection expert `1`→`9/0`, sous-détection grammaticale expert `4`→`1`).
  Toutes les données sauvegardées S3 (`s3://projet-production-ecrits-depp/
  verif_examinateur/` : `predictions.jsonl` + `metrics.json`, données d'élève —
  jamais en Git).
- [2026-12-17] **Analyse de fidélité du correcteur publiée sur le site**
  (demande utilisateur) : nouvelle section « Fidélité du correcteur — test
  sans bruit HTR » de la page Codage, en deux parties : (1) tableau comparant
  le run réel (HTR élaguée) à la vérification sur transcription de référence
  (accord exact 82,7 % / kappa 0,596, binaire 88,9 % / 0,708 vs 60,2 % /
  0,305 du run réel) ; (2) matrice de confusion expert × correcteur (barème
  complet 1/3/4/5/9/0) en heatmap + tableau par code (accord exact +
  principales confusions). Export **reproductible sans LLM** :
  `verif_examinateur.py --metrics <run>/runs/…_metrics.json
  --export-website ../website/data` écrit `website/data/verif_examinateur.json`
  (métriques seules, **aucune donnée d'élève** — microdonnées restent S3) ;
  `charger_verif()` ajouté à `_analyse.py` (rechargé au rendu, page rendable
  avec « — » si absent). Rendu Quarto vérifié (heatmap + 2 tableaux + 3
  callouts), `website/data/README.md` à jour — commit.
### En cours
- (rien)

### Discuté / À faire
- [2026-12-16] **Repositionnement des mots intercalés — conclusion de
  l'expérience : le LLM d'élaguage n'est pas fiable pour ça.** Les élèves
  mettent parfois un mot oublié sur une ligne à part (flèche vers sa place,
  invisible par le HTR). Ex. copy `dictee_2015_0014` : « Héronon » = orthographe
  de l'élève de « retrouvé », à placer entre « encore » et « leurs » (l'item
  « retrouvé » est codé absent (0) au lieu de erreur (4) expert). A/B/C sur le
  cas réel (`/tmp/opencode/elagage_exp/`) :
  - **A (texte seul, prompt actuel)** : le mot reste sur sa ligne — pas de
    repositionnement. Sur les 40 copies : 37 sans déplacement, **3 réécritures
    complètes bloquées par le garde-fou multisous-ensemble** (le LLM « corrige »
    dès qu'on l'autorise à déplacer).
  - **B (+ texte attendu de la grille)** : toujours pas de déplacement.
  - **C (+ correspondance et position données explicitement)** : il déplace le
    mot mais **une case trop tard** (après « leurs » au lieu de avant) et **lâche
    la tâche principale** (laisse « Situation 9 » / « Dictée »).
  **Pourquoi** : le LLM ne sait pas faire le pont entre le jeton OCR
  illisible (« Héronon ») et le mot attendu (« retrouvé ») — distance
  d'édition trop grande, le jeton ne ressemble à rien — et son ancrage
  positionnel est imprécis. Le signal utile (mot sur ligne seule = intercalé +
  quel mot manque selon la grille) se prêterait à un **repositionnement
  déterministe** (mot isolé + exactement un mot attendu manquant entre deux
  ancrages proches → déplacer), plus robuste qu'un LLM ; à évaluer sur les
  40 copies. Scripts jetables dans `/tmp/opencode/elagage_exp/`.

### Discuté / À faire
- [2026-12-16] Vault `llm_lab_api_key` : la valeur stockée le 2026-12-16 est un
  JWT de session Onyxia (validité 28 jours — celle-ci expire le 2027-01-13) :
  à ré-stocker à l'expiration, ou à remplacer par une clé llm.lab permanente
  si le compte en a une.
- [2026-12-15] Le « CER du texte corrigé » de la page Codage est à 0 par
  construction (le texte attendu de la grille est dans le prompt du LLM, qui
  peut le copier) : à discuter avec la DEPP (métrique non informative dans ce
  montage, attendue en production où la grille est connue).

---

## 🔍 À chaque démarrage de session

- **Ouvrir le site** en prévisualisation pour voir l'état courant des
  résultats avant d'agir : depuis `evaluation/`,
  `uv run quarto preview ../website` (en arrière-plan). Le rendu recharge
  `website/data/` ; requis `--extra website` (voir pièges — `uv sync` ébinde
  les extras). Le site Quarto est la mémoire visible des résultats ; l'ouvrir
  au démarrage ancre l'état avant tout travail de la session.

## ⏱️ Commandes longues / runs

- **Informer l'utilisateur continuement** de l'état d'avancée d'un run long
  (pas de silence jusqu'à la fin) : relire le log périodiquement (timer
  `automation` ~60 s) et reporter la dernière ligne de progression en une
  ligne ; arrêter le timer quand le run est terminé et enchaîner le
  post-traitement.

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
├── AGENTS.md            ← ce fichier (guide de travail des agents IA)
├── CLAUDE.md            ← pointeur vers AGENTS.md (outils qui ne le lisent
│                          pas nativement, ex. Claude Code) + bannière « Agent
│                          IA » en tête de README.md
├── README.md            ← structure + démarrage rapide
├── .gitignore           ← data/ et *.jsonl ignorés (sauf le paquet Python data/
│                          et les agrégats du site website/data/)
├── .github/workflows/   ← CI : site.yml rend le site Quarto et publie GitHub Pages
├── notebooks/           ← exploration autonome (kraken_param_sweep, pipeline v2) :
│                          propre venv `htr-kraken`, sans imports du package
├── website/             ← site Quarto des RÉSULTATS (GitHub Pages) : les pages
│                          relisent au rendu les agrégats versionnés de
│                          website/data/ (métriques seules, aucune donnée
│                          d'élève) ; pages : Accueil / Méthode / Métriques /
│                          Résultats (transcription) / Codage (codes vs experts) /
│                          Copies (visionneuse par copie : scan + segmentation +
│                          transcription + correction) ;
│                          _analyse.py = chargement + mise en forme ;
│                          data_copies/ = export LOCAL des copies (gitignorré,
│                          jamais versionné) synchronisé dans _site/ au rendu ;
│                          BACKUP S3 : s3://projet-production-ecrits-depp/
│                          data_copies/ (restaurable en cas de workspace neuf) ;
│                          _vueur_copies.html = template du visionneuse ;
│                          doc : website/data/README.md
└── evaluation/          ← LA PARTIE PRINCIPALE (toutes les commandes s'y exécutent)
    ├── README.md        ← doc détaillée + section « Comment exécuter le code »
    ├── pyproject.toml   ← projet uv ; extras : htr, finetune, notebooks, website,
    │                      tracing, grammar ; groupe dev (ruff, pytest)
    ├── .env.example     ← gabarit des variables d'environnement (secrets)
    ├── configs/         ← une expérience = un YAML (exemples commentés, dont
    │                      correction_dictee2015[.yaml, _three_stage.yaml]) +
    │                      comparaison_dictee2015/ (matrice 3 segmentations ×
    │                      3 transcribeurs, 40 copies vote_400) ;
    │                      doc : configs/comparaison_dictee2015/README.md
    ├── scripts/
    │   ├── opencode_chrono.py      ← garde-fous/chrono des commandes longues (stdlib seule)
    │   ├── comparaison_run.py      ← wrapper runs dictée 2015 : batch HTR 64 +
    │   │                             processeur emprunté à trocr-small-fr (en mémoire)
    │   ├── comparaison_metrics.py  ← agrégats dictée 2015 (CER/WER strict &
    │   │                             tolérant, SDI, temps, IC bootstrap) ;
    │   │                             --base <dossier runs/+ref/> [--out website/data]
    │   ├── coding_metrics.py       ← agrégats de CODAGE (codes modèle vs codes
    │   │                             experts : accord, kappa, rappel, sur-correction,
    │   │                             ECE, courbe de renvoi, CER/WER du texte corrigé) ;
    │   │                             --base <dossier runs> --experts <CSV> [--out website/data]
    │   ├── copies_export.py        ← export LOCAL des copies pour la page « Copies »
    │   │                             (scan PNG + segmentation Kraken + HTR ligne à
    │   │                             ligne + transcription VLM + codes × experts +
    │   │                             classement meilleure/quartiles/pire) ;
    │   │                             --base <run correction> --scans <…> --experts <CSV>
    │   │                             --out ../website/data_copies [--no-htr]
    │   ├── correction_htr.py       ← run de correction three_stage (HTR → LLM
    │   │                             élagage → LLM correcteur) sur les 40 copies :
    │   │                             réutilise la transcription HTR déterministe de
    │   │                             l'export data_copies (pas de GPU/scans), ne
    │   │                             relance que les 2 étapes LLM. L'élagage retire
    │   │                             les parties parasites (en-têtes imprimés, bruit
    │   │                             OCR) avant codage ; garde-fous anti-hallucination
    │   │                             (fidélité par sous-suite de mots + CER < 0.6
    │   │                             vs grille). → <out>/runs/<run>_predictions.jsonl
    │   │                             (llm.lab : LLM_BASE_URL + LLM_API_KEY)
    │   ├── copies_update_htr.py    ← re-code l'export LOCAL Copies (data_copies)
    │                                 avec un run HTR : code_modele/correction/
    │                                 confiance/texte_corrige → run HTR,
    │                                 transcription_elaguee → run HTR (vue dans
    │                                 le visionneuse), recalcule
    │                                 accord/effectifs, vide transcription_vlm ;
    │                                 --out <data_copies> --run <dossier run HTR>
    │   ├── repositionnement.py     ← étape 2 du pipeline HTR : repositionne les
    │                                 mots intercalés (mot isolé + flèche/caret
    │                                 détectée par VLM) dans l'export ; écrit
    │                                 transcription_repositionnee + repositionnements
    │                                 (n'appelle que le VLM, pas d'élagage/correction) ;
    │                                 --copies <data_copies> --model <VLM llm.lab>
    │   └── verif_examinateur.py    ← vérifie la fidélité du LLM correcteur sur la
    │                                 transcription de référence (reference_vote400,
    │                                 sans bruit HTR) : codes LLM vs codes experts
    │                                 (accord exact/bin, kappa, confusion) ;
    │                                 --metrics <…_metrics.json> (sans LLM) +
    │                                 --export-website <dossier> : écrit l'agrégat
    │                                 « site » verif_examinateur.json (métriques
    │                                 seules, aucune donnée d'élève) pour la page
    │                                 Codage ; run + microdonnées sauvegardés S3
    │                                 (données élève, jamais Git) ; --copies
    │                                 <data_copies> --out <dossier>
    └── src/evaluation_dictee/
        ├── cli.py             ← point d'entrée `evaluation-dictee` (argparse + interactif)
        ├── config.py          ← RunConfig + résolveur (CLI > YAML > défauts) + approche déduite
        ├── registry.py        ← REGISTRE DES MODÈLES + presets de segmentation Kraken
        ├── envfix.py          ← correctifs d'env AVANT tout import torch/kraken
        ├── metrics.py         ← CER/WER strict & tolérant, décomposition SDI
        ├── coding_metrics.py  ← métriques de codage (kappa, Wilson+design effect,
        │                         bootstrap par grappes, ECE, courbe de renvoi)
        ├── trace.py           ← Langfuse (no-op silencieux si non configuré)
        ├── data/loaders.py    ← DataAccess : S3 (s3fs) ou local, appariement, TEI→texte
        ├── models/
        │   ├── segment.py     ← KrakenSegmenter (blla recommandé / legacy)
        │   ├── htr.py         ← TrOCRTranscriber (chargement mis en cache)
        │   ├── vision.py      ← ServedVisionModel (API OpenAI-compatible, stdlib)
        │   ├── coding.py      ← codage alignment / llm / hybrid / correction
        │   │                     + normalize_grid (grille officielle DEPP → interne)
        │   ├── reposition.py  ← étape 2 : repositionnement des mots intercalés
        │   │                     (mot isolé + flèche/caret détectée par VLM,
        │   │                     déplacement déterministe, garde-fou multiset)
        │   └── grammar.py     ← GectorClassifier (GECToR Proofbird, ONNX/CPU, extra
        │                         `grammar`) + complete_grid (grille en convention
        │                         experts 1/3/4/5/9/0, modèle `gector-bert-fr`) + load_grid
        ├── pipeline/runner.py ← PipelineRunner : compose les stages, écrit les sorties
        ├── finetune/          ← fine-tuning TrOCR/Kraken (paires par alignement,
        │                         split par élève, entraînement, fidélité, archivage) ;
        │                         doc : finetune/README.md
        └── annotate/          ← annotation manuelle (web : découpage en lignes +
                                 transcription) ; exports paires/Kraken/TEI ;
                                 doc : annotate/README.md
```

## 3. Environnement & commandes

- Python ≥ 3.11, **uv seul** gestionnaire (jamais `pip install` / `conda`).
- Toutes les commandes se font **depuis `evaluation/`** :

```bash
cd evaluation
uv sync [--extra htr] [--extra finetune]  # base ; +torch/transformers/kraken (three_stage)
                                           # +peft/datasets/accelerate (fine-tuning)
uv sync --group dev        # outils de dev : ruff (lint/format), pytest
uv run ruff check .        # style — à faire avant chaque commit
uv run ruff format .       # formatage
uv run evaluation-dictee --list-models
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --dry-run
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
# Fine-tuning de la reconnaissance (voir section 7 et finetune/README.md) :
uv run python -m evaluation_dictee.finetune.run_benchmark build-pairs …  # paires
uv run python -m evaluation_dictee.finetune.run_benchmark split …        # par élève
uv run python -m evaluation_dictee.finetune.run_benchmark baseline …     # avant tout
uv run python -m evaluation_dictee.finetune.run_benchmark trocr …        # N graines
# Annotation manuelle (découpage en lignes + transcription) :
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 --port 8080
# Comparaison segmenteurs × transcribeurs (machine GPU, --extra htr) :
uv run python scripts/comparaison_run.py --config configs/comparaison_dictee2015/<cfg>.yaml
uv run python scripts/comparaison_metrics.py --base <dossier de travail>            # → base/results/
uv run python scripts/comparaison_metrics.py --base <dossier de travail> --out ../website/data
# Codage contre les codes experts (après les runs de mode correction/alignment/…) :
uv run python scripts/coding_metrics.py --base <dossier de travail> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv           # → base/results/
uv run python scripts/coding_metrics.py --base <…> --experts <…> --out ../website/data
# Export local des copies pour la page « Copies » (données d'élève : jamais versionné) :
uv run python scripts/copies_export.py --base <dossier run de correction> \
    --scans <dossier scans> --refs <dossier refs> \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv \
    --out ../website/data_copies                                                    # +--no-htr sans GPU
# Codage sur la transcription HTR (three_stage correction, run de la page Codage) :
#   1) générer le run (réutilise l'HTR de data_copies, ne relance que les étapes
#      LLM : élagage des parties parasites + correction — llm.lab). Le codage est
#      sur le barème DEPP **complet** 1/3/4/5/9/0 par défaut (`--grid-scheme
#      complete`, défaut ; `simplifiee` = 1/9/0) :
uv run python scripts/correction_htr.py --copies ../website/data_copies \
    --out /tmp/opencode/htr_correc2015 --concurrency 4
#   2) réexporter les agrégats de codage (remplace le run VLM dans website/data/) :
uv run python scripts/coding_metrics.py --base /tmp/opencode/htr_correc2015 \
    --experts s3://projet-production-ecrits-depp/resultat_dictee_2015.csv --out ../website/data
#   3) re-coder l'export local Copies avec les codes HTR :
uv run python scripts/copies_update_htr.py --out ../website/data_copies \
    --run /tmp/opencode/htr_correc2015
#   4) étape 2 : repositionner les mots intercalés (mot isolé + flèche/caret
#      détectée par VLM) — écrit transcription_repositionnee + repositionnements
#      dans l'export (le visionneuse montre les transcriptions à chaque étape) :
uv run python scripts/repositionnement.py --copies ../website/data_copies \
    --model gemma4-26b-moe --concurrency 4
# Sauvegarde / restauration de l'export Copies (données d'élève : S3 seulement,
# jamais Git) — après chaque réexport, et au réveil d'un workspace neuf :
uv run python -c "import fsspec,os; fs=fsspec.filesystem('s3'); [fs.put(os.path.join(r,f), 's3://projet-production-ecrits-depp/data_copies/'+os.path.relpath(os.path.join(r,f), '../website/data_copies')) for r,_,fs_ in os.walk('../website/data_copies') for f in fs_]"   # → S3
uv run python -c "import fsspec,os; fs=fsspec.filesystem('s3'); os.makedirs('../website/data_copies', exist_ok=True); [fs.get(f, '../website/data_copies/'+f.split('data_copies/')[-1]) for f in fs.find('s3://projet-production-ecrits-depp/data_copies/')]"   # ← S3
# Site des résultats (Quarto ; rend les pages qui rechargent website/data/) :
uv run quarto render ../website
```

- `--list-models` et `--dry-run` tournent **sans** les extras GPU.
- **Site Quarto** (`website/`, rendu `uv run quarto render ../website` depuis
  `evaluation/`, ou GitHub Actions sur push de `main`) : les pages « Résultats »
  **rechargent les agrégats** de `website/data/` au rendu — pour mettre à jour
  le site, on réexporte les agrégats
  (`comparaison_metrics.py --out ../website/data`, et/ou
  `coding_metrics.py --experts … --out ../website/data`) et on repousse ; on ne rend
  **jamais** de figure ou de cellule en dur. Seul `--extra website` (ipykernel,
  matplotlib) est requis pour le rendu. Le CI (`site.yml`) publie sur GitHub
  Pages par artefact.
- **Typage des fautes / grille en convention experts**
  (`models/grammar.py`, extra `grammar` : onnxruntime, tokenizers,
  huggingface_hub — ONNX/CPU, sans GPU) :
  `complete_grid(transcription, grid)` renvoie, par item, le code
  ``1/3/4/5/9/0`` (ou ``1/9/0`` avec `scheme="simplifiee"`) + confiance :
  alignement sur la grille, fautes connues de la grille (référence DEPP),
  puis classifieur GECToR (modèle `gector-bert-fr` du registre) pour les
  fautes hors grille. Les textes analysés restent locaux (seuls les poids
  du modèle sont téléchargés depuis HF).
- `end2end`/`two_stage` et codage `llm`/`hybrid`/`correction` exigent llm.lab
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
  `correction` = un LLM servi joue le correcteur expert (code + correction +
  confiance par item, convention experts) et produit un **texte corrigé**
  (sortie du codage ; la transcription d'origine est conservée dans le record).
  La grille officielle (schéma DEPP `attendu`/`ex_*`) est normalisée vers le
  format interne (`mot`/`fautes`) par `coding.normalize_grid` — tous les coders
  reçoivent la grille normalisée.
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

## 6. Bonnes pratiques générales du code

Conventions à respecter pour **tout** code du dépôt (package, scripts, tests).
Le style fait référence : **ruff** (config dans `evaluation/pyproject.toml`), à
vérifier avant chaque commit (`uv run ruff check .` / `uv run ruff format .`).

- **Docstring obligatoire** sur tout module, toute classe et toute fonction
  publique, au format Google (résumé + `Args`/`Returns`/`Raises`), en français.
  Expliquer le *pourquoi* et les invariants, pas le *quoi* évident.
- **Lignes ≤ 100 caractères**, pas d'espaces en fin de ligne. Pas de code mort
  ni de `TODO` sans date.
- **Nommage** : `snake_case` (fonctions/variables), `PascalCase` (classes),
  `CONSTANTS` en MAJUSCULES pour les constantes de module. Pas de variables
  ambiguës (`l` → `line`, `I` → `index`).
- **Types** : annoter les signatures de fonctions et les attributs de classe ;
  `from __future__ import annotations` est actif partout.
- **Imports** : triés (isort), regroupés (futur → stdlib → tiers → local), sans
  import inutilisé. Les imports lourds (torch, transformers, kraken) restent
  **différés** au premier usage, jamais au niveau module : la CLI
  (`--list-models`, `--dry-run`) doit tourner sans dépendances GPU.
- **Erreurs** : lever une exception explicite (`ValueError`, `RuntimeError`,
  `FileNotFoundError`) avec un message lisible en français qui dit *ce qu'il
  faut faire* ; jamais de `except:` nu ni de silencing de l'erreur.
- **Composants optionnels** (traçage, exports) ne doivent **jamais** faire
  planter le run : les envelopper dans `try/except` + avertissement sur `stderr`.
- **Extensibilité** : un nouveau modèle = une entrée dans `registry.py` (+ un
  chargeur dans `models/`), jamais un nom de modèle codé en dur dans le runner
  ou la CLI.
- **Données & secrets** : données via `DataAccess` ; secrets via variables
  d'environnement (voir section 5).
- **Pas de duplication** : si une logique est reprise deux fois, l'extraire.
  Seule exception tolérée : les notebooks, qui dupliquent volontairement pour
  rester autonomes et reproductibles hors dépôt.

## 7. Fine-tuning (TrOCR / Kraken)

Le package `src/evaluation_dictee/finetune/` (doc détaillée : son
`README.md`) fine-tune la **reconnaissance** — le plus gros levier, vu le CER
ligne à ligne actuel. Ordre : **TrOCR → Kraken reconnaissance → Kraken
segmentation** (celle-ci seulement si le découpage reste le goulot).

Règles durables du fine-tuning :

- **Paires ligne/texte par alignement** (jamais par position : seules
  ~20 % des pages ont le bon nombre de lignes) ; seuil de CER ; **vérifier un
  échantillon à la main** (en local, sans coller de texte d'élève) avant
  d'entraîner ; mieux, corriger quelques dizaines de pages dans eScriptorium.
- **Découpage par élève** (`student_id`), jamais par page ni par ligne ; les
  deux faces a/b d'une même copie restent du même côté. `splits.derive_student_id`
  est le point d'adaptation unique au format réel du corpus.
- **Le jeu de test est figé avant tout essai** : on ne règle rien dessus ;
  `splits/splits.json` enregistre ce gel (élèves par bucket + graine).
- **Mesurer le modèle de départ sur le test AVANT toute modification**
  (`run_benchmark baseline`).
- **NFC partout** (entraînement ET évaluation) ; politique de transcription
  unique, fautes conservées ; vérifier la politique des données externes avant
  de les mélanger.
- **Génération TrOCR imposée** : `no_repeat_ngram_size=0`,
  `length_penalty=1.0`, `max_new_tokens=64` (les configs publiées portent
  3 / 2.0 / 64 : un n-gram de 3 peut fausser des lignes de dictée). Affiche
  le `generation_config` du modèle chargé **avant** de générer (`trocr.eval`).
- **Kraken ≥ 7** (`ketos`) : path mode (image + `.gt.txt`) et **un manifeste
  par split** (il n'y a plus de `--fixed-splits` : les manifestes `-t`/`-e`
  conservent la séparation par élève), `--resize new` en fine-tuning,
  `--min-epochs 20`, modèle de base à alphabet proche (catalogue HTR-United),
  `--freeze-backbone N` sur petit jeu.
- **Une modification à la fois**, **au moins 3 graines** pour distinguer un
  vrai gain du hasard ; IC par **bootstrap des élèves** (pas des lignes —
  elles ne sont pas indépendantes) ; **un dossier d'archivage par run**
  (poids, config, commit Git, graine, métriques) via `finetune.archive`.
- **Fidélité aux fautes** = métrique la plus importante : un HTR qui « corrige »
  silencieusement une faute efface la matière à coder (voir `finetune.fidelity`).

## 8. Annotation manuelle (`annotate/`)

Le package `src/evaluation_dictee/annotate/` (doc : `annotate/README.md`) est
un outil web local pour annoter les copies : **découpage en lignes** +
**transcription** de chaque ligne. Produit des données de référence pour le
fine-tuning (segmentation + HTR).

- **Aucune dépendance externe** : serveur HTTP en stdlib (`http.server`),
  frontend HTML/JS vanilla.
- **Stockage** : JSONL local (`~/annotations/<dataset>.jsonl` par défaut) —
  hors dépôt, ne quitte jamais le SSP Cloud.
- **Types alignés sur la pipeline** : `AnnotatedLine` reprend `Line.bbox`/`y`/
  `polygon` + le `text` des paires ; `PageAnnotation` est exportable vers les
  3 formats (paires HTR, path mode Kraken, référence TEI).
- **Lancement** : `uv run python -m evaluation_dictee.annotate --dataset … --port 8080`
  puis `http://localhost:8080`.
- **Exports compatibles** : `export_pairs` → `finetune.pairs.load_pairs` ;
  `export_kraken` → format `ketos train` ; `export_reference` →
  `data.loaders.read_reference`.
- **Pipeline d'usage** : annoter → exporter les paires → `run_benchmark split`
  → `run_benchmark baseline` → entraînement.

## 9. Conventions de données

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
  **versionnée** — 83 items, `reference_text`) au schéma officiel
  `{"id", "attendu", "type", "ex_lexicale", "ex_grammaticale", "ex_les_deux"}`.
  Le format interne de codage est `{"id", "mot", "fautes": [{"forme", "code"}]}` :
  la conversion se fait dans `coding.normalize_grid` (`attendu` → `mot`,
  `ex_lexicale` → code 3, `ex_grammaticale` → code 4, `ex_les_deux` → code 5),
  appliquée dans `runner._grid()` pour **tous** les coders.
  **Grille absente → les pages sont marquées `uncoded` (ce n'est pas une erreur)** :
  on ne calcule jamais de métriques contre une référence vide.
- **Codes — deux conventions coexistent** :
  - **locale** (mode `alignment`) : `0` = correct, `1` = omission,
    `3/4/5/9` = orthographe / grammaire / les deux / autre ; `simplifiee` =
    `0/1/9` (3/4/5/9 → 9) ; `code_complet` conserve le code non aplati ;
  - **experts** (mode `correction`, CSV de correction, site public) :
    `1` = correct, `0` = absent, `9` = erreur (complète : `1/3/4/5/9/0`),
    `i` = illisible (**exclu des métriques** : pas de jugement comparable).
  Pont entre les deux : `coding_metrics.local_code_to_expert` /
  `simplify_expert_code`. Lecture binaire des métriques : erreur ⟺ code ≠ « 1 »
  (l'absent compte comme erreur).
- **Codes experts (CSV de correction)** : `resultat_dictee_2015.csv`
  (S3, jamais versionné), séparateur `;`, lu par
  `data.load_expert_codes` (format **large** 2015 : index;image;item1;… ou
  **long** 2021 : `dictee;num_item;corrige`) ; la copie est identifiée par la
  **tige** du nom d'image (extension retirée), comme les scans.
- **Pipeline HTR en deux étapes** (page Copies / run `…_correc_qwen3-8-27b_c40`) :
  1. **élagage** (`clean_transcript_with_llm`, supprimatif, sous-suite) →
     `transcription_elaguee` ; 2. **repositionnement**
     (`reposition.py`, `scripts/repositionnement.py`) → `transcription_repositionnee`
     + `repositionnements` (mot isolé + flèche/caret détectée par VLM, déplacement
     déterministe juste avant la cible, garde-fou multiset). Les champs de
     l'export local `copy_*.json` : `transcription_htr` (brute, parasite inclus),
     `transcription_elaguee`, `transcription_repositionnee`, `reference_texte`
     (grille) — le visionneuse les montre **à chaque étape**. Le codage officiel
     porte (pour l'instant) sur l'élaguée ; le repositionnement est une étape
     visible/validable (à brancher sur le codage une fois validé).
  - **Le correcteur code sur le barème DEPP complet 1/3/4/5/9/0** (scheme
    `complete`, défaut de `correction_htr.py`) : les fautes connues de la grille
    sont transmises au LLM **avec leur code** (lexicale 3 / grammaticale 4 / les
    deux 5) — sinon tout s'aplatissait en 9 (scheme `simplifiee` 1/9/0, mal
    aligné sur les codes experts 3/4/5). `runner._grid` et `correction_htr.py`
    injectent `grid["scheme"]` (le premier depuis `cfg.grid_scheme`).

## 10. Pièges connus

- **`uv sync --extra X` ébinde le reste de l'environnement** : chaque
  `uv sync` aligne le venv sur l'ensemble exact des extras demandés — un
  `uv sync --extra htr` après `--extra website` **retire** ipykernel (le
  rendu Quarto échoue alors avec « Jupyter is not available in this Python
  installation »). Toujours synchroniser l'ensemble des extras nécessaires à
  la séance : `uv sync --extra website --extra htr`.
- Avertissements Kraken (`Polygonizer failed` en blla, `Too many connected
  components` en legacy) : **non bloquants**, attendus sur l'écriture manuscrite.
- `s3fs.find()` renvoie des chemins **relatifs à la racine du bucket** (sans
  `s3://`) : `data.loaders._find` les reprefixe, sinon `_is_s3` ne les
  reconnaît plus et les traite comme des chemins locaux.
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
- **Modèles servis llm.lab** :
  - **Clé dans le Vault Onyxia** (`onyxia-kv` → `louisonmocq/llm_lab_api_key`,
    champ `key`) : relire via l'API avec `VAULT_TOKEN` (`GET /v1/onyxia-kv/
    data/louisonmocq/llm_lab_api_key`). La valeur stockée le 2026-12-16 est un
    **JWT de session Onyxia à validité 28 jours** (celle-ci expire le
    2027-01-13) : ré-stocker à l'expiration, ou clé permanente si disponible.
  - **L'API est servie sous `/api`, plus `/v1`** (vérifié 2026-12-16 :
    `POST /v1/chat/completions` renvoie 405 « Method Not Allowed ») :
    `LLM_BASE_URL=https://llm.lab.sspcloud.fr/api` (le client ajoute
    `/chat/completions` ; le catalogue est à `GET /api/models`).
  - (vérifié 2026-12-15) `qwen3-vl` est **liste dans le catalogue** mais le
    routeur renvoie **404 « model not found »** : l'entrée est périmée. VLM de
    service : `gemma4-26b-moe` (réponse directe, sans chaîne de raisonnement —
    les modèles reasoning risquent de « corriger » les fautes des élèves,
    interdit).
  - Les modèles **reasoning** (`qwen3-8-27b`, `qwen4-35b-moe`) mettent leur
    raisonnement dans `reasoning_content` ; s'il épuise `max_tokens`,
    `content` renvoie **null**. `ServedVisionModel._chat` envoie donc
    `chat_template_kwargs.enable_thinking = False` (ignoré par les modèles
    non reasoning) et lève une `ServedModelError` explicite si `content` est
    null.
  - Les réponses de codage LLM doivent être en **JSON compact** : indenté, les
    83 items de la grille dépassent le budget de tokens et la réponse est
    tronquée (le parsing renvoie alors un codage vide, silencieusement).

## 11. Comment vérifier un changement

1. Rapide (sans GPU/S3) :
   `uv run evaluation-dictee --list-models` puis `--dry-run` sur les YAML de `configs/`.
   L'annotation : `uv run python -m evaluation_dictee.annotate --help` (vérifie
   l'import du package sans dépendance GPU).
2. De bout en bout sans GPU/S3 : corpus local synthétique (scans PNG + annotations
   JSON `{"tei": …}`) pointé via `data.scans`/`data.annotations` + **monkeypatch des
   classes `KrakenSegmenter` / `TrOCRTranscriber` dans le module
   `evaluation_dictee.pipeline.runner`** (elles y sont importées au niveau module)
   → `PipelineRunner(cfg).run()` ; vérifier `predictions.jsonl`, `metrics.json`,
   `config.yaml`, et le cas `uncoded` (dataset dictee-2015 sans grille).
   Mode `correction` : idem avec un **monkeypatch de
   `ServedVisionModel._chat`** (les deux appels servent le fake : transcription
   multimodale puis correction texte ; le constructeur exige `LLM_BASE_URL`/
   `LLM_API_KEY` — les mettre en env de test) + CSV experts local
   (`data.load_expert_codes`) ; vérifier le JSONL (`coding.kind = "items"`,
   `convention = "expert"`, `texte_corrige`) puis le script d'export
   (`scripts/coding_metrics.py`) et les 5 fichiers de sortie.
   L'annotation : lancer le serveur sur un corpus local (3+ PNG + JSON), vérifier
   l'API (`/api/pages`, POST annotation, exports).
3. Le run réel (kraken + TrOCR + S3) n'est exécutable que sur une machine GPU du
   SSP Cloud avec `--extra htr`.

## 12. Maintenance de ce fichier

- **C'est le premier fichier à lire** pour tout agent (IA ou humain) qui
  reprend le projet : la bannière « Agent IA » du `README.md` et `CLAUDE.md`
  (racine) pointent ici pour les outils qui ne chargent pas `AGENTS.md`
  nativement (OpenCode et Codex le font). Si l'une des entrées disparaît, la
  récréer.
- Toute évolution du code → mise à jour de la section correspondante **dans le même
  commit** (règle d'or en tête de fichier).
- **Transcrire les nouvelles règles au fur et à mesure** : dès qu'une convention
  nouvelle émerge (décision de design, piège contourné, outil ajouté, règle de
  CI, feedback de revue), l'ajouter dans le même commit dans la section qui lui
  correspond — section 6 pour les conventions de code, section 7 pour le
  fine-tuning, section 9 pour les pièges,
  etc. Ce fichier est la mémoire vivante du projet : on l'alimente en continu.
- Si une info devient incertaine, la marquer `TODO (date) : …` plutôt que de la
  laisser fausse.
- Si la structure du dépôt change (dossiers, points d'entrée), mettre à jour
  également `README.md` (racine) et `evaluation/README.md` de façon cohérente.
