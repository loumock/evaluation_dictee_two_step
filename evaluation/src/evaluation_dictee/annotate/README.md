# Outil d'annotation manuelle

Annotation de copies manuscrites : **découpage en lignes** + **transcription**
de chaque ligne. Sert à produire des données de référence de qualité pour le
fine-tuning de la segmentation (Kraken) et de la reconnaissance HTR (TrOCR /
Kraken).

## Principe

L'annotateur :

1. Ouvre le navigateur sur l'URL du serveur ;
2. Parcourt les pages (clavier ← / →) ;
3. Ajuste le découpage en lignes (glisser les bords sur l'image) ;
4. Tape la transcription de chaque ligne (panneau latéral) ;
5. Sauvegarde (Ctrl+S) ;
6. Exporte les annotations dans le format voulu.

L'outil est **local** : aucune donnée ne quitte la machine. Le serveur
utilise uniquement la bibliothèque standard Python (aucune dépendance
externe) et le frontend est du HTML/JS vanilla.

## Lancement

Depuis `evaluation/` :

```bash
# Jeu de données Scoledit CM2 (scans S3)
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 --port 8080

# Avec un dossier local de scans (recommandé pour l'annotation)
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 \
    --scans /chemin/vers/les/scans --port 8080

# Limiter à 20 pages, graine 42
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 \
    --limit 20 --seed 42 --port 8080
```

Puis ouvrir `http://localhost:8080` dans un navigateur.

### Options CLI

| Option | Défaut | Description |
|---|---|---|
| `--dataset` | `scoledit-cm2` | Jeu de données (`scoledit-cm2`, `dictee-2015`) |
| `--scans` | (défaut du jeu) | Dossier de scans (S3 ou local) |
| `--annotations` | (défaut du jeu) | Dossier d'annotations |
| `--limit` | 0 (tout) | Nombre de pages |
| `--seed` | 0 | Graine du sous-échantillon |
| `--port` | 8080 | Port HTTP |
| `--host` | 127.0.0.1 | Hôte |
| `--store` | `~/annotations/<dataset>.jsonl` | Fichier de stockage |
| `--export-dir` | `~/annotations/export` | Dossier d'export par défaut |

## Types de données

Les types sont alignés sur ceux de la pipeline :

| Champ | Source | Usage |
|---|---|---|
| `bbox: [x0, y0, x1, y1]` | `Line.bbox` (segment.py) | Boîte englobante de la ligne |
| `y: float` | `Line.y` (segment.py) | Ordonnée de tri |
| `polygon: [[x, y], …]` | `Line.polygon` (segment.py) | Contour (optionnel) |
| `text: str` | `pairs.jsonl` (finetune/pairs.py) | Transcription de la ligne |
| `page_id: str` | `meta` des paires | Identifiant de page |
| `student: str` | `meta` des paires | Identifiant d'élève |

Le format de stockage est du **JSONL** (une page par ligne) :

```json
{"page_id": "1234", "student": "1234", "source_image": "…/1234.png",
 "lines": [
   {"bbox": [50, 100, 1500, 155], "y": 127.5, "text": "C'est un texte"},
   {"bbox": [45, 170, 1480, 230], "y": 200.0, "text": "écrit par un élève"}
 ]}
```

## Formats d'export

| Format | Commande | Usage |
|---|---|---|
| **Paires HTR** | Export → Paires | Entraînement TrOCR / Kraken HTR. Compatible `finetune.pairs.load_pairs`. |
| **Path mode Kraken** | Export → Kraken | Entraînement Kraken ≥ 7 (images + `.gt.txt` + `.lst`). |
| **Référence TEI** | Export → Réf. | Format Scoledit (`{"tei": "…"}`), lisible par `read_reference`. |

Les exports sont disponibles depuis le bouton « Export » dans l'interface,
ou via l'API :

```
GET /api/export/pairs?out_dir=~/annotations/export/pairs
GET /api/export/kraken?out_dir=~/annotations/export/kraken
GET /api/export/reference?out_dir=~/annotations/export/reference
```

### Pipeline d'export vers le fine-tuning

```bash
# 1. Annoter (serveur)
uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 \
    --scans ~/data/scans --port 8080

# 2. Exporter les paires (depuis l'interface ou API)
#    → ~/annotations/export/pairs/pairs.jsonl + line_*.png

# 3. Découper par élève
uv run python -m evaluation_dictee.finetune.run_benchmark split \
    --pairs ~/annotations/export/pairs --out ~/htr_kraken_outputs/finetune/splits

# 4. Baseline + entraînement (voir finetune/README.md)
uv run python -m evaluation_dictee.finetune.run_benchmark baseline \
    --base trocr-large-fr --test ~/htr_kraken_outputs/finetune/splits/test
```

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/api/pages` | Liste des pages + statut d'annotation |
| GET | `/api/pages/<id>/image` | Image de la page (PNG) |
| GET | `/api/pages/<id>/annotation` | Annotation existante (ou null) |
| POST | `/api/pages/<id>/annotation` | Sauvegarder une annotation |
| GET | `/api/progress` | Statistiques de progression |

> **Contrat de sauvegarde** : le champ `source_image` (chemin du scan
> d'origine) est **rempli par le serveur** au POST — le client ne l'envoie pas.
> C'est ce champ que les exports (`/api/export/…`) utilisent pour retrouver
> l'image et découper les lignes.
| GET | `/api/export/pairs?out_dir=…` | Export paires HTR |
| GET | `/api/export/kraken?out_dir=…` | Export path mode Kraken |
| GET | `/api/export/reference?out_dir=…` | Export référence TEI |

## Raccourcis clavier

| Touche | Action |
|---|---|
| `←` / `→` | Page précédente / suivante |
| `A` | Ajouter une ligne |
| `Suppr` / `Retour arrière` | Supprimer la ligne sélectionnée |
| `Ctrl+S` | Sauvegarder |
| `+` / `−` | Zoom avant / arrière |
| `0` | Ajuster à la fenêtre |
| `Entrée` (dans un input) | Passer à la ligne suivante |
| `↑` / `↓` (dans un input) | Ligne précédente / suivante |

## Modules

| Module | Rôle |
|---|---|
| `schema.py` | Types de données (`AnnotatedLine`, `PageAnnotation`, `AnnotationStore`) |
| `server.py` | Serveur HTTP (stdlib) + API JSON |
| `export.py` | Export vers les formats du projet (paires, Kraken, TEI) |
| `static/` | Frontend (HTML/JS/CSS vanilla, aucune dépendance) |

## Contraintes

- **Aucune donnée ne quitte le SSP Cloud** : le serveur écoute en local
  (`127.0.0.1` par défaut).
- **Aucune donnée d'élève versionnée** : le fichier JSONL de stockage est
  dans `~/annotations/` (hors dépôt).
- **Fautes préservées** : la transcription est telle que l'élève l'a écrite
  (aucune normalisation orthographique).
