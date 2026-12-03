# Evaluation automatique de dictée pour des élèves de primaire (DEPP × SSP Lab Insee)

Dépôt du projet de correction automatique de la dictée (évaluations CEDRE, CM2).

## Structure du dépôt

```
├── AGENTS.md            # guide de travail pour les agents IA (OpenCode) —
                         # DOIT être maintenu à jour avec le code (règle d'or)
├── evaluation/          # la partie principale : pipeline d'évaluation (CLI + bibliothèque)
│   ├── README.md        #   → comment installer, configurer et exécuter le code
│   ├── src/evaluation_dictee/
│   ├── configs/         #   une expérience = un YAML
│   └── scripts/
└── notebooks/           # exploration / balayage de paramètres (Kraken, TrOCR) —
                         # autosuffisants (propre venv `htr-kraken`), indépendants du package
```

## Démarrage rapide

```bash
cd evaluation
uv sync --extra htr
uv run evaluation-dictee --list-models
uv run evaluation-dictee --config configs/three_stage_scoledit.yaml --limit 5
```

Détails complets (installation, secrets, options, sorties) :
[**`evaluation/README.md`**](evaluation/README.md) — section
[« Comment exécuter le code »](evaluation/README.md#comment-exécuter-le-code).

> Les données (copies scannées, transcriptions, codes experts) sont détenues par
> la DEPP et stockées sur le SSP Cloud (S3) : **aucune donnée n'est versionnée
> dans ce dépôt** (écritures d'élèves mineurs).
