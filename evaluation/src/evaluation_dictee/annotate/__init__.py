"""Outil d'annotation manuelle de copies manuscrites (découpage en lignes + transcription).

Permet à un annotateur de :

1. **Découper proprement** une copie en lignes de texte (boîtes englobantes
   ajustables) — pour le fine-tuning de la **segmentation** (Kraken) ;
2. **Transcrire** chaque ligne — pour le fine-tuning de la **reconnaissance**
   HTR (TrOCR / Kraken).

Les types de données sont alignés sur ceux de la pipeline :

- :class:`AnnotatedLine` reprend les champs de
  :class:`evaluation_dictee.models.segment.Line` (``bbox``, ``y``, ``polygon``)
  + le texte (format paires de :mod:`finetune.pairs`).
- :class:`PageAnnotation` est exportable vers les trois formats consommés par
  le projet : paires (HTR), path mode Kraken, et référence TEI.

Lancement (depuis ``evaluation/``) :

    uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 --port 8080

Puis ouvrir ``http://localhost:8080`` dans un navigateur.

Aucune dépendance externe n'est requise : le serveur utilise la bibliothèque
standard Python (``http.server``) et le frontend est du HTML/JS vanilla.
"""
