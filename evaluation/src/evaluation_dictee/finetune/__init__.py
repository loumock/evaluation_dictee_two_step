"""Fine-tuning de TrOCR / Kraken sur les données du projet.

Ce package implémente le workflow décrit dans ``README.md`` :

1. construction des paires ligne ↔ texte par **alignement** (le goulot) ;
2. découpage **par élève** (jeu de test figé, anti-fuite faces a/b) ;
3. fine-tuning de TrOCR (LoRA puis complet) et/ou Kraken (CTC) ;
4. évaluation CER/WER + **fidélité aux fautes** + intervalles de confiance
   par élève (bootstrap) ;
5. archivage d'un run (poids, config, commit Git, graine, métriques).

Les imports lourds (torch, transformers, peft, kraken) sont différés au premier
usage : l'import de ce package reste léger. Les données ne quittent jamais le
SSP Cloud et aucune donnée d'élève n'est versionnée.

Ordre des modules :
    normalize  → politique de transcription unique (NFC, fautes conservées)
    pairs      → appariement ligne/texte par alignement (CER sous seuil)
    splits     → découpage par élève (test figé, anti-fuite)
    fidelity   → métriques de fidélité aux fautes + bootstrap par élève
    archive    → archivage d'un run
    trocr/     → dataset, entraînement (lora|full), évaluation
    kraken/    → préparation, entraînement, évaluation
    run_benchmark → orchestration (1 modif à la fois, N graines)
"""
