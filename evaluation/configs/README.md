# Exemples de configuration d'expérience (une expérience = un YAML).
#
# - three_stage_scoledit.yaml : découpage Kraken + HTR TrOCR + alignement
#   (pipeline locale, testable sur Scoledit CM2).
# - two_stage_scoledit.yaml   : transcription VLM pleine page + codage
#   (nécessite llm.lab).
# - end2end_dictee.yaml       : lecture + codage en une passe par VLM
#   (cible dictée 2015, nécessite llm.lab + grille).
#
# Lancer :  evaluation-dictee --config configs/<nom>.yaml [--limit N]
# Les arguments CLI dépassent les valeurs du YAML.
