# Exemples de configuration d'expérience (une expérience = un YAML).
#
# - three_stage_scoledit.yaml : découpage Kraken + HTR TrOCR + alignement
#   (pipeline locale, testable sur Scoledit CM2).
# - two_stage_scoledit.yaml   : transcription VLM pleine page + codage
#   (nécessite llm.lab).
# - end2end_dictee.yaml       : lecture + codage en une passe par VLM
#   (cible dictée 2015, nécessite llm.lab + grille).
# - correction_dictee2015.yaml : transcription VLM + correction par LLM
#   (mode `correction` : le LLM joue le correcteur expert — code, correction,
#   confiance, texte corrigé ; nécessite llm.lab + grille).
# - correction_dictee2015_c40.yaml : idem, 40 copies (graine 0, pool vote_400)
#   : l'échantillon commun du site (comparaison + codage sur les mêmes copies).
# - correction_dictee2015_three_stage.yaml : idem en three_stage
#   (Kraken + TrOCR, machine GPU, + llm.lab).
#
# Lancer :  evaluation-dictee --config configs/<nom>.yaml [--limit N]
# Les arguments CLI dépassent les valeurs du YAML.
