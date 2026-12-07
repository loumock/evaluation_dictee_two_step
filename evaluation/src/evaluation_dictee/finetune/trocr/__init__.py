"""Fine-tuning de TrOCR : dataset, entraînement (lora|full), évaluation.

Les imports lourds (torch, transformers, peft, datasets) sont différés au
premier usage dans chaque fonction.
"""
