"""Fine-tuning de Kraken (reconnaissance CTC) sur les paires ligne/texte.

Kraken est piloté par sa ligne de commande ``ketos`` : ce package écrit les
données dans le **path mode** de Kraken (image + ``.gt.txt``), génère un
fichier d'expérience YAML reproductible, puis lance ``ketos train`` /
``ketos test`` en sous-processus.

Notes sur la version : ce code cible **Kraken ≥ 7** (pyproject :
``kraken>=7``). Ce qui a changé par rapport aux docs 5.x (souvent citées) :

- les poids sont des ``.safetensors`` (plus de ``.mlmodel``) ;
- il n'y a plus de ``ketos compile --fixed-splits`` : le découpage train/val
  se fait par **manifestes séparés** (``-t`` / ``-e``), ce qui correspond
  exactement au découpage par élève du projet ;
- la normalisation de référence se règle avec ``-u NFC`` (train ET test).

Les données ne quittent jamais le SSP Cloud ; aucun poids d'élève n'est
versionné (le ``.gitignore`` le fait exprès).
"""
