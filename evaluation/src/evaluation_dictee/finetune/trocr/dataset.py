"""Dataset TrOCR : lignes → (image, texte) prêts pour l'entraînement.

Le modèle est un ``VisionEncoderDecoderModel`` (image → séquence texte). Les
positions de **padding** des labels sont mises à ``-100`` pour être ignorées
par la perte ; avant de les décoder pour le CER, on les remet à l'identifiant
pad.
"""

from __future__ import annotations

from PIL import Image


def resize_line(im: Image.Image, height: int = 48, max_width: int = 800) -> Image.Image:
    """Redimensionne une ligne (hauteur fixe, largeur proportionnelle, plafonnée).

    Args:
        im: image PIL de la ligne.
        height: hauteur cible (48 par défaut, standard TrOCR).
        max_width: largeur maximale (plafonne les très longues lignes).

    Returns:
        L'image redimensionnée (RGB).
    """
    w, h = im.size
    if h <= 0:
        raise ValueError("image de ligne vide")
    new_w = max(1, min(round(w * height / h), max_width))
    return im.convert("RGB").resize((new_w, height), Image.LANCZOS)


def make_dataset(pairs, height: int = 48, max_width: int = 800):
    """Construit un ``datasets.Dataset`` à partir de paires ``(image, texte, …)``.

    Args:
        pairs: itérable dont chaque élément expose ``item[0]`` = image PIL et
            ``item[1]`` = texte (tuples de 3 ou 4 éléments de ``pairs.py``).
        height: hauteur cible des lignes.
        max_width: largeur maximale.

    Returns:
        Un ``datasets.Dataset`` avec les colonnes ``image`` et ``text``.

    Raises:
        ValueError: s'il ne reste aucune paire non vide.
    """
    from datasets import Dataset

    images, texts = [], []
    for item in pairs:
        text = item[1].strip()
        if not text:
            continue
        images.append(resize_line(item[0], height, max_width))
        texts.append(text)
    if not images:
        raise ValueError("aucune paire non vide pour construire le dataset")
    return Dataset.from_dict({"image": images, "text": texts})


def make_collate(processor, max_length: int = 64):
    """Collate : images → ``pixel_values``, texte → ``labels`` (pad = ``-100``).

    Args:
        processor: ``TrOCRProcessor`` (son ``text_tokenizer`` est le décodeur).
        max_length: longueur maximale des séquences de texte.

    Returns:
        La fonction collate attendue par le ``Trainer``.
    """

    def collate(batch):
        pv = processor(images=[b["image"] for b in batch], return_tensors="pt").pixel_values
        enc = processor.text_tokenizer(
            [b["text"] for b in batch],
            padding=True,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        labels = enc.input_ids
        pad = processor.text_tokenizer.pad_token_id
        labels[labels == pad] = -100
        return {"pixel_values": pv, "labels": labels}

    return collate
