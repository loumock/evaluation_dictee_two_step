"""Segmentation de pages en lignes de texte (Kraken).

Étape 1 de la pipeline ``three_stage``. Deux méthodes :

- ``blla`` : ligne de base + contour (BLLA). Recommandée (meilleur CER au
  balayage).
- ``legacy`` : boîtes binarisées (segmentation classique). À éviter.

Le découpage est **paramétré** par un dictionnaire de paramètres (preset du
registre). ``segment_page`` filtre les lignes trop petites, trie par
ordonnée, et ``crop_line`` découpe chaque ligne (marge + masque optionnel du
contour pour ne garder que la ligne visée).

> Les avertissements Kraken (``Polygonizer failed`` en blla,
> ``Too many connected components`` en legacy) sont **non bloquants** et
> attendus sur l'écriture manuscrite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Line:
    """Une ligne de texte détectée.

    Attributes:
        bbox: boîte englobante ``(x0, y0, x1, y1)`` en pixels.
        y: ordonnée de tri (centre de la ligne ou moyenne de la ligne de base).
        polygon: contour (blla) ou None (legacy).
    """

    bbox: tuple
    y: float
    polygon: list | None = None


class KrakenSegmenter:
    """Segmenter de pages basé sur Kraken (BLLA ou legacy).

    Args:
        params: dictionnaire de paramètres (provenant d'un preset du registre) :
            ``seg_method``, ``scale``, ``no_hlines``, ``min_line_height``,
            ``min_line_width``, ``line_pad``, ``mask_outside_polygon``.
        device: ``cuda`` ou ``cpu``.
        seg_model: chemin vers un ``.mlmodel`` custom, ou None pour le modèle
            BLLA fourni avec Kraken.
    """

    def __init__(self, params: dict, device: str, seg_model: str | None = None):
        self.params = dict(params)
        self.device = device
        # Imports lourds différés (nécessitent kraken + torch).
        from kraken import blla, pageseg
        from kraken.lib import vgsl

        self._blla = blla
        self._pageseg = pageseg
        self._model = vgsl.TorchVGSLModel.load_model(seg_model) if seg_model else None

    # ------------------------------------------------------------------
    def _binarize(self, im, thr: int = 160):
        return im.convert("L").point(lambda p: 255 if p > thr else 0).convert("1")

    def segment(self, im) -> list[Line]:
        """Découpe la page en lignes, filtre les trop petites, trie par ordonnée.

        Args:
            im: image PIL (RGB) de la page.

        Returns:
            Liste de :class:`Line`, triée par ``y``.
        """
        p = self.params
        if p["seg_method"] == "blla":
            seg = self._blla.segment(im, model=self._model, device=self.device)
        else:
            seg = self._pageseg.segment(
                self._binarize(im),
                scale=p.get("scale"),
                no_hlines=p.get("no_hlines", True),
            )
        lines: list[Line] = []
        for line in seg.lines:
            boundary = getattr(line, "boundary", None)
            baseline = getattr(line, "baseline", None)
            if boundary:
                poly = [(float(x), float(y)) for x, y in boundary]
                xs = [pt[0] for pt in poly]
                ys = [pt[1] for pt in poly]
                bbox = (min(xs), min(ys), max(xs), max(ys))
                if baseline:
                    y = float(np.mean([pt[1] for pt in baseline]))
                else:
                    y = (bbox[1] + bbox[3]) / 2
            else:
                bbox = tuple(float(v) for v in line.bbox)
                poly = None
                y = (bbox[1] + bbox[3]) / 2
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if h < p.get("min_line_height", 0) or w < p.get("min_line_width", 0):
                continue
            lines.append(Line(bbox=bbox, y=y, polygon=poly))
        return sorted(lines, key=lambda ln: ln.y)

    def crop(self, im, line: Line):
        """Découpe l'image d'une ligne (marge + masque optionnel des voisins).

        Args:
            im: image PIL de la page.
            line: ligne à découper.

        Returns:
            Image PIL (RGB) de la ligne, prête pour l'HTR.
        """
        from PIL import Image, ImageDraw, ImageFilter

        p = self.params
        pad = p.get("line_pad", 0)
        x0, y0, x1, y1 = line.bbox
        box = (
            max(int(x0) - pad, 0),
            max(int(y0) - pad, 0),
            min(int(x1) + pad, im.width),
            min(int(y1) + pad, im.height),
        )
        crop = im.crop(box)
        if p.get("mask_outside_polygon") and line.polygon:
            mask = Image.new("L", crop.size, 0)
            shifted = [(x - box[0], y - box[1]) for x, y in line.polygon]
            ImageDraw.Draw(mask).polygon(shifted, fill=255)
            mask = mask.filter(ImageFilter.MaxFilter(2 * pad + 1))
            crop = Image.composite(crop, Image.new("RGB", crop.size, (255, 255, 255)), mask)
        return crop
