"""Types de données de l'annotation manuelle.

Alignés sur les types existants de la pipeline :

- ``bbox`` / ``y`` / ``polygon`` : même structure que
  :class:`evaluation_dictee.models.segment.Line`.
- ``text`` : même champ que le manifest ``pairs.jsonl`` de
  :mod:`evaluation_dictee.finetune.pairs`.
- ``page_id`` / ``student`` : mêmes champs que le ``meta`` des paires.

L'annotation est stockée en JSONL (une entrée par page) dans un dossier
locaux. Aucune donnée ne quitte le SSP Cloud.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AnnotatedLine:
    """Une ligne de texte annotée manuellement.

    Compatible avec :

    - :class:`evaluation_dictee.models.segment.Line` (``bbox``, ``y``) pour la
      segmentation ;
    - le manifest ``pairs.jsonl`` (``text``) pour l'HTR.

    Attributes:
        bbox: boîte englobante ``(x0, y0, x1, y1)`` en pixels de l'image
            d'origine. Même convention que :class:`Line.bbox`.
        y: ordonnée de tri (centre vertical de la ligne). Même convention que
            :class:`Line.y`.
        text: transcription de la ligne (fautes préservées, NFC). Même champ
            que le manifest de paires.
        polygon: contour de la ligne (liste de points ``[[x, y], …]``) ou None.
            Optionnel : utilisé par le masque de découpe du segmenteur.
    """

    bbox: list[int]  # [x0, y0, x1, y1]
    y: float
    text: str
    polygon: list[list[float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Représentation JSON (série JSON, pas numpy)."""
        d: dict[str, Any] = {
            "bbox": list(self.bbox),
            "y": self.y,
            "text": self.text,
        }
        if self.polygon is not None:
            d["polygon"] = self.polygon
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AnnotatedLine:
        """Construit une ligne depuis un dictionnaire JSON.

        Args:
            d: dictionnaire avec les champs ``bbox``, ``y``, ``text``
                (et optionnellement ``polygon``).

        Returns:
            Une instance d':class:`AnnotatedLine`.

        Raises:
            KeyError: si un champ obligatoire est absent.
        """
        return cls(
            bbox=list(d["bbox"]),
            y=float(d["y"]),
            text=str(d.get("text", "")),
            polygon=d.get("polygon"),
        )

    @property
    def width(self) -> int:
        """Largeur de la boîte englobante."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        """Hauteur de la boîte englobante."""
        return self.bbox[3] - self.bbox[1]


@dataclass
class PageAnnotation:
    """Annotation complète d'une page (copie manuscrite).

    Regroupe le découpage en lignes et la transcription de chaque ligne.
    Exportable vers les formats consommés par le projet :

    - **Paires HTR** (``to_pairs``) : compatible
      :func:`evaluation_dictee.finetune.pairs.save_pairs`.
    - **Path mode Kraken** (``to_kraken``) : images + ``.gt.txt``.
    - **Référence TEI** (``to_tei_text``) : texte multi-lignes, même format
      que :func:`evaluation_dictee.data.loaders.tei_to_text`.

    Attributes:
        page_id: identifiant de la page (tige de fichier du scan).
        student: identifiant de l'élève (pour le découpage par élève).
        source_image: chemin du scan d'origine (S3 ou local).
        lines: lignes annotées, triées par ordonnée (``y``).
        meta: métadonnées supplémentaires (niveau scolaire, etc.).
    """

    page_id: str
    student: str
    source_image: str
    lines: list[AnnotatedLine] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Trie les lignes par ordonnée (ordre de lecture)."""
        self.lines.sort(key=lambda ln: ln.y)

    # ------------------------------------------------------------------
    # Sérialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Représentation JSON complète (stockage JSONL)."""
        d: dict[str, Any] = {
            "page_id": self.page_id,
            "student": self.student,
            "source_image": self.source_image,
            "lines": [ln.to_dict() for ln in self.lines],
        }
        if self.meta:
            d["meta"] = self.meta
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PageAnnotation:
        """Construit une annotation depuis un dictionnaire JSON.

        Args:
            d: dictionnaire (ligne du JSONL ou réponse API).

        Returns:
            Une instance d':class:`PageAnnotation`.
        """
        return cls(
            page_id=d["page_id"],
            student=d.get("student", ""),
            source_image=d.get("source_image", ""),
            lines=[AnnotatedLine.from_dict(ln) for ln in d.get("lines", [])],
            meta=d.get("meta", {}),
        )

    def to_json(self) -> str:
        """Sérialise en JSON (une ligne, pour le JSONL)."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> PageAnnotation:
        """Désérialise depuis une ligne JSON."""
        return cls.from_dict(json.loads(s))

    # ------------------------------------------------------------------
    # Export vers les formats du projet
    # ------------------------------------------------------------------

    def to_tei_text(self) -> str:
        """Extrait le texte de référence multi-lignes.

        Format identique à la sortie de
        :func:`evaluation_dictee.data.loaders.tei_to_text` : une ligne par
        ``AnnotatedLine``, espaces compressés.

        Returns:
            Le texte de référence (lignes séparées par ``\\n``).
        """
        return "\n".join(ln.text for ln in self.lines if ln.text.strip())

    def line_crops_info(self) -> list[dict[str, Any]]:
        """Informations pour découper les lignes (compatible pairs).

        Returns:
            Liste de dictionnaires ``{"bbox", "text", "y"}`` — chaque entrée
            correspond à un crop de l'image d'origine.
        """
        return [{"bbox": list(ln.bbox), "text": ln.text, "y": ln.y} for ln in self.lines]

    # ------------------------------------------------------------------
    # Propriétés
    # ------------------------------------------------------------------

    @property
    def n_lines(self) -> int:
        """Nombre de lignes annotées."""
        return len(self.lines)

    @property
    def n_chars(self) -> int:
        """Nombre total de caractères transcrits."""
        return sum(len(ln.text) for ln in self.lines)

    @property
    def is_complete(self) -> bool:
        """True si toutes les lignes ont une transcription non vide."""
        return all(ln.text.strip() for ln in self.lines)


# ----------------------------------------------------------------------
# Stockage JSONL
# ----------------------------------------------------------------------


class AnnotationStore:
    """Stockage local des annotations (fichier JSONL, une page par ligne).

    Le fichier est atomique : chaque sauvegarde réécrit le fichier complet
    (les jeux d'annotation restent petits : dizaines à centaines de pages).

    Args:
        path: chemin du fichier JSONL (créé si absent).

    Raises:
        FileNotFoundError: si le dossier parent n'existe pas.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._annotations: dict[str, PageAnnotation] = {}
        self._load()

    def _load(self) -> None:
        """Charge les annotations existantes du fichier JSONL."""
        if not self.path.is_file():
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ann = PageAnnotation.from_json(line)
                self._annotations[ann.page_id] = ann

    def save(self) -> None:
        """Écrit le fichier JSONL (tri par page_id pour la stabilité)."""
        with open(self.path, "w", encoding="utf-8") as f:
            for pid in sorted(self._annotations):
                f.write(self._annotations[pid].to_json() + "\n")

    # ------------------------------------------------------------------

    def get(self, page_id: str) -> PageAnnotation | None:
        """Récupère l'annotation d'une page (None si absente)."""
        return self._annotations.get(page_id)

    def upsert(self, ann: PageAnnotation) -> None:
        """Insère ou remplace l'annotation d'une page (non sauvegardé)."""
        self._annotations[ann.page_id] = ann

    def delete(self, page_id: str) -> bool:
        """Supprime une annotation. Returns: True si elle existait."""
        return self._annotations.pop(page_id, None) is not None

    def list_ids(self) -> list[str]:
        """Liste les identifiants de pages annotées (triés)."""
        return sorted(self._annotations)

    def all(self) -> list[PageAnnotation]:
        """Toutes les annotations, triées par page_id."""
        return [self._annotations[pid] for pid in sorted(self._annotations)]

    def __len__(self) -> int:
        return len(self._annotations)
