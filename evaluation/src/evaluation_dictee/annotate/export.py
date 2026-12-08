"""Export des annotations vers les formats consommés par le fine-tuning.

Trois formats de sortie :

- **Paires HTR** (``export_pairs``) : dossier avec images PNG + manifest
  ``pairs.jsonl`` — compatible :func:`finetune.pairs.save_pairs` et
  :func:`finetune.pairs.load_pairs`. Sert à entraîner TrOCR / Kraken HTR.
- **Path mode Kraken** (``export_kraken``) : images ``line_NNNNNN.png`` +
  ``line_NNNNNN.gt.txt`` + manifestes ``.lst`` par split — format d'entraînement
  de Kraken ≥ 7.
- **Référence TEI** (``export_reference``) : un JSON ``{"tei": …}`` par page —
  format d'annotation Scoledit, lisible par
  :func:`data.loaders.read_reference`.

Les images de ligne sont découpées de l'image de page avec une marge
configurable (``line_pad``), dans la même convention que
:meth:`evaluation_dictee.models.segment.KrakenSegmenter.crop`.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .schema import AnnotationStore

# ----------------------------------------------------------------------
# Découpage des lignes (crop)
# ----------------------------------------------------------------------


def crop_line(page_img: Image.Image, bbox: list[int], pad: int = 8) -> Image.Image:
    """Découpe une ligne de l'image de page (marge incluse).

    Convention identique à :meth:`KrakenSegmenter.crop` : ``line_pad`` pixels
    autour de la boîte englobante, borné aux dimensions de la page.

    Args:
        page_img: image PIL de la page (RGB).
        bbox: boîte englobante ``[x0, y0, x1, y1]``.
        pad: marge en pixels (défaut 8, comme le preset ``blla_default``).

    Returns:
        Image PIL (RGB) de la ligne, prête pour l'HTR.
    """
    x0, y0, x1, y1 = bbox
    box = (
        max(int(x0) - pad, 0),
        max(int(y0) - pad, 0),
        min(int(x1) + pad, page_img.width),
        min(int(y1) + pad, page_img.height),
    )
    return page_img.crop(box)


# ----------------------------------------------------------------------
# Export paires HTR (format finetune.pairs)
# ----------------------------------------------------------------------


def export_pairs(
    store: AnnotationStore,
    out_dir: str | Path,
    page_id: str | None = None,
    line_pad: int = 8,
    scans_dir: str | Path | None = None,
) -> Path:
    """Exporte les annotations en paires ligne/texte (format ``save_pairs``).

    Chaque ligne annotée devient une paire ``(image, texte)`` :
    - l'image est le crop de la ligne dans le scan d'origine ;
    - le texte est la transcription annotée (fautes préservées, NFC).

    Le manifest ``pairs.jsonl`` est compatible avec
    :func:`evaluation_dictee.finetune.pairs.load_pairs` : chaque ligne a
    ``{"image", "text", "cer": 0.0, "page_id", "student"}``.
    Le ``cer`` est fixé à 0.0 car c'est une annotation manuelle (pas d'erreur).

    Args:
        store: stockage des annotations.
        out_dir: dossier de destination.
        page_id: limiter à une page, ou None pour toutes.
        line_pad: marge du crop (pixels).
        scans_dir: dossier local des scans (les images source doivent être
            accessibles localement ; les chemins S3 ne sont pas supportés ici).

    Returns:
        Le chemin du manifest ``pairs.jsonl`` écrit.

    Raises:
        FileNotFoundError: si un scan est introuvable.
    """
    from ..finetune.normalize import normalize_line

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "pairs.jsonl"

    annotations = [store.get(page_id)] if page_id else store.all()
    annotations = [a for a in annotations if a is not None]

    with open(manifest, "w", encoding="utf-8") as f:
        k = 0
        for ann in annotations:
            img_path = _resolve_scan(ann.source_image, scans_dir)
            with Image.open(img_path) as im:
                im.load()
                im = im.convert("RGB")
                for ln in ann.lines:
                    if not ln.text.strip():
                        continue
                    crop = crop_line(im, ln.bbox, pad=line_pad)
                    name = f"line_{k:06d}.png"
                    crop.save(out / name)
                    rec = {
                        "image": name,
                        "text": normalize_line(ln.text),
                        "cer": 0.0,
                        "page_id": ann.page_id,
                        "student": ann.student,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    k += 1

    print(f"[export-pairs] {k} paires -> {manifest}")
    return manifest


# ----------------------------------------------------------------------
# Export path mode Kraken
# ----------------------------------------------------------------------


def export_kraken(
    store: AnnotationStore,
    out_dir: str | Path,
    page_id: str | None = None,
    line_pad: int = 8,
    manifest_name: str = "data.lst",
    scans_dir: str | Path | None = None,
) -> Path:
    """Exporte les annotations en path mode Kraken (images + ``.gt.txt`` + ``.lst``).

    Format d'entraînement de Kraken ≥ 7 : chaque ligne est une image
    ``line_NNNNNN.png`` accompagnée de ``line_NNNNNN.gt.txt`` (une ligne de
    texte). Le manifeste ``.lst`` liste les chemins des images.

    Args:
        store: stockage des annotations.
        out_dir: dossier de destination.
        page_id: limiter à une page, ou None pour toutes.
        line_pad: marge du crop (pixels).
        manifest_name: nom du manifeste ``.lst``.
        scans_dir: dossier local des scans.

    Returns:
        Le chemin du manifeste écrit.
    """
    from ..finetune.normalize import normalize_line

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    annotations = [store.get(page_id)] if page_id else store.all()
    annotations = [a for a in annotations if a is not None]

    lines: list[str] = []
    k = 0
    for ann in annotations:
        img_path = _resolve_scan(ann.source_image, scans_dir)
        with Image.open(img_path) as im:
            im.load()
            im = im.convert("RGB")
            for ln in ann.lines:
                if not ln.text.strip():
                    continue
                crop = crop_line(im, ln.bbox, pad=line_pad)
                name = f"line_{k:06d}"
                crop.save(out / f"{name}.png")
                (out / f"{name}.gt.txt").write_text(
                    normalize_line(ln.text) + "\n", encoding="utf-8"
                )
                lines.append(str(out / f"{name}.png"))
                k += 1

    manifest_path = out / manifest_name
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[export-kraken] {k} lignes -> {manifest_path}")
    return manifest_path


# ----------------------------------------------------------------------
# Export référence (format Scoledit : JSON avec champ TEI)
# ----------------------------------------------------------------------


def export_reference(
    store: AnnotationStore,
    out_dir: str | Path,
    page_id: str | None = None,
    scans_dir: str | Path | None = None,
) -> Path:
    """Exporte les annotations comme références (JSON ``{"tei": …}`` par page).

    Format identique aux annotations Scoledit : chaque fichier ``<page_id>.json``
    contient ``{"tei": "<p>Ligne 1</p><p>Ligne 2</p>…"}``. Le texte est
    lisible par :func:`data.loaders.read_reference` et
    :func:`data.loaders.tei_to_text`.

    Args:
        store: stockage des annotations.
        out_dir: dossier de destination.
        page_id: limiter à une page, ou None pour toutes.
        scans_dir: dossier local des scans (non utilisé ici, conservé pour
            l'uniformité de l'API).

    Returns:
        Le dossier écrit.
    """
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    annotations = [store.get(page_id)] if page_id else store.all()
    annotations = [a for a in annotations if a is not None]

    for ann in annotations:
        # Construire un TEI minimal : chaque ligne devient un <p>.
        tei_parts = []
        for ln in ann.lines:
            text = _escape_tei(ln.text)
            tei_parts.append(f"<p>{text}</p>")
        tei = "".join(tei_parts)
        data = {"tei": tei}
        (out / f"{ann.page_id}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"[export-reference] {len(annotations)} pages -> {out}")
    return out


# ----------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------


def _resolve_scan(source_image: str, scans_dir: str | Path | None) -> Path:
    """Résout le chemin local d'un scan.

    Args:
        source_image: chemin original (S3 ou local).
        scans_dir: dossier local des scans (dépassé si fourni).

    Returns:
        Chemin local de l'image.

    Raises:
        FileNotFoundError: si le scan n'est pas accessible localement.
    """
    # Si le chemin est local et existe, on l'utilise directement.
    p = Path(source_image).expanduser()
    if p.is_file():
        return p

    # Sinon, on cherche dans scans_dir en utilisant la tige du fichier.
    if scans_dir is not None:
        stem = Path(source_image).name
        candidate = Path(scans_dir).expanduser() / stem
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Scan introuvable en local : {source_image}. "
        "Fournir --scans-dir avec le dossier local des scans "
        "(les chemins S3 ne sont pas supportés par l'export)."
    )


def _escape_tei(s: str) -> str:
    """Échappe les caractères spéciaux XML pour un contenu TEI."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
