"""Chargement des données : S3 (s3fs) ou local, appariement et références.

Conventions héritées des notebooks du projet (qui tournent sur le SSP Cloud) :

- **S3** : les chemins ``s3://<bucket>/<préfixe>`` sont lus via ``s3fs``
  (endpoint ``AWS_S3_ENDPOINT``, identifiants ``AWS_ACCESS_KEY_ID`` & co.
  injectés sur Onyxia). Sans S3, on utilise des chemins locaux.
- **Appariement** : une page = un scan + une annotation de **même tige**
  (ex. ``1234.png`` + ``1234.json``).
- **Références Scoledit** : annotations JSON avec un champ ``tei`` (TEI XML) ;
  le texte est extrait avec :func:`tei_to_text` (lignes conservées).

Aucune donnée n'est versionnée dans le dépôt (écritures d'élèves mineurs).
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image

#: Racines par défaut des jeux de données.
#:
#: Peut être dépassée par l'expérience (YAML : ``data.scans`` /
#: ``data.annotations``) ; un run reste alors reproductible à partir de sa
#: seule config.
DATA_ROOTS: dict[str, dict[str, str]] = {
    "scoledit-cm2": {
        "scans": "s3://projet-production-ecrits-depp/scoledit/scans/CM2",
        "annotations": "s3://projet-production-ecrits-depp/scoledit/annotation/CM2",
    },
    "dictee-2015": {
        "scans": "s3://projet-production-ecrits-depp/dictee_2015",
        "annotations": "s3://projet-production-ecrits-depp/resultat_dictee_2015.csv",
    },
}

#: Extensions des scans (les .png fournis sont en réalité des TIFF bi-level).
SCAN_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
#: Extensions des annotations Scoledit (JSON avec champ ``tei``) ou TEI brut.
ANNOTATION_EXTS: tuple[str, ...] = (".json", ".xml", ".tei")

_S3_FS = None  # S3FileSystem mis en cache (une connexion par processus)


# ----------------------------------------------------------------------
# Accès fichiers (S3 ou local)
# ----------------------------------------------------------------------


def _s3_endpoint() -> str:
    endpoint = (os.environ.get("AWS_S3_ENDPOINT") or "").strip() or "minio.lab.sspcloud.fr"
    if not endpoint.startswith("http"):
        endpoint = "https://" + endpoint
    return endpoint


def _s3_client():
    """S3FileSystem unique par processus (créé à la première lecture S3)."""
    global _S3_FS
    if _S3_FS is None:
        try:
            import s3fs
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Accès S3 demandé mais s3fs n'est pas installé : ``uv sync`` "
                "(dépendance de base du projet)."
            ) from exc
        if not os.environ.get("AWS_ACCESS_KEY_ID"):
            raise RuntimeError(
                "Accès S3 demandé mais AWS_ACCESS_KEY_ID absent : sur Onyxia les "
                "identifiants sont injectés automatiquement ; hors SSP Cloud, "
                "pointez data.scans / data.annotations du YAML vers des dossiers locaux."
            )
        _S3_FS = s3fs.S3FileSystem(client_kwargs={"endpoint_url": _s3_endpoint()})
    return _S3_FS


def _is_s3(path: str) -> bool:
    return path.startswith("s3://")


def _find(path: str) -> list[str]:
    """Liste les fichiers sous ``path`` (S3 ou local), triés.

    Les chemins S3 sont retournés avec leur préfixe ``s3://`` (le préfixe
    renvoyé par ``s3fs.find`` est relatif à la racine du bucket) : c'est ce
    qui les rend reconnaissables par :func:`_is_s3` et ouvrables par
    :func:`_open_binary` / :func:`_read_bytes`.
    """
    if _is_s3(path):
        prefix = path[len("s3://") :]
        return [f"s3://{p}" for p in sorted(_s3_client().find(prefix))]
    base = Path(path).expanduser()
    if not base.exists():
        raise FileNotFoundError(f"Dossier de données introuvable : {base}")
    return sorted(str(p) for p in base.rglob("*") if p.is_file())


def _read_bytes(path: str) -> bytes:
    if _is_s3(path):
        return _s3_client().cat_file(path[len("s3://") :])
    return Path(path).expanduser().read_bytes()


def _open_binary(path: str):
    if _is_s3(path):
        return _s3_client().open(path[len("s3://") :], "rb")
    return Path(path).expanduser().open("rb")


# ----------------------------------------------------------------------
# Références : TEI -> texte
# ----------------------------------------------------------------------

#: Balises ignorées (trous, métadonnées, figures) — pas de texte attendu.
DROP_TAGS = {"gap", "meta", "figure"}
#: Balises de bloc : chaque fin de balise introduit un retour à la ligne.
BLOCK_TAGS = {"lb", "p", "head", "div", "ab"}


def _local_name(el):
    return etree.QName(el).localname if isinstance(el.tag, str) else None


def _drop(el):
    """Supprime un élément (et son texte) de l'arbre, en conservant le tail."""
    parent, tail, prev = el.getparent(), el.tail or "", el.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + tail
    else:
        parent.text = (parent.text or "") + tail
    parent.remove(el)


def tei_to_text(tei: str, drop_tags: set = DROP_TAGS) -> str:
    """Extrait le texte d'un fragment TEI (lignes conservées, trous retirés).

    Args:
        tei: fragment XML TEI (corps d'annotation Scoledit).
        drop_tags: balises dont le contenu ne compte pas pour la transcription.

    Returns:
        Le texte de référence, une ligne par ``<lb/>`` (ou balise de bloc).
    """
    root = etree.fromstring(f"<root>{tei}</root>")
    for el in list(root.iter()):
        if el is not root and _local_name(el) in drop_tags and el.getparent() is not None:
            _drop(el)
    for el in root.iter():
        if _local_name(el) in BLOCK_TAGS:
            el.tail = "\n" + (el.tail or "")
    text = "".join(root.itertext())
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


# ----------------------------------------------------------------------
# Codes experts (CSV de correction)
# ----------------------------------------------------------------------


def _normalise_copie(nom: str) -> str:
    """Normalise un identifiant de copie : espaces, guillemets, extension.

    Le CSV de correction porte souvent le nom d'image (``dictee_2015_0002.png``)
    ; les scans s'apparient par **tige** (``dictee_2015_0002``).
    """
    nom = nom.strip().strip('"')
    return Path(nom).stem


def load_expert_codes(csv_path: str) -> dict[str, dict[str, str]]:
    """Charge les codes de l'annotateur expert depuis le CSV de correction.

    Séparateur ``;`` (convention DEPP). Deux structures sont reconnues
    d'après l'en-tête (mêmes formats que le site public
    InseeFrLab/evaluation_dictee) :

    - **large** (2015) : colonne d'index, colonne de copie, puis une colonne
      par item (l'en-tête porte les ``item_id`` de la grille) ;
    - **longue** (2021) : une ligne par (copie, item), colonnes ``dictee`` /
      ``num_item`` / ``corrige``.

    Les codes sont conservés **bruts** (``"1"``/``"3"``/``"4"``/``"5"``/
    ``"9"``/``"0"``/``"i"``) : la simplification et la conversion de
    convention se font dans :mod:`evaluation_dictee.coding_metrics`.

    Args:
        csv_path: chemin du CSV de correction (``s3://…`` ou local).

    Returns:
        Dictionnaire ``copy_id -> {item_id: code}`` (copy_id normalisée sans
        extension, codes nettoyés des espaces).

    Raises:
        ValueError: si l'en-tête ne correspond à aucun format connu.
    """
    raw = _read_bytes(csv_path).decode("utf-8")
    reader = csv.reader(io.StringIO(raw), delimiter=";")
    rows = list(reader)
    if not rows:
        return {}
    header = [col.strip().strip('"') for col in rows[0]]
    labels: dict[str, dict[str, str]] = {}
    if "num_item" in header:
        i_copie = header.index("dictee") if "dictee" in header else 0
        i_item = header.index("num_item")
        i_code = header.index("corrige") if "corrige" in header else len(header) - 1
        par_copie: dict[str, dict[str, str]] = {}
        for row in rows[1:]:
            if not row or len(row) <= max(i_copie, i_item, i_code):
                continue
            copie = _normalise_copie(row[i_copie])
            if not copie:
                continue
            par_copie.setdefault(copie, {})[row[i_item].strip()] = row[i_code].strip()
        for copie, codes in par_copie.items():
            labels[copie] = {item: codes[item] for item in sorted(codes)}
        return labels

    item_ids = [col.strip().strip('"') for col in header[2:]]
    if not item_ids:
        raise ValueError(
            f"CSV de correction non reconnu (pas de colonne d'item ni de "
            f"« num_item ») : {csv_path}\nEn-tête : {header}"
        )
    for row in rows[1:]:
        if not row or len(row) < 2 + len(item_ids):
            continue
        copie = _normalise_copie(row[1])
        if not copie:
            continue
        labels[copie] = {item: row[i + 2].strip() for i, item in enumerate(item_ids)}
    return labels


# ----------------------------------------------------------------------
# Accès par jeu de données
# ----------------------------------------------------------------------


class DataAccess:
    """Accès transparent aux données d'un jeu (S3 ou local).

    Args:
        dataset: ``scoledit-cm2`` ou ``dictee-2015``.
        scans: dossier de scans (``s3://…`` ou local), sinon la racine par
            défaut du jeu.
        annotations: dossier d'annotations (Scoledit) ou fichier de codes
            experts (dictée 2015), sinon la racine par défaut du jeu.
    """

    def __init__(
        self,
        dataset: str,
        scans: str | None = None,
        annotations: str | None = None,
    ):
        if dataset not in DATA_ROOTS:
            raise ValueError(
                f"jeu de données inconnu : {dataset!r} (attendu : {tuple(DATA_ROOTS)})"
            )
        root = DATA_ROOTS[dataset]
        self.dataset = dataset
        self.scans = scans or root["scans"]
        self.annotations = annotations or root["annotations"]

    # ------------------------------------------------------------------
    def list_pairs(self) -> list[tuple[str, str, str]]:
        """Liste les pages : ``(page_id, scan_path, annotation_path)``.

        Scoledit : appariement par tige de fichier scan/annotation.
        Dictée 2015 : chaque scan est apparié au CSV de codes experts.
        """
        if self.dataset == "dictee-2015":
            scans = {Path(p).stem: p for p in _find(self.scans) if p.lower().endswith(SCAN_EXTS)}
            if not scans:
                raise FileNotFoundError(f"Aucun scan trouvé dans {self.scans}.")
            return [(i, scans[i], self.annotations) for i in sorted(scans)]

        scans = {Path(p).stem: p for p in _find(self.scans) if p.lower().endswith(SCAN_EXTS)}
        anns = {
            Path(p).stem: p for p in _find(self.annotations) if p.lower().endswith(ANNOTATION_EXTS)
        }
        ids = sorted(set(scans) & set(anns))
        if not ids:
            raise FileNotFoundError(
                f"Aucune paire scan/annotation trouvée dans {self.scans} / {self.annotations}."
            )
        print(f"[data] {len(scans)} scans, {len(anns)} annotations, {len(ids)} paires")
        return [(i, scans[i], anns[i]) for i in ids]

    # ------------------------------------------------------------------
    def select(
        self,
        pairs: list[tuple[str, str, str]],
        limit: int | None,
        seed: int = 0,
    ) -> list[tuple[str, str, str]]:
        """Sous-échantillon déterministe (même convention que les notebooks).

        Args:
            pairs: pages listées par :meth:`list_pairs`.
            limit: nombre de pages, ou None/0 pour tout le corpus.
            seed: graine du sous-échantillon.
        """
        if not limit or limit <= 0 or limit >= len(pairs):
            return list(pairs)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pairs), size=limit, replace=False)
        return [pairs[i] for i in sorted(idx)]

    # ------------------------------------------------------------------
    def load_image(self, path: str) -> Image.Image:
        """Charge une copie en RGB (les .png fournis sont des TIFF bi-level 1 bit).

        Args:
            path: chemin du scan (S3 ou local).

        Returns:
            Image PIL convertie en RGB.
        """
        with _open_binary(path) as f:
            im = Image.open(f)
            im.load()
        return im.convert("RGB")

    # ------------------------------------------------------------------
    def read_reference(self, path: str) -> str:
        """Lit la référence d'une page.

        Scoledit : annotation JSON avec un champ ``tei`` (TEI -> texte) ;
        sinon le contenu textuel du fichier.

        Args:
            path: chemin de l'annotation (S3 ou local).

        Returns:
            Le texte de référence (lignes conservées).
        """
        raw = _read_bytes(path).decode("utf-8")
        if path.lower().endswith(".json"):
            data = json.loads(raw)
            tei = data.get("tei") if isinstance(data, dict) else None
            if tei is None:
                raise ValueError(f"annotation JSON sans champ « tei » : {path}")
            return tei_to_text(tei)
        return raw
