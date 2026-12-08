"""Serveur HTTP de l'outil d'annotation (bibliothèque standard uniquement).

Sert les fichiers statiques (HTML/JS/CSS) et une API JSON pour :

- lister les pages du jeu de données ;
- charger/sauvegarder les annotations ;
- servir les images de pages ;
- exporter les annotations (paires, Kraken, référence).

Lancement :

    uv run python -m evaluation_dictee.annotate --dataset scoledit-cm2 --port 8080

Le serveur tourne en mode mono-thread (suffisant pour un usage local par
un seul annotateur). Aucune dépendance externe n'est requise.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .schema import AnnotationStore, PageAnnotation

#: Dossier des fichiers statiques (HTML/JS/CSS).
_STATIC_DIR = Path(__file__).parent / "static"


class AnnotateHandler(BaseHTTPRequestHandler):
    """Handler HTTP : API JSON + fichiers statiques.

    Args (injectés par le serveur parent) :
        pages: liste des tuples ``(page_id, scan_path, annotation_path)``.
        store: stockage des annotations.
        da: instance de :class:`DataAccess` pour charger les images.
        export_dir: dossier par défaut pour les exports.
    """

    # Injectés par serve() avant la création du serveur.
    pages: list[tuple[str, str, str]]
    store: AnnotationStore
    da: object  # DataAccess
    export_dir: Path

    # ------------------------------------------------------------------
    # Routage
    # ------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            self._serve_file(_STATIC_DIR / "index.html", "text/html")
        elif path.startswith("/static/"):
            filename = path[len("/static/") :]
            self._serve_static(filename)
        elif path == "/api/pages":
            self._api_pages()
        elif path.startswith("/api/pages/") and path.endswith("/image"):
            self._api_page_image(path)
        elif path.startswith("/api/pages/") and path.endswith("/annotation"):
            self._api_get_annotation(path)
        elif path == "/api/progress":
            self._api_progress()
        elif path == "/api/export/pairs":
            self._api_export_pairs()
        elif path == "/api/export/kraken":
            self._api_export_kraken()
        elif path == "/api/export/reference":
            self._api_export_reference()
        elif path == "/api/export/pairs-split" or path == "/api/export/kraken-split":
            self._api_export_split(path)
        else:
            self._json(404, {"error": f"route inconnue : {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/pages/") and path.endswith("/annotation"):
            self._api_save_annotation(path)
        else:
            self._json(404, {"error": f"route inconnue : {path}"})

    # ------------------------------------------------------------------
    # API : pages
    # ------------------------------------------------------------------

    def _api_pages(self) -> None:
        """GET /api/pages : liste les pages avec leur statut d'annotation."""
        annotated = set(self.store.list_ids())
        out = []
        for page_id, _scan_path, _ann_path in self.pages:
            ann = self.store.get(page_id)
            out.append(
                {
                    "page_id": page_id,
                    "annotated": page_id in annotated,
                    "n_lines": ann.n_lines if ann else 0,
                    "complete": ann.is_complete if ann else False,
                }
            )
        self._json(200, {"pages": out, "total": len(out), "annotated": len(annotated)})

    def _api_progress(self) -> None:
        """GET /api/progress : statistique de progression."""
        total = len(self.pages)
        annotated = len(self.store)
        complete = sum(1 for a in self.store.all() if a.is_complete)
        self._json(
            200,
            {
                "total": total,
                "annotated": annotated,
                "complete": complete,
                "percent": round(100 * annotated / total, 1) if total else 0,
            },
        )

    # ------------------------------------------------------------------
    # API : images
    # ------------------------------------------------------------------

    def _api_page_image(self, path: str) -> None:
        """GET /api/pages/<id>/image : sert l'image de la page en PNG."""
        page_id = path.split("/")[3]
        pair = next((p for p in self.pages if p[0] == page_id), None)
        if pair is None:
            self._json(404, {"error": f"page inconnue : {page_id}"})
            return
        try:
            im = self.da.load_image(pair[1])
        except Exception as exc:
            self._json(500, {"error": f"échec du chargement : {exc}"})
            return
        import io

        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        data = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------------
    # API : annotations
    # ------------------------------------------------------------------

    def _api_get_annotation(self, path: str) -> None:
        """GET /api/pages/<id>/annotation : retourne l'annotation existante."""
        page_id = path.split("/")[3]
        ann = self.store.get(page_id)
        if ann is None:
            self._json(200, {"annotation": None})
        else:
            self._json(200, {"annotation": ann.to_dict()})

    def _api_save_annotation(self, path: str) -> None:
        """POST /api/pages/<id>/annotation : sauvegarde une annotation.

        Body JSON :
            {"student": "...",
             "lines": [{"bbox": [x0,y0,x1,y1], "y": 40.0, "text": "..."}],
             "meta": {...}}

        Le ``source_image`` est rempli **par le serveur** à partir de la liste
        des pages : c'est l'unique source fiable du chemin du scan, et c'est
        ce champ que les exports utilisent pour retrouver l'image d'origine.
        """
        page_id = path.split("/")[3]
        # Autorité du serveur : le chemin du scan d'origine (pas du client).
        pair = next((p for p in self.pages if p[0] == page_id), None)

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            self._json(400, {"error": f"JSON invalide : {exc}"})
            return

        data["page_id"] = page_id
        if pair is not None:
            data["source_image"] = pair[1]
        ann = PageAnnotation.from_dict(data)
        self.store.upsert(ann)
        self.store.save()
        self._json(200, {"saved": True, "page_id": page_id, "n_lines": ann.n_lines})

    # ------------------------------------------------------------------
    # API : exports
    # ------------------------------------------------------------------

    def _api_export_pairs(self) -> None:
        """GET /api/export/pairs?out_dir=... : export au format paires HTR."""
        from .export import export_pairs

        qs = parse_qs(urlparse(self.path).query)
        out_dir = qs.get("out_dir", [str(self.export_dir / "pairs")])[0]
        scans_dir = qs.get("scans_dir", [None])[0]
        try:
            manifest = export_pairs(self.store, out_dir, scans_dir=scans_dir)
            self._json(200, {"exported": str(manifest), "type": "pairs"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _api_export_kraken(self) -> None:
        """GET /api/export/kraken?out_dir=... : export au format path mode Kraken."""
        from .export import export_kraken

        qs = parse_qs(urlparse(self.path).query)
        out_dir = qs.get("out_dir", [str(self.export_dir / "kraken")])[0]
        scans_dir = qs.get("scans_dir", [None])[0]
        try:
            manifest = export_kraken(self.store, out_dir, scans_dir=scans_dir)
            self._json(200, {"exported": str(manifest), "type": "kraken"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _api_export_reference(self) -> None:
        """GET /api/export/reference?out_dir=... : export au format référence TEI."""
        from .export import export_reference

        qs = parse_qs(urlparse(self.path).query)
        out_dir = qs.get("out_dir", [str(self.export_dir / "reference")])[0]
        try:
            out = export_reference(self.store, out_dir)
            self._json(200, {"exported": str(out), "type": "reference"})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _api_export_split(self, path: str) -> None:
        """Export avec découpage par élève (splits train/val/test)."""
        from ..finetune.splits import student_split
        from .export import export_kraken, export_pairs

        qs = parse_qs(urlparse(self.path).query)
        out_dir = Path(qs.get("out_dir", [str(self.export_dir / "split")])[0]).expanduser()
        scans_dir = qs.get("scans_dir", [None])[0]
        test_frac = float(qs.get("test_frac", ["0.2"])[0])
        val_frac = float(qs.get("val_frac", ["0.1"])[0])
        seed = int(qs.get("seed", ["0"])[0])
        fmt = "pairs" if "pairs" in path else "kraken"

        # Découper les pages annotées par élève.
        students = sorted({a.student for a in self.store.all()})
        if len(students) < 3:
            self._json(400, {"error": f"pas assez d'élèves ({len(students)} < 3) pour un split"})
            return
        buckets = student_split(students, test_frac=test_frac, val_frac=val_frac, seed=seed)

        # Exporter chaque bucket.
        results = {}
        for bucket, bucket_students in buckets.items():
            bucket_pages = [a.page_id for a in self.store.all() if a.student in bucket_students]
            if not bucket_pages:
                continue
            bucket_out = out_dir / bucket
            if fmt == "pairs":
                manifest = export_pairs(self.store, bucket_out, scans_dir=scans_dir)
            else:
                manifest = export_kraken(self.store, bucket_out, scans_dir=scans_dir)
            results[bucket] = str(manifest)

        self._json(200, {"exported": results, "type": f"{fmt}-split", "buckets": buckets})

    # ------------------------------------------------------------------
    # Fichiers statiques
    # ------------------------------------------------------------------

    def _serve_static(self, filename: str) -> None:
        """Sert un fichier du dossier static/."""
        # Sécurité : pas de .. ou de /
        if ".." in filename or "/" in filename:
            self._json(403, {"error": "accès interdit"})
            return
        path = _STATIC_DIR / filename
        if not path.is_file():
            self._json(404, {"error": f"fichier introuvable : {filename}"})
            return
        content_type = {
            ".html": "text/html",
            ".js": "application/javascript",
            ".css": "text/css",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        self._serve_file(path, content_type)

    def _serve_file(self, path: Path, content_type: str) -> None:
        """Sert un fichier local."""
        if not path.is_file():
            self._json(404, {"error": "introuvable"})
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _json(self, status: int, data: dict) -> None:
        """Renvoie une réponse JSON."""
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Supprime le log par défaut (trop verbose pour un usage local)."""
        pass


# ----------------------------------------------------------------------
# Lancement du serveur
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur d'arguments CLI.

    Returns:
        Le parseur avec les options du serveur d'annotation.
    """
    p = argparse.ArgumentParser(
        description="Outil d'annotation manuelle (découpage en lignes + transcription).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        default="scoledit-cm2",
        choices=["scoledit-cm2", "dictee-2015"],
        help="jeu de données (défaut : scoledit-cm2)",
    )
    p.add_argument("--scans", default=None, help="dossier de scans (S3 ou local)")
    p.add_argument("--annotations", default=None, help="dossier d'annotations")
    p.add_argument("--limit", type=int, default=0, help="nombre de pages (0 = tout)")
    p.add_argument("--seed", type=int, default=0, help="graine du sous-échantillon")
    p.add_argument("--port", type=int, default=8080, help="port HTTP (défaut : 8080)")
    p.add_argument("--host", default="127.0.0.1", help="hôte (défaut : 127.0.0.1)")
    p.add_argument(
        "--store",
        default=None,
        help="chemin du fichier JSONL de stockage (défaut : ~/annotations/<dataset>.jsonl)",
    )
    p.add_argument(
        "--export-dir",
        default=None,
        help="dossier d'export par défaut (défaut : ~/annotations/export)",
    )
    return p


def serve(argv: list[str] | None = None) -> int:
    """Lance le serveur d'annotation.

    Args:
        argv: arguments CLI (None = sys.argv).

    Returns:
        Code de retour (0 = succès, 130 = Ctrl+C).
    """
    args = build_parser().parse_args(argv)

    # Charger les données.
    from ..data import DataAccess

    da = DataAccess(args.dataset, args.scans, args.annotations)
    pages = da.list_pairs()
    pages = da.select(pages, args.limit or None, seed=args.seed)
    print(f"[annotate] {len(pages)} pages ({args.dataset})")

    # Stockage des annotations.
    store_path = (
        Path(args.store).expanduser()
        if args.store
        else Path(f"~/annotations/{args.dataset}.jsonl").expanduser()
    )
    store = AnnotationStore(store_path)
    print(f"[annotate] stockage : {store_path} ({len(store)} pages déjà annotées)")

    # Dossier d'export.
    export_dir = (
        Path(args.export_dir).expanduser()
        if args.export_dir
        else Path("~/annotations/export").expanduser()
    )

    # Injection des données dans le handler.
    AnnotateHandler.pages = pages
    AnnotateHandler.store = store
    AnnotateHandler.da = da
    AnnotateHandler.export_dir = export_dir

    # Démarrage du serveur.
    server = HTTPServer((args.host, args.port), AnnotateHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"\n[annotate] serveur démarré : {url}")
    print("[annotate] Ctrl+C pour arrêter.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[annotate] serveur arrêté.")
        return 130
    finally:
        server.server_close()
    return 0
