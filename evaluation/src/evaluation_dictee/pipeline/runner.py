"""Runner de pipeline : compose les stages selon l'approche du RunConfig.

Le runner ne connaît que les **noms de registre** des modèles (pas les
classes) : il instancie le bon module pour chaque étape active.

| approach   | étapes actives                          | modèles |
|------------|------------------------------------------|---------|
| end2end    | vision (lecture + codage)                | vision_model |
| two_stage  | vision (transcription) + codage          | vision_model, coding_model |
| three_stage| segmentation + transcription + codage    | segmenter, transcriber, coding_model |

Sorties (dans ``out_dir``) :
    <run_name>_predictions.jsonl  — une ligne par page (métriques/codes)
    <run_name>_metrics.json       — agrégats du run
    <run_name>_config.yaml        — config résolue (reproductibilité)
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config as config_mod
from .. import registry, trace
from ..data import DataAccess
from ..models import (
    KrakenSegmenter,
    ServedVisionModel,
    TrOCRTranscriber,
    make_coder,
)


class PipelineRunner:
    """Exécute la pipeline décrite par une :class:`RunConfig` résolue.

    Args:
        cfg: RunConfig validé (issue de :func:`evaluation_dictee.config.resolve`).
    """

    def __init__(self, cfg: config_mod.RunConfig):
        self.cfg = cfg
        self.device = cfg.resolved_device()
        self.run_name = cfg.run_name or config_mod.default_run_name(cfg)
        self.out_dir = Path(cfg.out_dir).expanduser()

    @staticmethod
    def _traced(fn, *args, **kwargs):
        """Appel de traçage tolérant aux pannes : le traçage ne doit jamais casser le run."""
        try:
            fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — le traçage est optionnel par design
            print(f"[trace] avertissement : {exc}", file=sys.stderr)

    # ------------------------------------------------------------------
    def plan(self) -> list[str]:
        """Description lisible des étapes (pour --dry-run)."""
        c = self.cfg
        if c.approach == "three_stage":
            return [
                f"segmentation : {c.segmenter} (preset {c.segment_preset or 'par défaut'})",
                f"transcription : {c.transcriber}",
                f"codage : {c.coding_mode}" + (f" [{c.coding_model}]" if c.coding_model else ""),
            ]
        if c.approach == "two_stage":
            transcriber = c.transcriber or c.vision_model
            return [
                f"transcription : {transcriber}",
                f"codage : {c.coding_mode}" + (f" [{c.coding_model}]" if c.coding_model else ""),
            ]
        return [f"vision (lecture + codage) : {c.vision_model}"]

    # ------------------------------------------------------------------
    def _build_models(self) -> dict:
        """Instancie les modèles nécessaires (lazy, selon l'approche)."""
        c = self.cfg
        models: dict = {}
        if c.approach == "three_stage":
            seg_spec = registry.get_model(c.segmenter)
            params = registry.segment_params(seg_spec, c.segment_preset)
            models["segmenter"] = KrakenSegmenter(params, self.device)
            htr_spec = registry.get_model(c.transcriber)
            models["transcriber"] = TrOCRTranscriber(htr_spec.hf_id, self.device, htr_spec.params)
        elif c.approach in ("end2end", "two_stage"):
            models["vision"] = ServedVisionModel(c.vision_model)
        if c.coding_mode in config_mod.CODING_MODES_LLM:
            models["coder"] = make_coder(c.coding_mode, c.coding_model)
        else:
            models["coder"] = make_coder("alignment")
        return models

    # ------------------------------------------------------------------
    def _process_page(self, pair, models, da: DataAccess) -> dict:
        """Traite une page selon l'approche ; une entrée du JSONL en sortie."""
        c = self.cfg
        page_id, scan_path, ann_path = pair
        im = da.load_image(scan_path)
        record: dict = {"id": page_id, "approach": c.approach, "dataset": c.dataset}
        t0 = time.perf_counter()

        if c.approach == "three_stage":
            lines = models["segmenter"].segment(im)
            crops = [models["segmenter"].crop(im, line) for line in lines]
            t_seg = time.perf_counter() - t0
            t1 = time.perf_counter()
            line_texts = models["transcriber"].transcribe(crops) if crops else []
            t_htr = time.perf_counter() - t1
            transcription = "\n".join(line_texts)
            record.update(n_lines=len(lines), t_seg=round(t_seg, 2), t_htr=round(t_htr, 2))

        elif c.approach == "two_stage":
            transcription = models["vision"].transcribe_page(im)
            record.update(n_lines=None)

        else:  # end2end
            raw = models["vision"].code_page(im, self._grid())
            record["raw_codes"] = raw
            transcription = None

        # Étape 3 — codage / évaluation.
        reference = da.read_reference(ann_path) if c.dataset == "scoledit-cm2" else None
        grid = self._grid()
        if c.approach == "end2end":
            record["coding"] = {"kind": "raw", "note": "codes bruts du VLM à parser"}
        elif grid is None and reference is None:
            # Ni grille ni référence : impossible de coder (ex. dictée 2015 sans
            # configs/grille_dictee_2015.json). On note l'absence plutôt que de
            # calculer des métriques contre une référence vide.
            record["coding"] = {
                "kind": "uncoded",
                "note": "ni grille de codage ni référence de transcription : "
                "aucun code produit pour cette page",
            }
        else:
            record["coding"] = models["coder"].code_page(transcription or "", reference, grid)
            # Compléter les métriques de page avec l'info réelle du run.
            m = record["coding"].get("metrics")
            if m is not None:
                m["n_lines_pred"] = record.get("n_lines", 0)
                m["t_seg"] = record.get("t_seg", 0.0)
                m["t_htr"] = record.get("t_htr", 0.0)
        record["t_total"] = round(time.perf_counter() - t0, 2)
        record["transcription"] = transcription
        return record

    # ------------------------------------------------------------------
    def _grid(self) -> dict | None:
        """Charge la grille de codage si elle est versionnée dans configs/.

        La grille officielle (schéma DEPP : ``attendu`` / ``ex_*``) est
        normalisée vers le format interne (``mot`` / ``fautes``) par
        :func:`evaluation_dictee.models.normalize_grid`, et le schéma de la
        config (``grid.scheme``) y est injecté : les codes produits et le
        vocabulaire du prompt LLM en dépendent.
        """
        from ..models import normalize_grid

        candidates = [
            Path(__file__).resolve().parents[3] / "configs" / "grille_dictee_2015.json",
            Path("configs/grille_dictee_2015.json"),
        ]
        for p in candidates:
            if p.is_file():
                grid = normalize_grid(json.loads(p.read_text(encoding="utf-8")))
                grid["scheme"] = self.cfg.grid_scheme
                return grid
        return None

    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Exécute la pipeline sur le (sous-)échantillon de pages.

        Returns:
            Dictionnaire de résultats : ``records`` (par page), ``metrics``
            (agrégats), ``outputs`` (chemins écrits).
        """
        c = self.cfg
        da = DataAccess(c.dataset, c.scans, c.annotations)
        pairs = da.select(da.list_pairs(), c.limit, c.seed)
        n = len(pairs)
        print(f"[run] {n} page{'s' if n != 1 else ''} à traiter (device={self.device})")

        models = self._build_models()
        tracer = trace.get_client()
        session = (
            tracer.start_as_current_session(
                name=self.run_name,
                metadata={"approach": c.approach, "dataset": c.dataset, "limit": c.limit},
            )
            if trace.tracing_enabled()
            else None
        )

        records: list[dict] = []
        use_threads = c.concurrency > 1 and c.approach in ("end2end", "two_stage")
        if use_threads:
            with ThreadPoolExecutor(max_workers=c.concurrency) as ex:
                records = list(ex.map(lambda p: self._process_page(p, models, da), pairs))
        else:
            from tqdm.auto import tqdm

            for pair in tqdm(pairs, desc="pages", unit="copie"):
                records.append(self._process_page(pair, models, da))
                # Trace par copie (étapes imbriquées par module).
                if session is not None:
                    self._traced(session.update, name=self.run_name)

        result = self._finalize(records)
        if session is not None:
            self._traced(session.end)
            self._traced(tracer.flush)
        return result

    # ------------------------------------------------------------------
    def _finalize(self, records: list[dict]) -> dict:
        """Agrège, écrit les sorties, retourne le résumé du run."""
        from ..metrics import aggregate

        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Métriques agrégées (pages ayant des métriques de transcription).
        page_metrics = [
            r["coding"]["metrics"] for r in records if r.get("coding", {}).get("kind") == "page"
        ]
        metrics = aggregate(page_metrics)

        pred_path = self.out_dir / f"{self.run_name}_predictions.jsonl"
        with open(pred_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        metrics_path = self.out_dir / f"{self.run_name}_metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        cfg_path = config_mod.save_config(self.cfg, self.out_dir / f"{self.run_name}_config.yaml")

        print(f"\n[run] terminé : {len(records)} pages")
        if metrics.get("n_pages"):
            print(
                f"  CER strict   = {metrics.get('cer_strict')}\n"
                f"  WER strict   = {metrics.get('wer_strict')}\n"
                f"  CER tolérant = {metrics.get('cer_tolerant')}"
            )
        print(
            "  prédictions : "
            f"{pred_path}\n"
            "  métriques   : "
            f"{metrics_path}\n"
            "  config      : "
            f"{cfg_path}"
        )
        return {"records": records, "metrics": metrics, "outputs": str(self.out_dir)}
