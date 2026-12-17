"""Escritura de las salidas de diagnóstico de una imagen en ``component_tests/outputs/``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diagnostics.layout_overlay import LayoutOverlay
from diagnostics.paragraph_overlay import ParagraphOverlay
from diagnostics.paths import DIAGNOSTIC_PATHS, DiagnosticPaths
from diagnostics.processing import DiagnosedImage, LayoutDetection
from ocr.internal.layout import ParagraphSegmenter
from ocr.internal.reader import render_markdown


def _rounded(box) -> list[float]:
    return [round(float(value), 1) for value in box]


def _json_safe(value: Any) -> Any:
    """El informe del motor sin los valores que no se pueden serializar."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class DiagnosticWriter:
    """Escribe las salidas de cada imagen en su carpeta (ver :class:`DiagnosticPaths`).

    Las carpetas no se vacían entre ejecuciones: cada fichero se sobrescribe. Un
    fallo de disco no rompe la lectura: queda en ``DiagnosedImage.write_errors``.
    """

    def __init__(self, paths: DiagnosticPaths = DIAGNOSTIC_PATHS) -> None:
        self.paths = paths

    def write_layout(self, detection: LayoutDetection) -> list[Path]:
        """``01_layout/<id>.png`` (anotada) y ``<id>.json`` (valores)."""
        if detection.regions is None or detection.image is None:
            return []
        folder = self.paths.layout
        folder.mkdir(parents=True, exist_ok=True)
        picture, values = folder / f"{detection.name}.png", folder / f"{detection.name}.json"
        LayoutOverlay.annotate(detection.image, detection.regions).save(picture)
        record = LayoutOverlay.record(
            f"{detection.name}.png", detection.width, detection.height, detection.regions
        )
        values.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return [picture, values]

    def write_processed(self, processed: DiagnosedImage) -> None:
        """Escribe todas las salidas de la lectura; anota en ``processed`` los errores."""
        steps: list[tuple[str, Callable[[DiagnosedImage], list[Path]]]] = [
            ("02_regions", self.write_regions),
            ("03_lines", self.write_lines),
            ("04_paragraphs", self.write_paragraphs),
            ("00_run/images", self.write_report),
        ]
        for label, step in steps:
            try:
                step(processed)
            except Exception as exc:  # noqa: BLE001 - una salida no debe romper las demás
                processed.write_errors.append(f"{label}: {type(exc).__name__}: {exc}")

    def write_regions(self, processed: DiagnosedImage) -> list[Path]:
        """``02_regions/<id>.md`` con un comentario por parte, y los recortes ``<id>_<parte>.png``."""
        folder = self.paths.regions
        folder.mkdir(parents=True, exist_ok=True)
        blocks = [
            f"<!-- {name} -->\n" + render_markdown([reading]).strip("\n")
            for name, reading in processed.named_readings()
        ]
        text = folder / f"{processed.name}.md"
        text.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        written = [text]
        for old in folder.glob(f"{processed.name}_*.png"):
            old.unlink()
        for name, reading in processed.named_readings():
            if reading.image is None:
                continue
            piece = folder / f"{processed.name}_{name}.png"
            reading.image.save(piece)
            written.append(piece)
        return written

    def write_lines(self, processed: DiagnosedImage) -> list[Path]:
        """``03_lines/<id>.json``: las líneas de cada parte con cajas, palabras y confianza."""
        payload = [
            {
                "region": name,
                "kind": reading.region.kind,
                "lines": [
                    {
                        "text": line.text,
                        "bbox": list(line.bbox),
                        "group": getattr(line, "group", 0),
                        "size": line.size,
                        "conf": line.conf,
                        "words": [
                            {"text": word.text, "bbox": list(word.bbox), "conf": word.conf}
                            for word in line.words
                        ],
                    }
                    for line in reading.lines
                ],
            }
            for name, reading in processed.named_readings()
        ]
        folder = self.paths.lines
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{processed.name}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return [target]

    def write_paragraphs(self, processed: DiagnosedImage) -> list[Path]:
        """``04_paragraphs/<id>.json`` (párrafos con sangría y huecos) y ``<id>.png`` (anotada)."""
        payload = []
        for name, reading in processed.named_readings():
            payload.append(
                {
                    "region": name,
                    "kind": reading.region.kind,
                    # Párrafos de producción: los del Markdown, con las líneas en blanco medidas.
                    "spaced": [
                        {
                            "text": paragraph.text,
                            "bbox": _rounded(paragraph.bbox),
                            "indent": paragraph.indent,
                            "blank_lines": getattr(paragraph, "blank_lines", int(paragraph.space_before)),
                            "gaps": [round(value, 3) for value in getattr(paragraph, "gaps", [])],
                            "row_blanks": list(getattr(paragraph, "row_blanks", [])),
                            "lines": [line.text for line in paragraph.lines],
                        }
                        for paragraph in reading.paragraphs
                    ],
                    # Párrafos por geometría (``ParagraphSegmenter``), para comparar.
                    "indented": [
                        {
                            "text": paragraph.text,
                            "bbox": _rounded(paragraph.bbox),
                            "indent": paragraph.indent,
                            "space_before": paragraph.space_before,
                            "lines": [line.text for line in paragraph.lines],
                        }
                        for paragraph in ParagraphSegmenter().segment(reading.lines)
                    ],
                }
            )
        folder = self.paths.paragraphs
        folder.mkdir(parents=True, exist_ok=True)
        values = folder / f"{processed.name}.json"
        values.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        written = [values]
        image = processed.layout.image
        if image is not None:
            picture = folder / f"{processed.name}.png"
            ParagraphOverlay.annotate(image, processed.readings).save(picture)
            written.append(picture)
        return written

    def write_report(self, processed: DiagnosedImage) -> list[Path]:
        """``00_run/images/<id>.json``: tiempos, informe del motor y resumen de las partes."""
        layout = processed.layout
        record = {
            "name": processed.name,
            "is_page": processed.is_page,
            "width": processed.width,
            "height": processed.height,
            "ocr_seconds": round(processed.ocr_seconds, 2),
            "layout_seconds": round(layout.seconds, 2),
            "layout_problem": layout.problem,
            "layout_regions": [
                {"order": region.order, "kind": region.kind, "bbox": _rounded(region.bbox)}
                for region in (layout.regions or ())
            ],
            # Partes que leyó el OCR. Sus cajas están en la página preparada
            # (enderezada y reescalada), no en la original.
            "read_regions": [
                {
                    "name": name,
                    "kind": reading.region.kind,
                    "lines": len(reading.lines),
                    "paragraphs": len(reading.paragraphs),
                    "blank_lines": sum(getattr(p, "blank_lines", 0) for p in reading.paragraphs),
                }
                for name, reading in processed.named_readings()
            ],
            "lines": len(processed.lines),
            "characters": sum(len(line.text) for line in processed.lines),
            "report": _json_safe(processed.report),
        }
        folder = self.paths.run / "images"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{processed.name}.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return [target]
