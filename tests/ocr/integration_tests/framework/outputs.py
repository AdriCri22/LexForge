"""Escritura de las salidas de una imagen procesada en ``outputs/``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from framework.paths import PATHS, SuitePaths
from framework.processing import ProcessedImage


class OutputWriter:
    """Escribe las salidas de cada imagen en su carpeta de ``outputs/`` (ver :class:`SuitePaths`).

    Un fallo de disco no rompe la lectura: queda en ``ProcessedImage.write_errors``
    y el test del procesado lo muestra.
    """

    def __init__(self, paths: SuitePaths = PATHS) -> None:
        self.paths = paths

    def write_processed(self, processed: ProcessedImage) -> None:
        """Escribe todas las salidas de la lectura; anota en ``processed`` los errores."""
        steps: list[tuple[str, Callable[[ProcessedImage], list[Path]]]] = [
            ("05_markdowns", self.write_markdown),
            ("00_run/images", self.write_report),
        ]
        for label, step in steps:
            try:
                step(processed)
            except Exception as exc:  # noqa: BLE001 - una salida no debe romper las demás
                processed.write_errors.append(f"{label}: {type(exc).__name__}: {exc}")

    def write_markdown(self, processed: ProcessedImage) -> list[Path]:
        """``05_markdowns/<id>.md``: lo que devuelve ``OcrEngine.read`` para la imagen."""
        folder = self.paths.markdowns
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{processed.name}.md"
        target.write_text(processed.markdown, encoding="utf-8")
        return [target]

    def write_report(self, processed: ProcessedImage) -> list[Path]:
        """``00_run/images/<id>.json``: tamaño de la imagen, tiempo de lectura y tamaño del Markdown."""
        lines = processed.lines
        record = {
            "name": processed.name,
            "is_page": processed.is_page,
            "width": processed.width,
            "height": processed.height,
            "ocr_seconds": round(processed.ocr_seconds, 2),
            "lines": len(lines),
            "characters": sum(len(line.text) for line in lines),
        }
        folder = self.paths.run / "images"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{processed.name}.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return [target]
