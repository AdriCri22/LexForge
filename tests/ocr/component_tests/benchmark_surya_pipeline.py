"""Benchmark del pipeline actual usando Surya OCR 2.5 como lector.

Se ejecuta en el entorno que tiene PaddleOCR, PP-DocLayoutV3 (torch/transformers)
y Surya (``.venv313``)::

    .venv313/Scripts/python.exe tests/ocr/component_tests/benchmark_surya_pipeline.py

Mide las 27 imágenes del banco con la arquitectura completa de LexForge
(preprocesado, partes PP-DocLayoutV3, renglones PP-OCRv6, lectura Surya OCR 2.5,
párrafos, sangrías y huecos).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (ROOT / "src", HERE.parent / "integration_tests", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from framework import (
    CATALOG,
    IndentationComparator,
    MarkdownLine,
    SpacingComparator,
    TranscriptionComparator,
)
from PIL import Image

from ocr.internal.line_detector import LineDetector
from ocr.internal.metrics import TextMetrics, aggregate, score_lines
from ocr.internal.reader import Readers, read_page
from ocr.internal.settings import OcrSettings
from ocr.internal.surya import SuryaReader

DEFAULT_OUTPUT = HERE / "outputs" / "12_surya_pipeline"
PAGES = CATALOG.pages_with_transcription()


def measure(
    readers: Readers, output: Path, limit: int | None = None
) -> dict[str, Any]:
    indentation = IndentationComparator(CATALOG)
    spacing = SpacingComparator(CATALOG)
    images: dict[str, Any] = {}
    metrics: dict[str, TextMetrics] = {}
    missing_lines = 0
    indent_total = [0, 0]
    spacing_total = [0, 0]
    ocr_seconds = 0.0
    warnings: list[str] = []

    output.mkdir(parents=True, exist_ok=True)
    names = CATALOG.images()
    if limit:
        names = names[:limit]
    for name in names:
        image = CATALOG.load_image(name)
        started = time.perf_counter()
        reading = read_page(image, readers=readers)
        seconds = time.perf_counter() - started
        ocr_seconds += seconds
        (output / f"{name}.md").write_text(reading.markdown, encoding="utf-8")
        warnings.extend(reading.report.get("warnings", []))
        found_lines = MarkdownLine.parse(reading.markdown)
        expected_lines = TranscriptionComparator.read_expected(CATALOG.transcription(name))
        image_metrics = score_lines(
            [line.text for line in expected_lines], [line.text for line in found_lines]
        )
        metrics[name] = image_metrics
        mismatches = TranscriptionComparator.line_mismatches(expected_lines, found_lines)
        missing_lines += len(mismatches)
        entry: dict[str, Any] = {
            "ocr_seconds": round(seconds, 3),
            "lines": len(found_lines),
            "metrics": image_metrics.as_dict(),
            "missing_lines": len(mismatches),
            "sources": sorted(set(reading.report.get("vlm_sources", []))),
        }
        if name in PAGES:
            expected_indents = indentation.expected_indents(CATALOG.transcription(name))
            indent_differences, _, indent_compared = indentation.report(
                expected_indents, found_lines
            )
            expected_spacing = spacing.expected_lines(CATALOG.transcription(name))
            spacing_differences, _, spacing_compared = spacing.report(
                expected_spacing,
                found_lines,
                ignore_extra_blanks=name in spacing.LOGICAL_BLANKS,
            )
            indent_total[0] += len(indent_differences)
            indent_total[1] += indent_compared
            spacing_total[0] += len(spacing_differences)
            spacing_total[1] += spacing_compared
            entry["indent_differences"] = len(indent_differences)
            entry["indent_compared"] = indent_compared
            entry["spacing_differences"] = len(spacing_differences)
            entry["spacing_compared"] = spacing_compared
        images[name] = entry
        print(
            f"{name:40} {seconds:6.2f} s CER {image_metrics.cer:.3f} "
            f"faltan {len(mismatches)}",
            flush=True,
        )

    total = aggregate(metrics.values())
    return {
        "images": images,
        "warnings": warnings,
        "total": {
            "ocr_seconds": round(ocr_seconds, 3),
            "metrics": total.as_dict(),
            "missing_lines": missing_lines,
            "indent_differences": indent_total[0],
            "indent_compared": indent_total[1],
            "spacing_differences": spacing_total[0],
            "spacing_compared": spacing_total[1],
        },
    }


def _row(label: str, total: dict[str, Any]) -> str:
    m = total["metrics"]
    return (
        f"{label:24} {total['ocr_seconds']:7.2f} {m['cer']:7.4f} {m['wer']:7.4f} "
        f"{m['accent_error_rate']:8.4f} {total['missing_lines']:7d} "
        f"{total['indent_differences']}/{total['indent_compared']:<7} "
        f"{total['spacing_differences']}/{total['spacing_compared']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    settings = OcrSettings()
    surya = SuryaReader(settings)
    readers = Readers(
        primary=surya,
        detector=LineDetector(settings.detector_model, settings.device),
    )
    started = time.perf_counter()
    try:
        warmup_started = time.perf_counter()
        read_page(Image.new("L", (64, 64), 255), readers=readers)
        warmup_seconds = time.perf_counter() - warmup_started
        print(f"Calentamiento y carga de modelos: {warmup_seconds:.1f} s", flush=True)
        measured = measure(readers, args.output, args.limit if args.limit else None)
    finally:
        surya.close()

    results = {
        "configuration": {
            "reader": "Surya OCR 2.5 (SuryaReader) como lector principal",
            "layout": "PP-DocLayoutV3",
            "lines": settings.detector_model,
            "warmup_seconds": round(warmup_seconds, 3),
            "wall_seconds": round(time.perf_counter() - started, 3),
        },
        **measured,
    }
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    header = (
        f"{'configuración':24} {'s':>7} {'CER':>7} {'WER':>7} {'acent':>8} "
        f"{'faltan':>7} {'sangría':<10} {'hueco'}"
    )
    print("\n".join([header, "-" * len(header), _row("Surya 2.5 en pipeline", results["total"])]))
    print(f"Resultados en {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
