"""Evaluación común de modelos OCR externos con el banco de la suite de integración.

Los lectores externos (Docling, PP-OCRv6, Surya, …) dejan en su carpeta de salida
un ``raw.json`` con la forma::

    {"images": {"<id>": {"seconds": 1.23, "markdown": "...", "error": null}}}

Este módulo aplica exactamente las mismas métricas y comprobaciones que la suite
(``texto``, ``sangrias``, ``huecos``) y ``benchmark.py`` (CER, WER y acentos),
escribiendo ``results.json``, un ``.md`` por imagen y una tabla por consola.

Las métricas de texto se calculan sobre el Markdown sin sintaxis (títulos,
viñetas, énfasis y tuberías de tabla), porque las transcripciones de referencia
son texto literal. Las de estructura usan el Markdown tal cual, con la sangría
en espacios y las líneas en blanco que haya dejado cada modelo.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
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

from ocr.internal.metrics import TextMetrics, aggregate, score_lines

PAGES = CATALOG.pages_with_transcription()
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")


def plain_markdown(markdown: str) -> str:
    """Quita la sintaxis de Markdown y de tabla dejando el texto de cada línea.

    Mantiene las líneas vacías para que ``MarkdownLine`` siga viendo los huecos.
    """
    output: list[str] = []
    for raw in markdown.splitlines():
        if not raw.strip():
            output.append("")
            continue
        line = raw.strip()
        if line.startswith("<!--"):
            continue
        if "|" in line and _TABLE_RULE.match(line):
            continue
        if line.startswith("|") and line.endswith("|"):
            line = " ".join(cell.strip() for cell in line.strip("|").split("|") if cell.strip())
        while line.startswith("#"):
            line = line.lstrip("#").strip()
        if line[:2] in ("- ", "* ", "+ "):
            line = line[2:].strip()
        line = line.replace("**", "").replace("__", "").replace("`", "")
        output.append(line)
    return "\n".join(output).strip("\n") + ("\n" if markdown.strip() else "")


def evaluate_markdowns(outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mide un diccionario ``id -> {markdown, seconds}`` con el protocolo de la suite."""
    indentation = IndentationComparator(CATALOG)
    spacing = SpacingComparator(CATALOG)
    images: dict[str, Any] = {}
    metrics: dict[str, TextMetrics] = {}
    missing_lines = 0
    indent_total = [0, 0]
    spacing_total = [0, 0]
    errors = 0

    for name in CATALOG.images():
        source = outputs.get(name, {})
        error = source.get("error")
        markdown = source.get("markdown", "") or ""
        expected = TranscriptionComparator.read_expected(CATALOG.transcription(name))
        if error or not markdown.strip():
            if error:
                errors += 1
            entry_error = error or "salida vacía"
            images[name] = {
                "seconds": round(float(source.get("seconds", 0.0)), 3),
                "error": entry_error,
                "lines": 0,
                "missing_lines": len(expected),
            }
            continue

        plain = plain_markdown(markdown)
        text_lines = MarkdownLine.parse(plain)
        structure_lines = MarkdownLine.parse(markdown)
        image_metrics = score_lines(
            [line.text for line in expected], [line.text for line in text_lines]
        )
        metrics[name] = image_metrics
        mismatches = TranscriptionComparator.line_mismatches(expected, text_lines)
        missing_lines += len(mismatches)

        entry: dict[str, Any] = {
            "seconds": round(float(source.get("seconds", 0.0)), 3),
            "lines": len(text_lines),
            "metrics": image_metrics.as_dict(),
            "texto": {
                "missing": len(mismatches),
                "comparison": [
                    {
                        "line": mismatch.line.number,
                        "expected": mismatch.expected,
                        "found": mismatch.found,
                    }
                    for mismatch in mismatches
                ],
            },
        }
        if name in PAGES:
            expected_indents = indentation.expected_indents(CATALOG.transcription(name))
            indent_differences, indent_unmatched, indent_compared = indentation.report(
                expected_indents, structure_lines
            )
            expected_spacing = spacing.expected_lines(CATALOG.transcription(name))
            lenient = name in spacing.LOGICAL_BLANKS
            spacing_differences, spacing_unmatched, spacing_compared = spacing.report(
                expected_spacing, structure_lines, ignore_extra_blanks=lenient
            )
            indent_total[0] += len(indent_differences)
            indent_total[1] += indent_compared
            spacing_total[0] += len(spacing_differences)
            spacing_total[1] += spacing_compared
            entry["sangrias"] = {
                "differences": len(indent_differences),
                "compared": indent_compared,
                "unmatched": len(indent_unmatched),
                "details": indent_differences,
            }
            entry["huecos"] = {
                "differences": len(spacing_differences),
                "compared": spacing_compared,
                "unmatched": len(spacing_unmatched),
                "details": spacing_differences,
            }
        images[name] = entry

    total = aggregate(metrics.values())
    seconds = sum(entry.get("seconds", 0.0) for entry in outputs.values())
    return {
        "images": images,
        "total": {
            "seconds": round(seconds, 3),
            "metrics": total.as_dict(),
            "missing_lines": missing_lines,
            "errors": errors,
            "indent_differences": indent_total[0],
            "indent_compared": indent_total[1],
            "spacing_differences": spacing_total[0],
            "spacing_compared": spacing_total[1],
        },
    }


def table(results: dict[str, Any]) -> str:
    header = (
        f"{'imagen':40} {'s':>6} {'CER':>6} {'WER':>6} {'acent':>6} "
        f"{'faltan':>6} {'sangría':>8} {'hueco':>7}"
    )
    rows = [header, "-" * len(header)]
    for name, entry in results["images"].items():
        if entry.get("error"):
            rows.append(f"{name:40} {entry.get('seconds', 0):6.2f}  ERROR: {entry['error']}")
            continue
        m = entry["metrics"]
        indentation = entry.get("sangrias")
        spacing = entry.get("huecos")
        indent_text = (
            f"{indentation['differences']}/{indentation['compared']}" if indentation else "–"
        )
        spacing_text = f"{spacing['differences']}/{spacing['compared']}" if spacing else "–"
        rows.append(
            f"{name:40} {entry['seconds']:6.2f} {m['cer']:6.3f} {m['wer']:6.3f} "
            f"{m['accent_error_rate']:6.3f} {entry['texto']['missing']:6d} "
            f"{indent_text:>8} {spacing_text:>7}"
        )
    total = results["total"]
    m = total["metrics"]
    rows.append("-" * len(header))
    rows.append(
        f"{'TOTAL':40} {total['seconds']:6.2f} {m['cer']:6.3f} {m['wer']:6.3f} "
        f"{m['accent_error_rate']:6.3f} {total['missing_lines']:6d} "
        f"{total['indent_differences']}/{total['indent_compared']:<8} "
        f"{total['spacing_differences']}/{total['spacing_compared']}"
    )
    return "\n".join(rows)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True, help="carpeta con raw.json")
    parser.add_argument("--label", default=None, help="nombre del modelo en la tabla")
    args = parser.parse_args(argv)

    raw_path = args.folder / "raw.json"
    if not raw_path.is_file():
        print(f"No existe {raw_path}", file=sys.stderr)
        return 1
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    outputs = raw.get("images", raw)
    results = evaluate_markdowns(outputs)
    results["configuration"] = raw.get("configuration", {})
    results["model"] = args.label or args.folder.name

    for name, source in outputs.items():
        markdown = source.get("markdown") or ""
        (args.folder / f"{name}.md").write_text(markdown, encoding="utf-8")
    (args.folder / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Modelo: {results['model']} — {results['configuration']}")
    print(table(results))
    print(f"Resultados en {args.folder / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
