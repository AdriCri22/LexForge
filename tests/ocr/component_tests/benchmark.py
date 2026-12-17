"""Banco de medida del OCR: CER, WER y errores de acento por imagen.

Uso (desde la raíz del proyecto)::

    python tests/ocr/component_tests/benchmark.py                  # tabla
    python tests/ocr/component_tests/benchmark.py --save           # fija la línea base
    python tests/ocr/component_tests/benchmark.py --compare        # frente a la base

La línea base vive en ``baseline.json``. Cada cambio del OCR (modelos,
preprocesado, troceado, retirada del diccionario) se compara con ella.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (ROOT / "src", HERE.parent / "integration_tests", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from diagnostics import DiagnosticEnvironment, DiagnosticProcessor
from framework import CATALOG, PATHS, TranscriptionComparator

from ocr.internal.metrics import TextMetrics, aggregate, score_lines
from ocr.internal.settings import OcrSettings

VALIDATION = PATHS.reference_markdowns
read_expected = TranscriptionComparator.read_expected
BASELINE = HERE / "baseline.json"

# Tolerancia absoluta antes de considerar que una métrica ha empeorado.
TOLERANCE = {"cer": 0.005, "wer": 0.01, "accent_error_rate": 0.01}


def manifest() -> list[dict[str, Any]]:
    return CATALOG.entries()


def measure() -> dict[str, TextMetrics]:
    """Métricas por imagen del banco de validación, más la clave ``TOTAL``."""
    results: dict[str, TextMetrics] = {}
    processor = DiagnosticProcessor(CATALOG)
    for entry in manifest():
        expected = [line.text for line in read_expected(VALIDATION / entry["validation"])]
        # Las líneas visuales de la lectura interna, como cuando se fijó la línea base.
        lines = [line.text for line in processor.process(entry["id"]).lines]
        results[entry["id"]] = score_lines(expected, lines)
    results["TOTAL"] = aggregate(results.values())
    return results


def configuration() -> dict[str, Any]:
    """Lo que determina el resultado además del código: modelos y motores."""
    settings = OcrSettings.from_env()
    return {
        "primary": "surya-ocr-2.5",
        "surya_model": settings.surya_model or "tools/models/surya-2.5-Q8_0.gguf",
        "surya_mmproj": settings.surya_mmproj or "tools/models/surya-2.5-mmproj.gguf",
        "detector": settings.detector_model,
    }


def baseline_applies(baseline: dict[str, Any]) -> bool:
    """¿La línea base se midió con la misma configuración que la actual?"""
    current = configuration()
    return all(baseline.get(key) == value for key, value in current.items())


def snapshot(results: dict[str, TextMetrics]) -> dict[str, Any]:
    return {
        **configuration(),
        "images": {name: metrics.as_dict() for name, metrics in results.items()},
    }


def regressions(
    results: dict[str, TextMetrics], baseline: dict[str, Any]
) -> list[str]:
    """Métricas del total que empeoran respecto a la línea base."""
    reference = baseline["images"]["TOTAL"]
    current = results["TOTAL"].as_dict()
    return [
        f"{name}: {reference[name]:.4f} -> {current[name]:.4f}"
        for name, tolerance in TOLERANCE.items()
        if current[name] > reference[name] + tolerance
    ]


def _table(results: dict[str, TextMetrics], baseline: dict[str, Any] | None) -> str:
    header = (
        f"{'imagen':38} {'CER':>7} {'WER':>7} {'acentos':>8} {'solo-acento':>11} "
        f"{'espurios':>8} {'omis':>5} {'añad':>5} {'sust':>5} {'punt':>5} {'guion':>5}"
    )
    rows = [header, "-" * len(header)]
    for name, metrics in results.items():
        rows.append(
            f"{name:38} {metrics.cer:7.3f} {metrics.wer:7.3f} "
            f"{metrics.accent_error_rate:8.3f} {metrics.accent_only_errors:11d} "
            f"{metrics.spurious_accents:8d} {metrics.word_omissions:5d} "
            f"{metrics.word_additions:5d} {metrics.word_substitutions:5d} "
            f"{metrics.punctuation_errors:5d} {metrics.hyphen_errors:5d}"
        )
        if baseline and name in baseline["images"]:
            before = baseline["images"][name]
            rows.append(
                f"{'  base':38} {before['cer']:7.3f} {before['wer']:7.3f} "
                f"{before['accent_error_rate']:8.3f}"
            )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="guarda baseline.json")
    parser.add_argument("--compare", action="store_true", help="compara con baseline.json")
    args = parser.parse_args(argv)
    problem = DiagnosticEnvironment.ocr_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 2
    print(f"Modelos: {configuration()}")
    results = measure()
    baseline = (
        json.loads(BASELINE.read_text(encoding="utf-8"))
        if args.compare and BASELINE.is_file()
        else None
    )
    # Con otros modelos o motores, las métricas no son comparables: un cambio
    # de ``best`` a ``fast`` daría regresiones que no vienen del código.
    not_comparable = baseline is not None and not baseline_applies(baseline)
    if not_comparable:
        current = configuration()
        saved = {key: baseline.get(key) for key in current}
        print(
            f"AVISO: la línea base se midió con {saved} y ahora hay {current}; no se compara. "
            "Usa --save para fijar una línea base con la configuración actual.",
            file=sys.stderr,
        )
        baseline = None
    print(_table(results, baseline))
    if args.save:
        BASELINE.write_text(
            json.dumps(snapshot(results), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Línea base guardada en {BASELINE}")
    if not_comparable:
        return 2
    if baseline:
        worse = regressions(results, baseline)
        for item in worse:
            print(f"EMPEORA {item}", file=sys.stderr)
        return 1 if worse else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
