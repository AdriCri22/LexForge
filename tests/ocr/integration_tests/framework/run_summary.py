"""Resumen de la ejecución en ``outputs/00_run/``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from framework.environment import OcrEnvironment
from framework.paths import PATHS, SuitePaths
from framework.processing import PageProcessor
from framework.results import CheckRecorder


class RunSummary:
    """Escribe ``summary.json``, ``summary.md`` y ``environment.json`` al acabar la ejecución.

    Solo resume lo que se ha ejecutado: con ``-k`` aparecen las imágenes y las
    comprobaciones seleccionadas. Las comprobaciones que se saltaron no salen.
    """

    def __init__(self, paths: SuitePaths = PATHS) -> None:
        self.paths = paths

    def data(self, processor: PageProcessor, recorder: CheckRecorder) -> dict[str, Any]:
        processed = processor.processed()
        failures = processor.failures()
        checks = recorder.checks()
        names = sorted(set(processed) | set(failures) | set(recorder.names()))
        images: dict[str, Any] = {}
        for name in names:
            item = processed.get(name)
            images[name] = {
                "processed": item is not None,
                "processing_error": failures.get(name, "").strip().splitlines()[-1:] or [],
                "ocr_seconds": round(item.ocr_seconds, 2) if item else None,
                "lines": len(item.lines) if item else None,
                "write_errors": item.write_errors if item else [],
                "checks": {
                    check: {
                        "status": outcome.status,
                        "compared": outcome.compared,
                        "differences": len(outcome.differences),
                        "unmatched": len(outcome.unmatched),
                    }
                    for check in checks
                    if (outcome := recorder.get(check, name)) is not None
                },
            }
        totals = {
            check: {
                "ok": sum(
                    1 for name in names if (o := recorder.get(check, name)) is not None and o.passed
                ),
                "falla": sum(
                    1 for name in names if (o := recorder.get(check, name)) is not None and not o.passed
                ),
                "differences": sum(
                    len(o.differences) for name in names if (o := recorder.get(check, name)) is not None
                ),
            }
            for check in checks
        }
        return {
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "ocr_seconds": round(sum(item.ocr_seconds for item in processed.values()), 1),
            "checks": checks,
            "totals": totals,
            "images": images,
        }

    def markdown(self, data: dict[str, Any]) -> str:
        checks = data["checks"]
        lines = [
            "# Resumen de la suite OCR",
            "",
            f"Terminada: {data['finished_at']}. OCR: {data['ocr_seconds']} s en total.",
            "",
            "## Por comprobación",
            "",
            "| Comprobación | Imágenes ok | Imágenes con fallos | Diferencias |",
            "| --- | --- | --- | --- |",
        ]
        for check in checks:
            total = data["totals"][check]
            lines.append(f"| {check} | {total['ok']} | {total['falla']} | {total['differences']} |")
        lines += [
            "",
            "## Por imagen",
            "",
            "Cada celda: estado y diferencias de comparados (`06_checks/<comprobación>/<id>.txt`).",
            "",
            "| Imagen | OCR (s) | " + " | ".join(checks) + " |",
            "| --- | --- | " + " | ".join("---" for _ in checks) + " |",
        ]
        for name, item in data["images"].items():
            cells = []
            for check in checks:
                result = item["checks"].get(check)
                if result is None:
                    cells.append("–")
                else:
                    mark = "ok" if result["status"] == "ok" else "**falla**"
                    cells.append(f"{mark} {result['differences']}/{result['compared']}")
            seconds = "error" if item["processing_error"] else (item["ocr_seconds"] or "–")
            lines.append(f"| {name} | {seconds} | " + " | ".join(cells) + " |")
        errors = {name: item["processing_error"] for name, item in data["images"].items() if item["processing_error"]}
        if errors:
            lines += ["", "## Errores de procesado", ""]
            lines += [f"* {name}: {' '.join(error)}" for name, error in errors.items()]
        return "\n".join(lines) + "\n"

    def write(self, processor: PageProcessor, recorder: CheckRecorder) -> None:
        if not (processor.processed() or processor.failures() or recorder.outcomes):
            return
        folder = self.paths.run
        try:
            folder.mkdir(parents=True, exist_ok=True)
            data = self.data(processor, recorder)
            (folder / "summary.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (folder / "summary.md").write_text(self.markdown(data), encoding="utf-8")
            (folder / "environment.json").write_text(
                json.dumps(OcrEnvironment.describe(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
