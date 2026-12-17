"""Escritura de informes JSON, aislada del runner."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from lexforge import ConversionReport

REPORTS_DIRECTORY = "_reports"


class JsonReportWriter:
    """Un JSON por Markdown generado, bajo ``_reports``."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir: Path = Path(output_dir)

    def write(self, target: Path, report: ConversionReport) -> None:
        path = self._output_dir / REPORTS_DIRECTORY / f"{target.stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )