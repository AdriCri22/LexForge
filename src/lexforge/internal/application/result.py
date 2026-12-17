"""Resultado de la conversión de un documento."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lexforge.internal.application.report import ConversionReport


@dataclass
class ConversionResult:
    source: Path
    output: Path | None = None
    pages: int = 0
    markdown: str = ""
    report: ConversionReport = field(default_factory=ConversionReport)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error