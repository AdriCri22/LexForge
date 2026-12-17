"""Protocolos y tipos compartidos por los comandos CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from lexforge import ConversionResult


class ConversionPresenter(Protocol):
    """Salida del adaptador: el runner decide qué contar, no cómo formatearlo."""

    def no_documents(self) -> None: ...

    def document_started(self, position: int, total: int, pdf: Path) -> None: ...

    def document_succeeded(
        self, target: Path, result: ConversionResult
    ) -> None: ...

    def document_failed(self, pdf: Path, message: str) -> None: ...
