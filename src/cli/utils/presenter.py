"""Presentador de consola para los comandos CLI."""

from __future__ import annotations

import sys
from pathlib import Path

from lexforge import ConversionResult


class ConsolePresenter:
    """Presentador de consola: formatea la salida sin tomar decisiones de negocio."""

    def __init__(self, quiet: bool = False) -> None:
        self._quiet: bool = quiet

    def no_documents(self) -> None:
        print("No se han encontrado PDFs.", file=sys.stderr)

    def document_started(self, position: int, total: int, pdf: Path) -> None:
        if self._quiet:
            return
        print(f"[{position}/{total}] {pdf}", flush=True)

    def document_succeeded(self, target: Path, result: ConversionResult) -> None:
        if self._quiet:
            return
        print(f"[OK] {result.source} -> {target} ({_summary(result)})", flush=True)

    def document_failed(self, pdf: Path, message: str) -> None:
        print(f"[ERROR] {pdf}: {message}", file=sys.stderr, flush=True)


def _summary(result: ConversionResult) -> str:
    joins = result.report.hyphen_joins
    return f"{result.pages} pág., {joins} guiones"