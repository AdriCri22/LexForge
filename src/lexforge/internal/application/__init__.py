"""Casos de uso y puertos secundarios del conversor."""

from __future__ import annotations

from lexforge.internal.application.acquisition import (
    acquire_pages,
    decide_acquisition,
)
from lexforge.internal.application.pipeline import PdfToMarkdownPipeline
from lexforge.internal.application.ports import (
    DocumentReader,
    PdfDocument,
    PdfPage,
    ProgressReporter,
    Renderer,
)

__all__ = [
    "DocumentReader",
    "PdfDocument",
    "PdfPage",
    "PdfToMarkdownPipeline",
    "ProgressReporter",
    "Renderer",
    "acquire_pages",
    "decide_acquisition",
]