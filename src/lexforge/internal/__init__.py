"""Módulo interno de LexForge.

Contiene la implementación interna organizada en:

    domain/         # Entidades y reglas de negocio puras
    application/    # Casos de uso y puertos
    infrastructure/ # Adaptadores técnicos

Los módulos de fuera de ``lexforge`` no deben importar desde aquí directamente.
Usar la API pública en ``lexforge.base``.
"""

from __future__ import annotations

from lexforge.internal.application.ports import (
    DocumentReader,
    PdfDocument,
    PdfPage,
    ProgressReporter,
    Renderer,
)
from lexforge.internal.application.report import ConversionReport
from lexforge.internal.application.result import ConversionResult
from lexforge.internal.domain.models import (
    Box,
    Line,
    PageKind,
    PageProbe,
    PipelineOptions,
    Word,
)

__all__ = [
    "Box",
    "ConversionReport",
    "ConversionResult",
    "DocumentReader",
    "Line",
    "PageKind",
    "PageProbe",
    "PdfDocument",
    "PdfPage",
    "PipelineOptions",
    "ProgressReporter",
    "Renderer",
    "Word",
]