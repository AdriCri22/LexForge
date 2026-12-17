"""Entidades y reglas de negocio puras del dominio LexForge."""

from __future__ import annotations

from lexforge.internal.domain.exceptions import (
    ConversionError,
    LexForgeError,
    OCRError,
    PDFError,
)
from lexforge.internal.domain.models import (
    Box,
    Line,
    PageKind,
    PageProbe,
    Para,
    PipelineOptions,
    RawPage,
    Word,
)

__all__ = [
    "Box",
    "ConversionError",
    "LexForgeError",
    "Line",
    "OCRError",
    "PDFError",
    "PageKind",
    "PageProbe",
    "Para",
    "PipelineOptions",
    "RawPage",
    "Word",
]