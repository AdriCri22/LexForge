"""Excepciones propias del dominio LexForge."""

from __future__ import annotations


class LexForgeError(Exception):
    """Excepción base para errores del dominio LexForge."""


class PDFError(LexForgeError):
    """Error relacionado con el procesamiento de PDFs."""


class OCRError(LexForgeError):
    """Error relacionado con el procesamiento OCR."""


class ConversionError(RuntimeError):
    """Error controlado de conversión de un PDF."""
