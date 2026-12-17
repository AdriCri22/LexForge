"""LexForge: conversión de PDF jurídicos a Markdown.

El paquete está organizado en anillos:

    internal/ ....... implementación interna (adapters, application, domain)
    interface.py .... protocolo público (Protocol)
    base.py ......... clase base abstracta (ABC) con implementación por defecto

Trabaja con la capa de texto del PDF: no tiene OCR, así que de una página
escaneada solo aprovecha el texto que traiga incrustado.

La interfaz de línea de comandos es un adaptador aparte, en el paquete ``cli``.
"""

from __future__ import annotations

from lexforge.base import Converter, ConverterBase, convert_pdf
from lexforge.internal.application.report import ConversionReport
from lexforge.internal.application.result import ConversionResult
from lexforge.internal.domain.models import PipelineOptions

__all__ = [
    "ConversionReport",
    "ConversionResult",
    "Converter",
    "ConverterBase",
    "PipelineOptions",
    "convert_pdf",
]