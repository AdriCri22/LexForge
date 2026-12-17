"""Implementación por defecto de :class:`OcrReader`."""

from __future__ import annotations

from ocr.internal.reader import read_page
from ocr.reader import OcrReader


class OcrEngine(OcrReader):
    """Surya OCR 2.5 lee y PP-OCRv6 da los renglones, todo en esta máquina.

    Sin opciones: el servidor de Surya (o el ``llama-server`` que arranca el
    lector con los GGUF locales) y el dispositivo se configuran en el entorno
    (``ocr.internal.settings``).
    """

    def read(self, image) -> str:
        return read_page(image).markdown
