"""Reconocimiento de texto: de la imagen de una página a su texto en Markdown.

Fuera del paquete solo se usa :class:`OcrReader` (la interfaz, ``reader.py``),
y :class:`OcrEngine` (la implementación, ``engine.py``).
La implementación vive en ``ocr.internal`` y no se importa desde fuera de
``ocr``, salvo en sus tests.
"""

from ocr.engine import OcrEngine
from ocr.reader import OcrReader

__all__ = ["OcrEngine", "OcrReader"]
