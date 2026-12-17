"""Tipos del paquete ``ocr``: cajas, palabras, líneas y el error del motor."""

from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]


class OcrError(RuntimeError):
    """El motor de OCR no pudo leer la imagen."""


@dataclass
class Word:
    text: str
    bbox: Box
    conf: float = 1.0


@dataclass
class Line:
    """Línea física leída, con sus palabras y su caja en píxeles de la imagen.

    ``group`` es la columna (de izquierda a derecha) o ``-1`` para cabecera,
    pie y bloques a todo el ancho. ``source`` dice qué motor la leyó.
    """

    words: list[Word]
    bbox: Box
    size: float = 10.0
    source: str = "ocr"
    group: int = 0
    conf: float = 1.0
    # Párrafo y trozo del VLM que produjo la línea (``None`` si no se conoce).
    paragraph: int | None = None
    tile: int | None = None

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words if w.text).strip()
