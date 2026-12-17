"""Requisitos del entorno para leer las imágenes del banco."""

from __future__ import annotations

import platform
import sys
from functools import cache
from typing import Any

from PIL import Image

from ocr import OcrEngine


class OcrEnvironment:
    """Dice si el OCR puede leer en esta máquina y salta el test si no.

    Se pregunta al propio producto: se lee una imagen en blanco con
    ``OcrEngine.read``. Si falla (sin los servidores VLM, por ejemplo), el motivo es el
    mensaje del error. Un test saltado por el entorno no detiene la suite
    ordenada (``conftest.py``).
    """

    @staticmethod
    @cache
    def ocr_problem() -> str:
        """Motivo por el que no se puede ejecutar el OCR, o ``""``."""
        try:
            OcrEngine().read(Image.new("L", (64, 64), 255))
        except Exception as exc:  # noqa: BLE001 - cualquier fallo impide leer el banco
            return f"El OCR no puede leer en esta máquina: {exc}"
        return ""

    @classmethod
    def require_ocr(cls) -> None:
        reason = cls.ocr_problem()
        if reason:
            import pytest

            pytest.skip(reason)

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Lo que determina el resultado además del código, para ``00_run/environment.json``."""
        return {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "ocr_problem": cls.ocr_problem(),
        }
