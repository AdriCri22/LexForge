"""Requisitos de las pruebas de componente: el servidor de Surya, el detector de líneas y el de partes."""

from __future__ import annotations

from functools import cache

from PIL import Image

from ocr.internal.reader import read_page
from ocr.internal.regions import load_detector


class DiagnosticEnvironment:
    """Dice qué falta para ejecutar cada prueba de componente y la salta si falta."""

    @staticmethod
    @cache
    def ocr_problem() -> str:
        """Motivo por el que no se puede ejecutar el OCR, o ``""``.

        Se pregunta al propio lector con una imagen en blanco: así se comprueban a la
        vez el servidor de Surya, PaddleOCR y el modelo del detector de líneas.
        """
        try:
            read_page(Image.new("L", (64, 64), 255))
        except Exception as exc:  # noqa: BLE001 - cualquier fallo impide leer el banco
            return f"El OCR no puede leer en esta máquina: {exc}"
        return ""

    @staticmethod
    @cache
    def regions_problem() -> str:
        """Motivo por el que no se pueden detectar las partes de la página, o ``""``."""
        detector, reason = load_detector()
        return "" if detector is not None else reason

    @classmethod
    def require_ocr(cls) -> None:
        cls._skip_if(cls.ocr_problem())

    @classmethod
    def require_regions(cls) -> None:
        cls._skip_if(cls.regions_problem())

    @staticmethod
    def _skip_if(reason: str) -> None:
        if reason:
            import pytest

            pytest.skip(reason)
