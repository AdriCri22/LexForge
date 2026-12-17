"""Interfaz pública del reconocimiento de texto: de una imagen a su texto en Markdown."""

from __future__ import annotations

from abc import ABC, abstractmethod


class OcrReader(ABC):
    """Lee el texto de la imagen de una página."""

    @abstractmethod
    def read(self, image) -> str:
        """Texto de ``image`` (una ``PIL.Image``) en Markdown.

        Las partes de la página (cabecera, columnas, pie) van en orden de
        lectura; cada párrafo en una línea, con su sangría en espacios, y una
        línea en blanco donde la imagen deja hueco entre párrafos.
        """
