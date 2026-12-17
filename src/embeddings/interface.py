"""Interfaz pública para la preparación de embeddings.

Define el contrato que las implementaciones deben cumplir.
Los métodos y clases públicas de este módulo pueden ser utilizados por fuera
de este módulo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol

from embeddings.internal.domain.entities import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    get_default_output_dir,
)


class EmbeddingPreparationInterface(Protocol):
    """Protocolo para la preparación de embeddings desde markdowns."""

    @abstractmethod
    def prepare_from_pdf(
        self, pdf_path: Path, output_dir: Path, chunk_size: int, overlap: int
    ) -> dict[str, Any]:
        """Prepara un PDF para embeddings.

        Lee el markdown asociado al PDF y lo divide en chunks.
        Devuelve un diccionario con los datos de embeddings listos para vectorizar.

        Args:
            pdf_path: Ruta al archivo PDF original
            output_dir: Directorio donde guardar el output
            chunk_size: Tamaño máximo de cada chunk en tokens
            overlap: Número de tokens de overlap entre chunks consecutivos

        Returns:
            Diccionario con:
                - source_pdf: Ruta del PDF original
                - chunks: Lista de dicts con {text, size, start_paragraph}
                - chunk_size: Tamaño usado
                - overlap: Overlap usado
        """
        ...

    @abstractmethod
    def get_chunks(self, text: str) -> list[dict[str, Any]]:
        """Obtiene chunks de un texto dado.

        Método público que puede ser usado independientemente
        para probar o reutilizar la lógica de chunking.

        Args:
            text: Texto del cual obtener chunks

        Returns:
            Lista de diccionarios con {text, size, start_paragraph}
        """
        ...


class EmbeddingPreparationABC(ABC):
    """Clase base abstracta para la preparación de embeddings.

    Define la interfaz pública que las implementaciones deben cumplir.
    Los métodos públicos pueden ser invocados desde fuera del módulo.
    """

    def __init__(
        self,
        output_dir: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
    ) -> None:
        self._output_dir = (
            output_dir if output_dir is not None else str(get_default_output_dir())
        )
        self._chunk_size = chunk_size
        self._overlap = overlap

    @property
    def output_dir(self) -> str:
        """Directorio de output configurado."""
        return self._output_dir

    @property
    def chunk_size(self) -> int:
        """Tamaño de chunk configurado."""
        return self._chunk_size

    @property
    def overlap(self) -> int:
        """Overlap configurado entre chunks."""
        return self._overlap

    @abstractmethod
    def prepare_from_pdf(
        self, pdf_path: Path, output_dir: Path | None = None
    ) -> dict[str, Any]:
        """Prepara un PDF para embeddings.

        Lee el markdown asociado al PDF y lo divide en chunks.
        Este es el método público principal que puede ser usado fuera
        del módulo.

        Args:
            pdf_path: Ruta al archivo PDF original
            output_dir: Directorio donde guardar el output (usa self._output_dir si es None)

        Returns:
            Diccionario con los datos de embeddings listos para vectorizar:
                - source_pdf: Ruta del PDF original
                - chunks: Lista de dicts con {text, size, start_paragraph}
                - chunk_size: Tamaño usado
                - overlap: Overlap usado
        """
        ...

    @abstractmethod
    def get_chunks(self, text: str) -> list[dict[str, Any]]:
        """Obtiene chunks de un texto dado.

        Método público que puede ser usado independientemente
        para probar o reutilizar la lógica de chunking.

        Args:
            text: Texto del cual obtener chunks

        Returns:
            Lista de diccionarios con {text, size, start_paragraph}
        """
        ...


__all__ = [
    "EmbeddingPreparationABC",
    "EmbeddingPreparationInterface",
]