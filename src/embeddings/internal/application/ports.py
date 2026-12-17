"""Puertos (interfaces) para la capa de aplicación de embeddings.

Define las interfaces que la capa de aplicación espera de la infraestructura.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from embeddings.internal.domain.entities import EmbeddingData


class MarkdownReader(Protocol):
    """Puerto para leer archivos markdown."""

    def read(self, path: Path) -> str:
        """Lee el contenido de un archivo markdown.

        Args:
            path: Ruta al archivo markdown

        Returns:
            Contenido del archivo como string

        Raises:
            FileNotFoundError: Si el archivo no existe
            IOError: Si hay error de lectura
        """
        ...


class EmbeddingWriter(Protocol):
    """Puerto para escribir datos de embeddings."""

    def write(self, data: EmbeddingData, output_path: Path) -> None:
        """Escribe los datos de embeddings a un archivo.

        Args:
            data: Datos de embeddings a escribir
            output_path: Ruta donde guardar el archivo

        Raises:
            IOError: Si hay error de escritura
        """
        ...


class ChunkingStrategyPort(Protocol):
    """Puerto para la estrategia de chunking."""

    @property
    def chunk_size(self) -> int: ...

    @property
    def overlap(self) -> int: ...

    def chunk(self, text: str) -> list[dict[str, Any]]:
        """Divide el texto en chunks.

        Args:
            text: Texto a dividir

        Returns:
            Lista de diccionarios con {text, size, start_paragraph}
        """
        ...
