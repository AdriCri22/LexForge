"""Puertos (interfaces) para la capa de aplicación de vectorización.

Define las interfaces que la capa de aplicación espera de la infraestructura.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from vectorize.internal.domain.entities import VectorizationData


class EmbeddingClient(Protocol):
    """Puerto para obtener embeddings de un proveedor externo."""

    def get_embedding(self, text: str) -> list[float]:
        """Obtiene el embedding para un texto.

        Args:
            text: Texto a vectorizar

        Returns:
            Lista de floats con el embedding
        """
        ...


class VectorizationWriter(Protocol):
    """Puerto para escribir datos de vectorización."""

    def write(self, data: VectorizationData, output_path: Path) -> None:
        """Escribe los datos de vectorización a un archivo.

        Args:
            data: Datos de vectorización a escribir
            output_path: Ruta donde guardar el archivo
        """
        ...


class EmbeddingReader(Protocol):
    """Puerto para leer archivos de embeddings preparados."""

    def read(self, path: Path) -> dict[str, Any]:
        """Lee un archivo JSON de embeddings preparados.

        Args:
            path: Ruta al archivo JSON

        Returns:
            Diccionario con los datos de embeddings
        """
        ...