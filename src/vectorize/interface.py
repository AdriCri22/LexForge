"""Interfaz pública para la vectorización de embeddings.

Define el contrato que las implementaciones deben cumplir.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol

from vectorize.internal.domain.entities import (
    DEFAULT_MODEL_NAME,
    get_default_input_dir,
    get_default_output_dir,
)


class VectorizationInterface(Protocol):
    """Protocolo para la vectorización de chunks de texto."""

    @abstractmethod
    def vectorize_chunks(
        self,
        chunks: list[dict[str, Any]],
        output_dir: Path,
        source_pdf: str,
    ) -> dict[str, Any]:
        """Vectoriza una lista de chunks y guarda el resultado.

        Args:
            chunks: Lista de chunks con {text, size, start_paragraph}
            output_dir: Directorio donde guardar el output
            source_pdf: Ruta del PDF original

        Returns:
            Diccionario con:
                - source_pdf: Ruta del PDF original
                - model: Nombre del modelo usado
                - vectors: Lista de vectores con {chunk_index, text, embedding, size, source_pdf}
                - total_vectors: Número total de vectores
        """
        ...

    @abstractmethod
    def vectorize_file(
        self,
        input_file: Path,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Vectoriza un archivo JSON de embeddings preparados.

        Args:
            input_file: Archivo JSON con chunks preparados
            output_dir: Directorio donde guardar el output

        Returns:
            Diccionario con el resultado de la vectorización
        """
        ...

    @abstractmethod
    def run_batch(
        self,
        input_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Ejecuta la vectorización en lote sobre un directorio.

        Args:
            input_dir: Directorio con archivos JSON de entrada
            output_dir: Directorio donde guardar outputs

        Returns:
            Resumen de la vectorización
        """
        ...


class VectorizationABC(ABC):
    """Clase base abstracta para la vectorización de embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        input_dir: str | None = None,
        output_dir: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._input_dir = Path(input_dir) if input_dir else get_default_input_dir()
        self._output_dir = (
            output_dir if output_dir is not None else str(get_default_output_dir())
        )
        self._api_key = api_key

    @property
    def model_name(self) -> str:
        """Nombre del modelo configurado."""
        return self._model_name

    @property
    def input_dir(self) -> str:
        """Directorio de entrada configurado."""
        return str(self._input_dir)

    @property
    def output_dir(self) -> str:
        """Directorio de output configurado."""
        return self._output_dir

    @abstractmethod
    def vectorize_chunks(
        self,
        chunks: list[dict[str, Any]],
        output_dir: Path,
        source_pdf: str,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def vectorize_file(
        self,
        input_file: Path,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def run_batch(
        self,
        input_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        ...


__all__ = [
    "VectorizationABC",
    "VectorizationInterface",
]