"""Clase base concreta para la preparación de embeddings.

Implementación por defecto que orquesta los casos de uso.
Esta es la fachada pública que los usuarios del módulo deben usar.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from embeddings.interface import EmbeddingPreparationABC
from embeddings.internal.application.use_cases import PrepareEmbeddingsUseCase
from embeddings.internal.domain.entities import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    ChunkingStrategy,
    get_default_markdowns_dir,
)
from embeddings.internal.infrastructure.persistence import (
    FileMarkdownReader,
    JsonEmbeddingWriter,
)

DEFAULT_PDF_DIRECTORY = "PDFs"


class EmbeddingPreparation(EmbeddingPreparationABC):
    """Preparación de embeddings para documentos jurídicos.

    Esta es la implementación principal que los usuarios deben instanciar.
    Orquesta los casos de uso internos y expone una API simple.
    """

    def __init__(
        self,
        output_dir: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        markdown_dir: str | None = None,
    ) -> None:
        super().__init__(output_dir, chunk_size, overlap)
        self._markdown_dir = (
            Path(markdown_dir) if markdown_dir is not None else get_default_markdowns_dir()
        )

    @property
    def markdown_dir(self) -> str:
        """Directorio de Markdown de entrada configurado."""
        return str(self._markdown_dir)

    def prepare_from_pdf(
        self,
        pdf_path: Path,
        output_dir: Path | None = None,
        pdf_roots: Sequence[Path] | None = None,
    ) -> dict[str, Any]:
        """Prepara un PDF para embeddings.

        Lee el markdown asociado al PDF y lo divide en chunks.
        Este es el método público principal que puede ser usado fuera
        del módulo.

        Args:
            pdf_path: Ruta al archivo PDF original
            output_dir: Directorio donde guardar el output (usa self._output_dir si es None)
            pdf_roots: Carpetas de PDFs de entrada (por defecto ``PDFs/``), para
                localizar el Markdown en ``markdown_dir`` con la misma ruta relativa

        Returns:
            Diccionario con los datos de embeddings listos para vectorizar:
                - source_pdf: Ruta del PDF original
                - chunks: Lista de dicts con {text, size, start_paragraph}
                - chunk_size: Tamaño usado
                - overlap: Overlap usado
        """
        resolved_output_dir = output_dir or Path(self._output_dir)
        roots = pdf_roots if pdf_roots is not None else [Path(DEFAULT_PDF_DIRECTORY)]
        use_case = PrepareEmbeddingsUseCase(
            markdown_reader=FileMarkdownReader(),
            embedding_writer=JsonEmbeddingWriter(),
            chunking_strategy=ChunkingStrategy(
                chunk_size=self._chunk_size, overlap=self._overlap
            ),
            markdown_dir=self._markdown_dir,
        )
        return use_case.execute(pdf_path, resolved_output_dir, tuple(roots))

    def get_chunks(self, text: str) -> list[dict[str, Any]]:
        """Obtiene chunks de un texto dado.

        Método público que puede ser usado independientemente
        para probar o reutilizar la lógica de chunking.

        Args:
            text: Texto del cual obtener chunks

        Returns:
            Lista de diccionarios con {text, size, start_paragraph}
        """
        strategy = ChunkingStrategy(chunk_size=self._chunk_size, overlap=self._overlap)
        return strategy.chunk(text)


def prepare_from_pdf(
    pdf_path: Path,
    output_dir: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> dict[str, Any]:
    """Función de conveniencia para preparar un PDF para embeddings.

    Args:
        pdf_path: Ruta al archivo PDF original
        output_dir: Directorio donde guardar el output (usa outputs/chunks por defecto si es None)
        chunk_size: Tamaño de chunk (usa configuración por defecto si es None)
        overlap: Overlap entre chunks (usa configuración por defecto si es None)

    Returns:
        Diccionario con los datos de embeddings listos para vectorizar
    """
    instance = EmbeddingPreparation(
        output_dir=output_dir,
        chunk_size=DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size,
        overlap=DEFAULT_OVERLAP if overlap is None else overlap,
    )
    return instance.prepare_from_pdf(pdf_path, Path(output_dir) if output_dir else None)


__all__ = [
    "EmbeddingPreparation",
    "prepare_from_pdf",
]
