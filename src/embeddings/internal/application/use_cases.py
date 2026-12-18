"""Casos de uso para la preparación de embeddings.

Contiene la lógica de aplicación que coordina entidades y puertos.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from embeddings.internal.application.ports import (
    ChunkingStrategyPort,
    EmbeddingWriter,
    MarkdownReader,
)
from embeddings.internal.domain.entities import Chunk, EmbeddingData
from embeddings.internal.domain.exceptions import MarkdownNotFoundError, OutputError

_OUTPUT_FILENAME_TEMPLATE = "{stem}_embeddings.json"


class PrepareEmbeddingsUseCase:
    """Caso de uso para preparar embeddings desde un PDF.

    Coordina la lectura del markdown, el chunking y la escritura del output.
    """

    def __init__(
        self,
        markdown_reader: MarkdownReader,
        embedding_writer: EmbeddingWriter,
        chunking_strategy: ChunkingStrategyPort,
        markdown_dir: Path | None = None,
    ) -> None:
        self._markdown_reader = markdown_reader
        self._embedding_writer = embedding_writer
        self._chunking_strategy = chunking_strategy
        self._markdown_dir = markdown_dir

    def execute(
        self,
        pdf_path: Path,
        output_dir: Path,
        pdf_roots: Sequence[Path] = (),
    ) -> dict[str, Any]:
        """Ejecuta el caso de uso completo.

        Args:
            pdf_path: Ruta al archivo PDF original
            output_dir: Directorio donde guardar el output
            pdf_roots: Carpetas de PDFs de entrada, para localizar el Markdown
                con la misma ruta relativa dentro de ``markdown_dir``

        Returns:
            Diccionario con los datos de embeddings preparados
        """
        try:
            content = self._read_markdown(pdf_path, pdf_roots)
        except MarkdownNotFoundError:
            print(f"⚠ No se encontró markdown para: {pdf_path.name}", file=sys.stderr)
            return self._empty_result(pdf_path)

        embedding_data = self._build_embedding_data(pdf_path, content)
        self._save(embedding_data, self._output_path(pdf_path, output_dir))
        return embedding_data.to_dict()

    def _read_markdown(self, pdf_path: Path, pdf_roots: Sequence[Path]) -> str:
        """Lee el Markdown de ``markdown_dir`` (misma ruta relativa) o, si no existe,
        el ``.md`` junto al PDF."""
        for candidate in self._markdown_candidates(pdf_path, pdf_roots):
            try:
                return self._markdown_reader.read(candidate)
            except MarkdownNotFoundError:
                continue
        raise MarkdownNotFoundError(str(pdf_path.with_suffix(".md")))

    def _markdown_candidates(
        self, pdf_path: Path, pdf_roots: Sequence[Path]
    ) -> list[Path]:
        candidates: list[Path] = []
        if self._markdown_dir is not None:
            relative = _relative_to_roots(pdf_path, pdf_roots)
            candidates.append(self._markdown_dir / relative.with_suffix(".md"))
        candidates.append(pdf_path.with_suffix(".md"))
        return candidates

    def _build_embedding_data(self, pdf_path: Path, content: str) -> EmbeddingData:
        chunks = [Chunk(**chunk) for chunk in self._chunking_strategy.chunk(content)]
        return EmbeddingData(
            source_pdf=str(pdf_path),
            chunks=chunks,
            chunk_size=self._chunking_strategy.chunk_size,
            overlap=self._chunking_strategy.overlap,
        )

    def _output_path(self, pdf_path: Path, output_dir: Path) -> Path:
        return output_dir / _OUTPUT_FILENAME_TEMPLATE.format(stem=pdf_path.stem)

    def _save(self, embedding_data: EmbeddingData, output_path: Path) -> None:
        try:
            self._embedding_writer.write(embedding_data, output_path)
        except OutputError as exc:
            print(f"✗ Error guardando {output_path}: {exc}", file=sys.stderr)

    def _empty_result(self, pdf_path: Path) -> dict[str, Any]:
        return {
            "source_pdf": str(pdf_path),
            "chunks": [],
            "chunk_size": self._chunking_strategy.chunk_size,
            "overlap": self._chunking_strategy.overlap,
        }


def _relative_to_roots(pdf_path: Path, pdf_roots: Sequence[Path]) -> Path:
    """Ruta del PDF respecto a la carpeta de entrada que lo contiene; si no, su nombre."""
    resolved = pdf_path.resolve()
    for root in pdf_roots:
        try:
            return resolved.relative_to(Path(root).resolve())
        except ValueError:
            continue
    return Path(pdf_path.name)
