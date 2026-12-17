"""Implementaciones de estrategias de chunking."""

from __future__ import annotations

from embeddings.internal.domain.entities import Chunk
from embeddings.internal.domain.entities import (
    ChunkingStrategy as DomainChunkingStrategy,
)


class ParagraphChunkingStrategy:
    """Estrategia de chunking basada en párrafos.

    Divide el texto en chunks de tamaño configurable con overlap.
    Los párrafos (separados por doble newline) son la unidad base.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self._strategy = DomainChunkingStrategy(chunk_size=chunk_size, overlap=overlap)

    def chunk(self, text: str) -> list[Chunk]:
        """Divide el texto en chunks.

        Args:
            text: Texto a dividir

        Returns:
            Lista de chunks
        """
        chunks_data = self._strategy.chunk(text)
        return [Chunk(**c) for c in chunks_data]


# Alias para compatibilidad
ChunkingStrategy = ParagraphChunkingStrategy