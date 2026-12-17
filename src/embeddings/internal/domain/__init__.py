"""Entidades y reglas de negocio puras para embeddings."""

from __future__ import annotations

from embeddings.internal.domain.entities import (
    Chunk,
    ChunkingStrategy,
    EmbeddingData,
    get_default_output_dir,
)
from embeddings.internal.domain.exceptions import EmbeddingError

__all__ = [
    "Chunk",
    "ChunkingStrategy",
    "EmbeddingData",
    "EmbeddingError",
    "get_default_output_dir",
]