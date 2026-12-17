"""Adaptadores de infraestructura para embeddings.

Implementaciones concretas de los puertos definidos en application/ports.py.
"""

from __future__ import annotations

from embeddings.internal.infrastructure.chunking import ParagraphChunkingStrategy
from embeddings.internal.infrastructure.persistence import (
    FileMarkdownReader,
    JsonEmbeddingWriter,
)

__all__ = [
    "FileMarkdownReader",
    "JsonEmbeddingWriter",
    "ParagraphChunkingStrategy",
]