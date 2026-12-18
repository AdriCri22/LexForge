"""Adaptadores de infraestructura para vectorización.

Implementaciones concretas de los puertos definidos en application/ports.py.
"""

from __future__ import annotations

from vectorize.internal.infrastructure.embedding import (
    GoogleEmbeddingClient,
    LlamaEmbeddingClient,
    LocalEmbeddingClient,
)
from vectorize.internal.infrastructure.persistence import (
    FileEmbeddingReader,
    FileVectorizationWriter,
)

__all__ = [
    "FileEmbeddingReader",
    "FileVectorizationWriter",
    "GoogleEmbeddingClient",
    "LlamaEmbeddingClient",
    "LocalEmbeddingClient",
]