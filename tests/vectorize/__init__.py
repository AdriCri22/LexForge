"""Tests for the vectorize module."""

from __future__ import annotations

from vectorize.base import Vectorization
from vectorize.interface import VectorizationABC, VectorizationInterface
from vectorize.internal.application.ports import EmbeddingClient, VectorizationWriter
from vectorize.internal.application.use_cases import (
    VectorizeBatchUseCase,
    VectorizeChunksUseCase,
    VectorizeFileUseCase,
)
from vectorize.internal.domain.entities import (
    Vector,
    VectorizationData,
    get_default_output_dir,
)
from vectorize.internal.domain.exceptions import VectorizationError
from vectorize.internal.infrastructure.embedding import (
    GoogleEmbeddingClient,
    LocalEmbeddingClient,
)
from vectorize.internal.infrastructure.persistence import (
    FileEmbeddingReader,
    FileVectorizationWriter,
)

__all__ = [
    "EmbeddingClient",
    "FileEmbeddingReader",
    "FileVectorizationWriter",
    "GoogleEmbeddingClient",
    "LocalEmbeddingClient",
    "Vector",
    "Vectorization",
    "VectorizationABC",
    "VectorizationData",
    "VectorizationError",
    "VectorizationInterface",
    "VectorizationWriter",
    "VectorizeBatchUseCase",
    "VectorizeChunksUseCase",
    "VectorizeFileUseCase",
    "get_default_output_dir",
]
