"""Embeddings: preparación de documentos para vectorización.

El paquete está organizado en anillos:

    internal/ ....... implementación interna (domain, application, infrastructure)
    interface.py .... protocolo público (Protocol)
    base.py ......... fachada pública con implementación por defecto

La interfaz de línea de comandos es un adaptador aparte, en el paquete ``cli``.
"""

from __future__ import annotations

from embeddings.base import EmbeddingPreparation, prepare_from_pdf
from embeddings.interface import EmbeddingPreparationABC, EmbeddingPreparationInterface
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
    "EmbeddingPreparation",
    "EmbeddingPreparationABC",
    "EmbeddingPreparationInterface",
    "get_default_output_dir",
    "prepare_from_pdf",
]