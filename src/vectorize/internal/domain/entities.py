"""Entidades de dominio para la vectorización de embeddings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHUNKS_DIR = "outputs/chunks"
VECTORS_DIR = "outputs/vectors"
DEFAULT_INPUT_DIR = CHUNKS_DIR
DEFAULT_OUTPUT_DIR = VECTORS_DIR
DEFAULT_MODEL_NAME = "google/embeddinggemma-2"
GEMMA_MODEL_NAME = "google/embeddinggemma-2"
GEMMA_GGUF_RELATIVE_PATH = "tools/models/embeddinggemma-2-Q8_0.gguf"
GEMMA_GGUF_ENV_VAR = "LEXFORGE_EMBEDDING_GGUF"


def _get_project_root() -> Path:
    """Obtiene la raíz del proyecto (donde está pyproject.toml)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def get_default_output_dir() -> Path:
    """Obtiene el directorio de vectores por defecto en la raíz del proyecto."""
    return _ensure_dir(DEFAULT_OUTPUT_DIR)


def get_default_input_dir() -> Path:
    """Obtiene el directorio de chunks (entrada) por defecto en la raíz del proyecto."""
    return _ensure_dir(DEFAULT_INPUT_DIR)


def _ensure_dir(relative: str) -> Path:
    output_dir = _get_project_root() / Path(relative)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_default_gguf_path() -> Path:
    """Ruta del GGUF de EmbeddingGemma: variable de entorno o tools/models."""
    override = os.environ.get(GEMMA_GGUF_ENV_VAR)
    if override:
        return Path(override)
    return _get_project_root() / Path(GEMMA_GGUF_RELATIVE_PATH)


@dataclass(frozen=True)
class Vector:
    """Representa un vector de embedding."""

    chunk_index: int
    text: str
    embedding: list[float]
    size: int
    source_pdf: str

    def to_dict(self) -> dict[str, Any]:
        """Convierte el vector a diccionario."""
        return {
            "chunk_index": self.chunk_index,
            "text": self.text,
            "embedding": self.embedding,
            "size": self.size,
            "source_pdf": self.source_pdf,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Vector:
        """Crea un vector desde un diccionario."""
        return cls(
            chunk_index=data.get("chunk_index", 0),
            text=data.get("text", ""),
            embedding=data.get("embedding", []),
            size=data.get("size", 0),
            source_pdf=data.get("source_pdf", ""),
        )


@dataclass(frozen=True)
class VectorizationData:
    """Datos de vectorización resultado.

    Los campos ``runtime``, ``document_prefix``, ``query_prefix`` y
    ``dimensions`` son opcionales: solo se serializan cuando están definidos,
    para que los ficheros generados con otros modelos no cambien de formato.
    """

    source_pdf: str
    model: str
    vectors: list[Vector]
    total_vectors: int
    runtime: str | None = None
    document_prefix: str | None = None
    query_prefix: str | None = None
    dimensions: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convierte los datos a diccionario para serialización."""
        data: dict[str, Any] = {
            "source_pdf": self.source_pdf,
            "model": self.model,
            "vectors": [v.to_dict() for v in self.vectors],
            "total_vectors": self.total_vectors,
        }
        optional = {
            "runtime": self.runtime,
            "document_prefix": self.document_prefix,
            "query_prefix": self.query_prefix,
            "dimensions": self.dimensions,
        }
        data.update({key: value for key, value in optional.items() if value is not None})
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorizationData:
        """Crea VectorizationData desde un diccionario."""
        return cls(
            source_pdf=data.get("source_pdf", ""),
            model=data.get("model", ""),
            vectors=[Vector.from_dict(v) for v in data.get("vectors", [])],
            total_vectors=data.get("total_vectors", 0),
            runtime=data.get("runtime"),
            document_prefix=data.get("document_prefix"),
            query_prefix=data.get("query_prefix"),
            dimensions=data.get("dimensions"),
        )