"""Entidades de dominio para la vectorización de embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _get_project_root() -> Path:
    """Obtiene la raíz del proyecto (donde está pyproject.toml)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def get_default_output_dir() -> Path:
    """Obtiene el directorio de output por defecto en la raíz del proyecto."""
    project_root = _get_project_root()
    output_dir = project_root / DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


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
    """Datos de vectorización resultado."""

    source_pdf: str
    model: str
    vectors: list[Vector]
    total_vectors: int

    def to_dict(self) -> dict[str, Any]:
        """Convierte los datos a diccionario para serialización."""
        return {
            "source_pdf": self.source_pdf,
            "model": self.model,
            "vectors": [v.to_dict() for v in self.vectors],
            "total_vectors": self.total_vectors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorizationData:
        """Crea VectorizationData desde un diccionario."""
        return cls(
            source_pdf=data.get("source_pdf", ""),
            model=data.get("model", ""),
            vectors=[Vector.from_dict(v) for v in data.get("vectors", [])],
            total_vectors=data.get("total_vectors", 0),
        )