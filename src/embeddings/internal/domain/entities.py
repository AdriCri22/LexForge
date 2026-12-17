"""Entidades de dominio para la preparación de embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP = 50

_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}[ \t]*", flags=re.MULTILINE)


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
class Chunk:
    """Representa un chunk de texto para embeddings."""

    text: str
    size: int
    start_paragraph: str

    def to_dict(self) -> dict[str, Any]:
        """Convierte el chunk a diccionario."""
        return {
            "text": self.text,
            "size": self.size,
            "start_paragraph": self.start_paragraph,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Crea un chunk desde un diccionario."""
        return cls(
            text=data.get("text", ""),
            size=data.get("size", 0),
            start_paragraph=data.get("start_paragraph", ""),
        )


@dataclass(frozen=True)
class EmbeddingData:
    """Datos de embeddings preparados para vectorización."""

    source_pdf: str
    chunks: list[Chunk]
    chunk_size: int
    overlap: int

    def to_dict(self) -> dict[str, Any]:
        """Convierte los datos a diccionario para serialización."""
        return {
            "source_pdf": self.source_pdf,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbeddingData:
        """Crea EmbeddingData desde un diccionario."""
        return cls(
            source_pdf=data.get("source_pdf", ""),
            chunks=[Chunk.from_dict(c) for c in data.get("chunks", [])],
            chunk_size=data.get("chunk_size", DEFAULT_CHUNK_SIZE),
            overlap=data.get("overlap", DEFAULT_OVERLAP),
        )


class ChunkingStrategy:
    """Estrategia de chunking para dividir texto en fragmentos.

    Divide el texto en chunks de tamaño configurable con overlap.
    Los párrafos (separados por doble newline) son la unidad base.
    """

    def __init__(
        self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
    ) -> None:
        self._chunk_size = chunk_size
        self._overlap = overlap

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def overlap(self) -> int:
        return self._overlap

    def chunk(self, text: str) -> list[dict[str, Any]]:
        """Divide el texto en chunks para embeddings.

        Args:
            text: Texto a dividir

        Returns:
            Lista de diccionarios con {text, size, start_paragraph}
        """
        paragraphs = self._split_paragraphs(text)
        chunks: list[dict[str, Any]] = []
        current_chunk: list[str] = []
        current_size = 0

        for paragraph in paragraphs:
            paragraph_size = len(paragraph.split())
            if current_chunk and current_size + paragraph_size > self._chunk_size:
                chunks.append(self._chunk_dict(current_chunk, current_size))
                current_chunk = self._with_overlap(current_chunk, paragraph)
                current_size = self._word_count(current_chunk)
                continue
            current_chunk.append(paragraph)
            current_size += paragraph_size

        if current_chunk:
            chunks.append(self._chunk_dict(current_chunk, current_size))
        return chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        cleaned = _MARKDOWN_HEADING_RE.sub("", text)
        return [paragraph.strip() for paragraph in cleaned.split("\n\n") if paragraph.strip()]

    def _with_overlap(self, current_chunk: list[str], paragraph: str) -> list[str]:
        overlap = current_chunk[-self._overlap :] if self._overlap > 0 else []
        return overlap + [paragraph]

    @staticmethod
    def _chunk_dict(chunk_lines: list[str], size: int) -> dict[str, Any]:
        return {
            "text": " ".join(chunk_lines),
            "size": size,
            "start_paragraph": chunk_lines[0],
        }

    @staticmethod
    def _word_count(lines: list[str]) -> int:
        return len(" ".join(lines).split())