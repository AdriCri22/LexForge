"""Entidades de dominio para la preparación de embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHUNKS_DIR = "outputs/chunks"
MARKDOWNS_DIR = "outputs/markdowns"
DEFAULT_OUTPUT_DIR = CHUNKS_DIR
DEFAULT_CHUNK_SIZE = 300
DEFAULT_OVERLAP = 40

_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+(\S.*)$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_START_WORDS = 12


def _get_project_root() -> Path:
    """Obtiene la raíz del proyecto (donde está pyproject.toml)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def get_default_output_dir() -> Path:
    """Obtiene el directorio de chunks (salida) por defecto en la raíz del proyecto."""
    project_root = _get_project_root()
    output_dir = project_root / Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_default_markdowns_dir() -> Path:
    """Directorio de Markdown generados por la conversión (entrada de embeddings)."""
    return _get_project_root() / Path(MARKDOWNS_DIR)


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

    El markdown se divide en secciones por sus encabezados (``#`` a ``######``).
    Una sección de hasta ``chunk_size`` palabras es un único chunk. Una sección
    más larga se parte por párrafos, y por frases o palabras si hace falta, en
    piezas de como máximo ``chunk_size`` palabras (encabezado incluido). Cada
    pieza tras la primera repite el encabezado y las últimas ``overlap``
    palabras de la pieza anterior. Nunca se mezclan secciones distintas.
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
        chunks: list[dict[str, Any]] = []
        for heading, paragraphs in self._split_sections(text):
            chunks.extend(self._chunk_section(heading, paragraphs))
        return chunks

    def _split_sections(self, text: str) -> list[tuple[str | None, list[str]]]:
        """Parte el texto en (encabezado, párrafos) según las líneas de encabezado."""
        sections: list[tuple[str | None, list[str]]] = []
        heading: str | None = None
        lines: list[str] = []
        for line in text.splitlines():
            match = _HEADING_LINE_RE.match(line)
            if match is None:
                lines.append(line)
                continue
            if heading is not None or any(item.strip() for item in lines):
                sections.append((heading, self._paragraphs("\n".join(lines))))
            heading, lines = match.group(1).strip(), []
        if heading is not None or any(item.strip() for item in lines):
            sections.append((heading, self._paragraphs("\n".join(lines))))
        return sections

    @staticmethod
    def _paragraphs(text: str) -> list[str]:
        return [
            " ".join(paragraph.split())
            for paragraph in _PARAGRAPH_SPLIT_RE.split(text)
            if paragraph.strip()
        ]

    def _chunk_section(self, heading: str | None, paragraphs: list[str]) -> list[dict[str, Any]]:
        heading_words = heading.split() if heading else []
        section_words = heading_words + [word for item in paragraphs for word in item.split()]
        if not section_words:
            return []
        if len(section_words) <= self._chunk_size:
            return [self._chunk_dict(section_words, heading)]
        return [
            self._chunk_dict(heading_words + piece, heading)
            for piece in self._pieces(heading_words, paragraphs)
        ]

    def _pieces(self, heading_words: list[str], paragraphs: list[str]) -> list[list[str]]:
        """Piezas de palabras (sin encabezado) que, con el encabezado, caben en chunk_size."""
        overlap = min(max(self._overlap, 0), self._chunk_size // 2)
        budget = max(1, self._chunk_size - len(heading_words) - overlap)
        pieces: list[list[str]] = []
        current: list[str] = []
        units_in_current = 0
        for unit in self._units(paragraphs, budget):
            fits = len(heading_words) + len(current) + len(unit) <= self._chunk_size
            if units_in_current and not fits:
                pieces.append(current)
                current = current[-overlap:] if overlap else []
                units_in_current = 0
            current = current + unit
            units_in_current += 1
        if units_in_current:
            pieces.append(current)
        return pieces

    def _units(self, paragraphs: list[str], budget: int) -> list[list[str]]:
        """Unidades de palabras de como máximo ``budget``: párrafo, frase o trozo de palabras."""
        units: list[list[str]] = []
        for paragraph in paragraphs:
            if len(paragraph.split()) <= budget:
                units.append(paragraph.split())
                continue
            for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
                words = sentence.split()
                if len(words) <= budget:
                    if words:
                        units.append(words)
                    continue
                units.extend(words[start : start + budget] for start in range(0, len(words), budget))
        return units

    @staticmethod
    def _chunk_dict(words: list[str], heading: str | None) -> dict[str, Any]:
        start = heading if heading else " ".join(words[:_START_WORDS])
        return {
            "text": " ".join(words),
            "size": len(words),
            "start_paragraph": start,
        }
