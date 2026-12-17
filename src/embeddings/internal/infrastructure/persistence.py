"""Implementaciones de persistencia para embeddings."""

from __future__ import annotations

import json
from pathlib import Path

from embeddings.internal.domain.entities import EmbeddingData
from embeddings.internal.domain.exceptions import MarkdownNotFoundError, OutputError


class FileMarkdownReader:
    """Lee archivos markdown desde el sistema de archivos."""

    def read(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise MarkdownNotFoundError(str(path)) from exc
        except (OSError, UnicodeError) as exc:
            raise OutputError(str(path), exc) from exc


class JsonEmbeddingWriter:
    """Escribe datos de embeddings como JSON en el sistema de archivos."""

    def write(self, data: EmbeddingData, output_path: Path) -> None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(data.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as exc:
            raise OutputError(str(output_path), exc) from exc