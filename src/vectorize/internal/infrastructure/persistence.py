"""Implementaciones de persistencia para vectorización."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vectorize.internal.domain.entities import VectorizationData
from vectorize.internal.domain.exceptions import InputFileError, OutputError


class FileEmbeddingReader:
    """Lee archivos de embeddings preparados desde el sistema de archivos."""

    def read(self, path: Path) -> dict[str, Any]:
        try:
            with open(path, encoding="utf-8") as embeddings_file:
                return json.load(embeddings_file)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise InputFileError(str(path), exc) from exc


class FileVectorizationWriter:
    """Escribe datos de vectorización como JSON en el sistema de archivos."""

    def write(self, data: VectorizationData, output_path: Path) -> None:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(data.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as exc:
            raise OutputError(str(output_path), exc) from exc
