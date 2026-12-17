"""Casos del banco de validación: imágenes, transcripciones y referencias de partes."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from framework.paths import PATHS, SuitePaths


class ValidationCatalog:
    """Descubre los casos por nombre de fichero, sin manifiesto.

    Un caso es ``images/<id>.png`` con su transcripción
    ``validation/05_markdowns/<id>.md``. Las páginas completas (``*page*.png``)
    tienen además la referencia de sus partes en ``validation/01_layout/<id>.json``.
    """

    def __init__(self, paths: SuitePaths = PATHS) -> None:
        self.paths = paths

    def image(self, name: str) -> Path:
        return self.paths.images / f"{name}.png"

    def load_image(self, name: str):
        """La imagen en escala de grises, como se pasa al OCR."""
        with Image.open(self.image(name)) as source:
            return source.convert("L")

    def transcription(self, name: str) -> Path:
        return self.paths.reference_markdowns / f"{name}.md"

    def layout_reference(self, name: str) -> Path:
        return self.paths.reference_layouts / f"{name}.json"

    def images(self) -> list[str]:
        """Todas las imágenes del banco (páginas completas y recortes)."""
        return sorted(path.stem for path in self.paths.images.glob("*.png"))

    def pages(self) -> list[str]:
        """Las páginas completas: tienen cabecera, columnas y pie."""
        return sorted(path.stem for path in self.paths.images.glob("*page*.png"))

    def is_page(self, name: str) -> bool:
        return "page" in name

    def pages_with_transcription(self) -> list[str]:
        return [name for name in self.pages() if self.transcription(name).is_file()]

    def transcriptions(self) -> set[str]:
        return {
            path.stem
            for path in self.paths.reference_markdowns.glob("*.md")
            if path.name != "README.md"
        }

    def layout_references(self) -> list[str]:
        return sorted(path.stem for path in self.paths.reference_layouts.glob("*.json"))

    def entries(self) -> list[dict[str, str]]:
        """Casos con ``id``, ``image`` y ``validation`` (el formato que usa ``benchmark.py``)."""
        return [
            {"id": name, "image": f"{name}.png", "validation": f"{name}.md"}
            for name in self.images()
        ]

    # Coherencia del banco ------------------------------------------------

    def images_without_transcription(self) -> list[str]:
        known = self.transcriptions()
        return [f"{name}.png" for name in self.images() if name not in known]

    def transcriptions_without_image(self) -> list[str]:
        return sorted(name for name in self.transcriptions() if not self.image(name).is_file())

    def empty_transcriptions(self) -> list[str]:
        """Transcripciones sin ninguna línea de texto fuera de los comentarios."""
        return [
            name
            for name in sorted(self.transcriptions())
            if not [
                line
                for line in self.transcription(name).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("<!--")
            ]
        ]

    def pages_without_layout_reference(self) -> list[str]:
        references = set(self.layout_references())
        return [name for name in self.pages() if name not in references]

    def layout_references_without_page(self) -> list[str]:
        pages = set(self.pages())
        return [name for name in self.layout_references() if name not in pages]


CATALOG = ValidationCatalog()
