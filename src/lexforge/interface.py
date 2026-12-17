"""Interfaz pública para la conversión de PDFs a Markdown.

Define el contrato que las implementaciones deben cumplir.
Los métodos y clases públicas de este módulo pueden ser utilizados por fuera
de este módulo.
"""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import Any, Protocol


class DocumentReader(Protocol):
    """Lee documentos PDF y expone una interfaz unificada."""

    @abstractmethod
    def open(self, source: Path) -> PdfDocument:
        """Abre un documento PDF."""
        ...


class PdfDocument(Protocol):
    """Documento PDF abierto."""

    @property
    @abstractmethod
    def page_count(self) -> int:
        """Número de páginas del documento."""
        ...

    @property
    @abstractmethod
    def needs_password(self) -> bool:
        """Si el documento está protegido con contraseña."""
        ...

    @abstractmethod
    def page(self, index: int) -> PdfPage:
        """Obtiene una página por índice."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Cierra el documento."""
        ...

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Metadatos del documento."""
        ...


class PdfPage(Protocol):
    """Página de un documento PDF."""

    @property
    @abstractmethod
    def width(self) -> float:
        """Ancho de la página en puntos."""
        ...

    @property
    @abstractmethod
    def height(self) -> float:
        """Alto de la página en puntos."""
        ...

    @abstractmethod
    def probe(self) -> PageProbe:
        """Obtiene información de la página sin extraer texto completo."""
        ...

    @abstractmethod
    def native_lines(self) -> list[Line]:
        """Extrae líneas de texto nativo de la página."""
        ...


class PageProbe(Protocol):
    """Información básica de una página para decidir estrategia de extracción."""

    index: int
    width: float
    height: float
    text_chars: int
    alpha_ratio: float
    word_count: int
    image_coverage: float
    has_images: bool
    text_block_count: int


class Line(Protocol):
    """Línea de texto extraída de una página."""

    text: str
    bbox: tuple
    size: float
    bold: bool
    page: int
    source: str
    conf: float


class ProgressReporter(Protocol):
    """Reporta progreso de la conversión."""

    @abstractmethod
    def page(self, current: int, total: int) -> None:
        """Reporta progreso de página actual."""
        ...


class Renderer(Protocol):
    """Renderiza la estructura del documento a Markdown."""

    @abstractmethod
    def render(self, document: Any) -> str:
        """Renderiza el documento a Markdown."""
        ...
