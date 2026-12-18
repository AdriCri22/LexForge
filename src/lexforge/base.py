"""Clases base abstractas para la conversión de PDFs a Markdown.

Define la interfaz pública que las implementaciones deben cumplir.
Los métodos públicos pueden ser invocados desde fuera del módulo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypeVar

from lexforge.interface import DocumentReader, ProgressReporter, Renderer
from lexforge.internal.application.pipeline import PdfToMarkdownPipeline
from lexforge.internal.application.result import ConversionResult
from lexforge.internal.domain.models import PipelineOptions

T = TypeVar("T")


def _resolve(value: T | None, default: T) -> T:
    return default if value is None else value


def _progress_for(options: PipelineOptions) -> ProgressReporter:
    if not options.verbose:
        from lexforge.internal.infrastructure.progress import NullProgress
        return NullProgress()
    from lexforge.internal.infrastructure.progress import StderrProgress
    return StderrProgress()


# Directorio de Markdown generados por la conversión, en la raíz del proyecto
MARKDOWNS_DIR = "outputs/markdowns"
DEFAULT_OUTPUT_DIR = MARKDOWNS_DIR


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
    output_dir = project_root / Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir





class ConverterBase(ABC):
    """Clase base abstracta para la conversión de PDFs a Markdown.

    Define la interfaz pública que las implementaciones deben cumplir.
    Los métodos públicos pueden ser invocados desde fuera del módulo.
    """

    def __init__(
        self,
        options: PipelineOptions | None = None,
        reader: DocumentReader | None = None,
        renderer: Renderer | None = None,
        progress: ProgressReporter | None = None,
        ocr_reader: Any | None = None,
    ) -> None:
        self.options: PipelineOptions = (
            options if options is not None else PipelineOptions()
        )
        self._pipeline: PdfToMarkdownPipeline = PdfToMarkdownPipeline(
            self._default_reader() if reader is None else reader,
            self._default_renderer() if renderer is None else renderer,
            self.options,
            _resolve(progress, _progress_for(self.options)),
        )

    @abstractmethod
    def _default_reader(self) -> DocumentReader:
        """Retorna el lector de documentos por defecto."""
        ...

    @abstractmethod
    def _default_renderer(self) -> Renderer:
        """Retorna el renderizador por defecto."""
        ...

    def convert(self, source: Path, target: Path) -> ConversionResult:
        """Convierte ``source`` y escribe el Markdown en ``target``."""
        result = self.run(source)
        if result.ok:
            target = Path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            _ = target.write_text(result.markdown, encoding="utf-8")
            result.output = target
            result.report.output = str(target)
        return result

    def run(self, source: Path) -> ConversionResult:
        """Convierte ``source`` y devuelve el resultado sin escribirlo."""
        return self._pipeline.run(source)


class Converter(ConverterBase):
    """Conversión de un PDF jurídico a Markdown.

    Si el PDF es una imagen (scaneado), usa OCR para convertirlo a Markdown
    con títulos y secciones. Si el PDF tiene capa de texto nativa, no usa OCR.
    """

    def __init__(
        self,
        options: PipelineOptions | None = None,
        reader: DocumentReader | None = None,
        renderer: Renderer | None = None,
        progress: ProgressReporter | None = None,
        ocr_reader: Any | None = None,
    ) -> None:
        super().__init__(options, reader, renderer, progress, ocr_reader)

    def _default_reader(self) -> DocumentReader:
        from lexforge.internal.infrastructure.pdf_mupdf import PyMuPdfReader
        return PyMuPdfReader()

    def _default_renderer(self) -> Renderer:
        from lexforge.internal.infrastructure.markdown import MarkdownRenderer
        return MarkdownRenderer(self.options.style, self.options.page_markers)


def convert_pdf(
    source: Path, target: Path, options: PipelineOptions | None = None
) -> ConversionResult:
    """Atajo de una sola llamada, equivalente a ``Converter(options).convert``."""
    return Converter(options).convert(source, target)


__all__ = [
    "Converter",
    "ConverterBase",
    "convert_pdf",
]