"""Caso de uso: convertir un PDF jurídico en Markdown y su informe.

Solo depende de los puertos y del dominio: no importa PyMuPDF ni Markdown ni
escribe ficheros. El conversor trabaja con la capa de texto del PDF y no usa
OCR.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from lexforge.internal.application.acquisition import Acquisition, acquire_pages
from lexforge.internal.application.ports import (
    DocumentReader,
    PdfDocument,
    ProgressReporter,
    Renderer,
)
from lexforge.internal.application.report import ConversionReport
from lexforge.internal.application.result import ConversionResult
from lexforge.internal.domain.boilerplate import detect_boilerplate
from lexforge.internal.domain.language import detect_language
from lexforge.internal.domain.models import (
    BoilerplateMask,
    ConversionError,
    Para,
    PipelineOptions,
    RawPage,
)
from lexforge.internal.domain.paragraphs import merge_cross_page, paragraphs_from_pages
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.domain.titles import (
    choose_title,
    document_body_size,
    select_target_announcement,
    trim_tail_index,
)

LANGUAGE_SAMPLE_CHARS = 20000


@dataclass(frozen=True)
class _Analysis:
    """Lectura transversal del documento antes de construir la estructura."""

    mask: BoilerplateMask
    language: str
    language_confidence: float
    body_size: float


class PdfToMarkdownPipeline:
    """Orquesta el caso de uso con las dependencias inyectadas."""

    def __init__(
        self,
        reader: DocumentReader,
        renderer: Renderer,
        options: PipelineOptions,
        progress: ProgressReporter,
    ) -> None:
        self._reader: DocumentReader = reader
        self._renderer: Renderer = renderer
        self._options: PipelineOptions = options
        self._progress: ProgressReporter = progress

    def run(self, source: Path) -> ConversionResult:
        """Convierte ``source`` y devuelve el Markdown sin escribirlo."""
        source = Path(source)
        try:
            document = self._reader.open(source)
        except ConversionError as exc:
            return ConversionResult(source, error=str(exc))
        try:
            try:
                return self._convert(document, source)
            except ConversionError as exc:
                return ConversionResult(source, error=str(exc))
            except Exception as exc:  # noqa: BLE001 - se reporta por fichero
                return ConversionResult(source, error=f"Error inesperado: {exc}")
        finally:
            document.close()

    def _convert(self, document: PdfDocument, source: Path) -> ConversionResult:
        if document.needs_password:
            return ConversionResult(source, error="PDF protegido con contraseña")
        acquisition = acquire_pages(document, self._progress)
        pages = acquisition.pages
        if not pages or all(not page.lines() for page in pages):
            return ConversionResult(source, error="No se ha podido extraer texto del PDF")
        analysis = _analyse(pages)
        paragraphs, stats = _paragraphs(pages, analysis)
        paragraphs, target_meta = select_target_announcement(paragraphs, source.stem)
        paragraphs, removed_tail_index = trim_tail_index(paragraphs)
        if not paragraphs:
            return ConversionResult(source, error="El PDF no contiene texto aprovechable")
        title = choose_title(document.metadata().get("title"), source.stem, paragraphs)
        legal = parse_structure(
            paragraphs, title, analysis.language, analysis.body_size
        )
        markdown = self._renderer.render(legal)
        report = _report(
            source=source,
            pages=len(pages),
            acquisition=acquisition,
            analysis=analysis,
            title=legal.title,
            counts=dict(legal.counts),
            markdown=markdown,
            stats=stats,
            removed_tail_index=removed_tail_index,
            target_meta=target_meta,
        )
        return ConversionResult(
            source=source,
            pages=len(pages),
            markdown=markdown,
            report=report,
        )



def _analyse(pages: Sequence[RawPage]) -> _Analysis:
    mask = detect_boilerplate(pages)
    language, confidence = detect_language(_language_sample(pages, mask))
    return _Analysis(
        mask=mask,
        language=language,
        language_confidence=confidence,
        body_size=document_body_size(pages),
    )


def _language_sample(pages: Sequence[RawPage], mask: BoilerplateMask) -> str:
    return " ".join(
        line.text
        for page in pages
        if page.index not in mask.index_pages
        for line in page.lines()
    )[:LANGUAGE_SAMPLE_CHARS]


def _paragraphs(
    pages: Sequence[RawPage], analysis: _Analysis
) -> tuple[list[Para], Counter[str]]:
    stats: Counter[str] = Counter()
    paragraphs = paragraphs_from_pages(
        pages, analysis.mask, analysis.body_size, stats
    )
    return merge_cross_page(paragraphs, stats), stats


def _report(
    *,
    source: Path,
    pages: int,
    acquisition: Acquisition,
    analysis: _Analysis,
    title: str,
    counts: dict[str, int],
    markdown: str,
    stats: Counter[str],
    removed_tail_index: bool,
    target_meta: Mapping[str, bool | float | int],
) -> ConversionReport:
    return ConversionReport(
        source=str(source),
        pages=pages,
        hyphen_joins=stats.get("hyphen_joins", 0),
        removed_header_lines=analysis.mask.stats.get("header_lines", 0),
        removed_footer_lines=analysis.mask.stats.get("footer_lines", 0),
        removed_stamp_lines=analysis.mask.stats.get("stamp_lines", 0),
        removed_margin_lines=analysis.mask.stats.get("margin_lines", 0),
        removed_index_pages=analysis.mask.stats.get("index_pages", 0),
        removed_tail_index=bool(removed_tail_index),
        trimmed_to_target=bool(target_meta.get("trimmed_to_target", False)),
        target_match=float(target_meta.get("target_match", 0.0)),
        target_start=int(target_meta.get("target_start", -1)),
        target_end=int(target_meta.get("target_end", 0)),
        language=analysis.language,
        language_confidence=round(analysis.language_confidence, 3),
        title=title,
        counts=counts,
        output_chars=len(markdown),
        warnings=list(acquisition.warnings),
    )
