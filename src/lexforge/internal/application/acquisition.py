"""Adquisición de páginas: el texto nativo de cada página del PDF.

Es política de aplicación: no conoce PyMuPDF, solo los puertos. El conversor
no tiene OCR: una página escaneada (una imagen sin capa de texto) aporta solo
el texto que traiga incrustado y deja un aviso.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lexforge.internal.application.ports import PdfDocument, ProgressReporter
from lexforge.internal.domain.models import Block, PageKind, PageProbe, RawPage


@dataclass
class Acquisition:
    """Páginas adquiridas y avisos del proceso."""

    pages: list[RawPage]
    warnings: list[str] = field(default_factory=list)


def decide_acquisition(probe: PageProbe) -> PageKind:
    """Clasifica la página por su capa de texto: nativa, escaneada, mixta o vacía."""
    if probe.text_chars == 0:
        return PageKind.SCANNED if probe.has_images else PageKind.EMPTY
    if probe.text_chars < 25 and probe.has_images:
        return PageKind.SCANNED
    if probe.text_chars < 120 and probe.alpha_ratio < 0.55:
        return PageKind.SCANNED
    if (
        probe.text_chars < 500
        and probe.image_coverage >= 0.55
        and probe.alpha_ratio < 0.80
    ):
        return PageKind.MIXED
    return PageKind.NATIVE


def acquire_pages(document: PdfDocument, progress: ProgressReporter) -> Acquisition:
    """Recorre el documento y ensambla las páginas con sus líneas nativas."""
    pages: list[RawPage] = []
    warnings: list[str] = []
    total = document.page_count
    for index in range(total):
        page = document.page(index)
        progress.page(index + 1, total)
        probe = page.probe()
        kind = decide_acquisition(probe)
        if kind is PageKind.SCANNED:
            warnings.append(
                f"Página {index + 1}: es una imagen escaneada; sin OCR solo se usa su texto incrustado."
            )
        lines = page.native_lines()
        if not lines:
            kind = PageKind.EMPTY
        pages.append(
            RawPage(
                index=index,
                width=page.width,
                height=page.height,
                blocks=[Block(lines=lines)],
                kind=kind,
                probe=probe,
            )
        )
    return Acquisition(pages=pages, warnings=warnings)