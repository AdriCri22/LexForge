"""Adaptador de PyMuPDF: único punto de contacto con la librería de PDF.

Traduce la API del framework a los puertos ``DocumentReader``, ``PdfDocument``
y ``PdfPage`` que consume el caso de uso.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lexforge.internal.domain.exceptions import ConversionError
from lexforge.internal.domain.geometry import _median, _union, overlap
from lexforge.internal.domain.layout import (
    column_index,
    has_parallel_columns,
    line_columns,
)
from lexforge.internal.domain.models import Box, Line, PageProbe, Word

try:
    import pymupdf as fitz  # type: ignore
except ImportError:  # versiones antiguas del paquete
    try:
        import fitz  # type: ignore
    except ImportError:
        fitz = None


class PyMuPdfReader:
    """Abre documentos PDF con PyMuPDF."""

    def open(self, source: Path) -> PyMuPdfDocument:
        if fitz is None:
            raise ConversionError("Falta PyMuPDF: pip install -r requirements.txt")
        try:
            document = fitz.open(str(source))
        except Exception as exc:
            raise ConversionError(f"No se puede abrir el PDF: {exc}") from exc
        return PyMuPdfDocument(document)


class PyMuPdfDocument:
    """Documento abierto; oculta ``fitz.Document`` al caso de uso."""

    def __init__(self, document) -> None:
        self._document = document

    @property
    def page_count(self) -> int:
        return int(self._document.page_count)

    @property
    def needs_password(self) -> bool:
        return bool(self._document.needs_pass)

    def metadata(self) -> Mapping[str, object]:
        return dict(self._document.metadata or {})

    def page(self, index: int) -> PyMuPdfPage:
        return PyMuPdfPage(self._document[index], index)

    def close(self) -> None:
        try:
            self._document.close()
        except Exception:
            pass


class PyMuPdfPage:
    """Página abierta; expone lo que la adquisición necesita."""

    def __init__(self, page, index: int) -> None:
        self._page = page
        self._index: int = index

    @property
    def width(self) -> float:
        return float(self._page.rect.width)

    @property
    def height(self) -> float:
        return float(self._page.rect.height)

    def probe(self) -> PageProbe:
        return probe_native_page(self._page, self._index)

    def native_lines(self) -> list[Line]:
        return extract_native_lines(self._page, self._index)


def _rect(bbox):
    if fitz is None:
        raise ConversionError("Falta PyMuPDF: pip install -r requirements.txt")
    return fitz.Rect(bbox)


def _image_coverage(page) -> tuple[float, bool]:
    area = abs(page.rect.width * page.rect.height) or 1.0
    covered = 0.0
    infos = []
    try:
        infos = page.get_image_info() or []
    except Exception:
        infos = []
    for info in infos:
        try:
            r = _rect(info["bbox"]) & page.rect
            if not r.is_empty:
                covered += abs(r.width * r.height)
        except Exception:
            continue
    has_images = bool(infos)
    if not has_images:
        try:
            has_images = bool(page.get_images(full=True))
        except Exception:
            has_images = False
        if has_images:
            covered = max(covered, area * 0.6)
    return min(1.0, covered / area), has_images


def probe_native_page(page, index: int) -> PageProbe:
    """L1: mide cuánto texto nativo hay y cuánta imagen ocupa la página."""
    try:
        text = page.get_text("text") or ""
    except Exception:
        text = ""
    chars = len(text.strip())
    alpha = sum(1 for c in text if c.isalpha())
    words = len(re.findall(r"\w+", text))
    coverage, has_images = _image_coverage(page)
    return PageProbe(
        index=index,
        width=float(page.rect.width),
        height=float(page.rect.height),
        text_chars=chars,
        alpha_ratio=(alpha / chars) if chars else 0.0,
        word_count=words,
        image_coverage=coverage,
        has_images=has_images,
        text_block_count=0,
    )


def _native_line_styles(page) -> list[tuple[Box, float, bool, int]]:
    styles: list[tuple[Box, float, bool, int]] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return styles
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            sizes: list[tuple[float, int]] = []
            bold = False
            flags = 0
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt.strip():
                    continue
                sizes.append((float(span.get("size", 0.0)), len(txt)))
                f = int(span.get("flags", 0))
                flags |= f
                font = (span.get("font", "") or "").lower()
                if (f & 16) or "bold" in font or "black" in font or "heavy" in font:
                    bold = True
            if sizes:
                size = max(sizes, key=lambda x: x[1])[0]
                styles.append((tuple(line.get("bbox", (0, 0, 0, 0))), size, bold, flags))
    return styles


def _style_for(
    bbox: Box, styles: Sequence[tuple[Box, float, bool, int]]
) -> tuple[float, bool, int]:
    best = None
    best_ov = 0.0
    for sbox, size, bold, flags in styles:
        ov = overlap(bbox, sbox)
        if ov > best_ov:
            best_ov = ov
            best = (size, bold, flags)
    if best and best[0] > 0:
        return best
    height = max(1.0, bbox[3] - bbox[1])
    return max(6.0, height * 0.85), False, 0


def _line_from_words(words: list[Word], page: int) -> Line:
    bbox = _union([w.bbox for w in words])
    heights = [w.bbox[3] - w.bbox[1] for w in words if w.bbox[3] > w.bbox[1]]
    confs = [w.conf for w in words if w.conf > 0]
    return Line(
        words=words,
        bbox=bbox,
        size=_median(heights) or 10.0,
        page=page,
        source="native",
        conf=(sum(confs) / len(confs)) if confs else 1.0,
    )


def words_to_lines(words: Sequence[Word], page_index: int = 0) -> list[Line]:
    """Reconstruye líneas visuales desde palabras, separando columnas por huecos."""
    if not words:
        return []
    heights = [w.bbox[3] - w.bbox[1] for w in words if w.bbox[3] > w.bbox[1]]
    h = _median(heights) or 10.0
    tol = max(1.5, h * 0.6)
    rows: list[dict[str, Any]] = []
    for w in sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2.0, w.bbox[0])):
        cy = (w.bbox[1] + w.bbox[3]) / 2.0
        placed = False
        for row in reversed(rows[-4:]):
            if abs(row["cy"] - cy) <= tol:
                row["words"].append(w)
                row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                row["n"] += 1
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "n": 1, "words": [w]})
    gap_threshold = max(5.0, h * 0.90)
    lines: list[Line] = []
    for row in rows:
        row["words"].sort(key=lambda w: w.bbox[0])
        segment = [row["words"][0]]
        for w in row["words"][1:]:
            gap = w.bbox[0] - segment[-1].bbox[2]
            if gap > gap_threshold:
                lines.append(_line_from_words(segment, page_index))
                segment = [w]
            else:
                segment.append(w)
        lines.append(_line_from_words(segment, page_index))
    return lines


def extract_native_lines(page, index: int) -> list[Line]:
    """L2: reconstruye líneas visuales desde palabras nativas.

    No se confía en ``block_no/line_no``: algunas capas de texto agrupan en la
    misma línea palabras de columnas distintas y eso rompe el orden de lectura.
    """
    styles = _native_line_styles(page)
    try:
        raw_words = page.get_text("words") or []
    except Exception:
        raw_words = []
    from lexforge.internal.domain.text import _clean_token

    words: list[Word] = []
    for item in raw_words:
        if len(item) < 8:
            continue
        x0, y0, x1, y1, text = item[:5]
        text = _clean_token(str(text).strip())
        if not text:
            continue
        words.append(
            Word(text=text, bbox=(float(x0), float(y0), float(x1), float(y1)))
        )
    lines = words_to_lines(words, index)
    # Las columnas se detectan sobre las líneas ya reconstruidas: agrupar
    # palabras por sangrías parte líneas del bloque de firmas ("Mando a todos
    # los" / "españoles, particulares...").
    columns = line_columns(lines, page.rect.width)
    if not (columns and has_parallel_columns(lines, columns)):
        columns = []
    if columns:
        for line in lines:
            line.group = column_index(line, columns)
    else:
        for line in lines:
            line.group = 0
    for line in lines:
        size, bold, flags = _style_for(line.bbox, styles)
        line.size = size
        line.bold = bold
        line.flags = flags
    return lines