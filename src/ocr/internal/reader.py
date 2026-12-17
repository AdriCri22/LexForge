"""Lectura completa de una imagen: partes de la página, su texto y su Markdown.

La página se prepara entera y se divide en partes (``page``: enderezado, rayas,
PP-DocLayoutV3) y se reescala a la altura de x de referencia. De cada parte,
Surya OCR 2.5 da el texto (``vlm_text``) y el detector PP-OCRv6 los renglones
(``vlm_layout``); después se miden párrafos y huecos y se compone el Markdown.
La configuración por defecto usa Surya como lector único.

Las peticiones de todas las partes salen a la vez y el detector trabaja mientras
tanto.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Protocol

from PIL import ImageOps

from ocr.internal import spacing as _spacing
from ocr.internal.layout import CUT_HYPHENS, SENTENCE_END
from ocr.internal.line_detector import LineDetector
from ocr.internal.page import (
    RegionReading,
    detect_regions,
    prepare_page,
    refine_lines,
    with_paragraphs,
)
from ocr.internal.preprocess import rescale_to_x_height
from ocr.internal.regions import column_groups, crop_region
from ocr.internal.settings import OcrSettings
from ocr.internal.surya import SuryaReader
from ocr.internal.tiles import TILE_MARGIN, Tile, split
from ocr.internal.vlm_layout import place_text, region_row, rows_from_boxes
from ocr.internal.vlm_text import region_text

# Líneas en blanco entre dos partes de la página (cabecera, columnas, pie).
BLANK_LINES_BETWEEN_PARTS = 1
# Peticiones simultáneas a los servidores VLM.
MAX_REQUESTS = 8



class TextReader(Protocol):
    def read(self, image) -> str: ...


class BoxDetector(Protocol):
    def detect(self, image) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class Readers:
    """Quién lee el texto (``primary``) y ``detector``."""

    primary: TextReader
    detector: BoxDetector

    @classmethod
    def from_settings(cls, settings: OcrSettings) -> Readers:
        """Lectores por defecto: Surya OCR 2.5 como lector único y PP-OCRv6 para renglones."""
        return cls(
            SuryaReader(settings),
            LineDetector(settings.detector_model, settings.device),
        )


@lru_cache(maxsize=1)
def default_readers() -> Readers:
    """Los lectores de ``OcrSettings.from_env()``; el detector se carga una vez por proceso."""
    return Readers.from_settings(OcrSettings.from_env())


@dataclass
class PageReading:
    """Partes de la página leídas en orden de lectura y su Markdown.

    ``report`` es el informe del motor: avisos, ángulo de enderezado, píxeles de
    rayas borrados y qué lecturas se usaron en cada parte (``vlm_sources``).
    """

    regions: list[RegionReading]
    markdown: str
    report: dict[str, Any] = field(default_factory=dict)


def _continues_across_columns(previous, current) -> bool:
    """¿El primer párrafo de una columna continúa el último de la anterior?"""
    if not previous.lines or not current.lines:
        return False
    previous_text = previous.lines[-1].text.rstrip()
    next_text = current.lines[0].text.lstrip()
    if not previous_text or not next_text:
        return False
    if previous_text.endswith(CUT_HYPHENS):
        return next_text[:1].isalpha()
    if previous_text.rstrip("\"'»”’").endswith(SENTENCE_END):
        return False
    return next_text[:1].islower()


def render_markdown(regions: Sequence[RegionReading]) -> str:
    """Las partes en orden de lectura, separadas por ``BLANK_LINES_BETWEEN_PARTS`` líneas en blanco.

    Dentro de cada parte, un párrafo por línea, la sangría en espacios
    (tres por nivel) y las líneas en blanco medidas en la imagen
    (``ocr.internal.spacing``). Un párrafo que sigue en la columna siguiente se
    une al de la columna anterior en vez de separarse por una línea en blanco.
    """
    blocks: list[list[Any]] = []
    kinds: list[str] = []
    for region in regions:
        if not region.paragraphs:
            continue
        paragraphs = list(region.paragraphs)
        merged = False
        if blocks and region.region.kind == "column" and kinds[-1] == "column":
            previous = blocks[-1][-1]
            first = paragraphs[0]
            if _continues_across_columns(previous, first):
                blocks[-1][-1] = replace(previous, lines=[*previous.lines, *first.lines])
                paragraphs = paragraphs[1:]
                merged = True
        if merged:
            blocks[-1].extend(paragraphs)
        elif paragraphs:
            blocks.append(paragraphs)
            kinds.append(region.region.kind)
    rendered = [_spacing.render(paragraphs).strip("\n") for paragraphs in blocks]
    rendered = [block for block in rendered if block]
    separator = "\n" * (BLANK_LINES_BETWEEN_PARTS + 1)
    return separator.join(rendered) + "\n" if rendered else ""


def read_page(image, readers: Readers | None = None, index: int = 0) -> PageReading:
    """Lee ``image`` por partes (cabecera, columnas, pie) y compone su Markdown."""
    readers = readers or default_readers()
    measured, measures = prepare_page(image)
    report: dict[str, Any] = {"warnings": [], **measures, "vlm_sources": []}
    scaled, factor = rescale_to_x_height(measured)
    regions, warnings = detect_regions(scaled, index)
    report["warnings"].extend(warnings)
    pieces = [crop_region(scaled, region) for region in regions]
    # Los renglones se detectan antes de leer: deciden en qué trozos se manda cada parte (``tiles``).
    plans = [
        [(tile, _tile_image(piece, tile)) for tile in split(piece.width, piece.height, readers.detector.detect(piece))]
        for piece, _ in pieces
    ]
    pool = ThreadPoolExecutor(max_workers=MAX_REQUESTS)
    try:
        pending = [
            [pool.submit(_read_tile, readers.primary, image) for _, image in plan]
            for plan in plans
        ]
        readings = []
        for region, (piece, offset), group, plan, reads in zip(regions, pieces, column_groups(regions), plans, pending):
            lines = []
            for tile_index, ((tile, _), future) in enumerate(zip(plan, reads)):
                rows = rows_from_boxes(tile.boxes, offset, 1.0 / factor, group) or [
                    region_row(_page_box(piece, offset, factor, tile), group)
                ]
                result = future.result()
                text = (
                    region_text(result)
                    if isinstance(result, str)
                    else _blocks_region_text(result, piece, tile, offset, factor)
                )
                report["vlm_sources"].append(text.source)
                placed = place_text(rows, text)
                for line in placed:
                    line.tile = tile_index
                lines.extend(placed)
            readings.append(RegionReading(region, piece, lines))
    finally:
        # Si el lector principal falla, las peticiones que quedan no se esperan.
        pool.shutdown(wait=True, cancel_futures=True)
    readings = [
        replace(reading, lines=refine_lines(reading.lines, measured))
        for reading in readings
    ]
    readings, warnings = with_paragraphs(readings, measured, index, 1.0, 1.0)
    report["warnings"].extend(warnings)
    return PageReading(readings, render_markdown(readings), report)


def _read_tile(reader, image):
    """Bloques estructurados del lector si los da; si no, su texto plano."""
    read_blocks = getattr(reader, "read_blocks", None)
    if callable(read_blocks):
        return read_blocks(image)
    return reader.read(image)


def _blocks_region_text(blocks, piece, tile: Tile, offset: tuple[int, int], factor: float):
    """Texto de los bloques con la caja de página de cada párrafo."""
    if tile.top == 0 and tile.bottom == piece.height:
        origin_x, origin_y = 0.0, 0.0
    else:
        origin_x, origin_y = -float(TILE_MARGIN), float(tile.top - TILE_MARGIN)
    lines: list[str] = []
    boxes: list[tuple[float, float, float, float] | None] = []
    for block in blocks:
        bbox = block.get("bbox")
        page_box = None
        if bbox:
            page_box = (
                (bbox[0] + origin_x + offset[0]) / factor,
                (bbox[1] + origin_y + offset[1]) / factor,
                (bbox[2] + origin_x + offset[0]) / factor,
                (bbox[3] + origin_y + offset[1]) / factor,
            )
        for line in block.get("lines", []):
            lines.append(line)
            boxes.append(page_box)
    return region_text("\n".join(lines), boxes)


def _tile_image(piece, tile: Tile):
    """La franja ``tile`` de la parte con margen blanco; la parte misma si es entera."""
    if tile.top == 0 and tile.bottom == piece.height:
        return piece
    return ImageOps.expand(piece.crop((0, tile.top, piece.width, tile.bottom)), border=TILE_MARGIN, fill=255)


def _page_box(piece, offset: tuple[int, int], factor: float, tile: Tile) -> tuple[float, float, float, float]:
    """La franja ``tile`` en coordenadas de página, como renglón único si el detector no vio ninguno."""
    x, y = offset
    return (x / factor, (y + tile.top) / factor, (x + piece.width) / factor, (y + tile.bottom) / factor)

