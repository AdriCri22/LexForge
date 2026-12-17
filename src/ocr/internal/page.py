"""La página antes y después de leerla: preparación, partes y párrafos.

* ``prepare_page``: tinta de color, fondo, perspectiva, enderezado y rayas horizontales
  fuera, sobre la página entera
  (medidos en un recorte pequeño, el ángulo sale mal).
* ``detect_regions``: partes de la página en orden de lectura (PP-DocLayoutV3);
  sin detector, la página es una sola parte.
* ``with_paragraphs``: párrafos y líneas en blanco de cada parte, medidos en la
  página enderezada (``ocr.internal.spacing``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ocr.internal.models import Line, Word
from ocr.internal.preprocess import available as spacing_available
from ocr.internal.preprocess import (
    deskew,
    drop_color_ink,
    enhance_contrast,
    ink_edges,
    normalize_background,
    rectify_perspective,
    remove_rules,
)
from ocr.internal.regions import (
    LayoutBlock,
    LayoutModelError,
    PageRegion,
    load_detector,
    reading_order,
)
from ocr.internal.spacing import PageImage, SpacedParagraph, SpacingSegmenter


@dataclass
class RegionReading:
    """Una parte de la página: el recorte que se leyó y sus líneas.

    Las líneas ya están en coordenadas de página y su ``group`` es el de la región
    (columna de izquierda a derecha, o -1 para cabecera, pie y bloques a todo el ancho).
    """

    region: PageRegion
    image: Any
    lines: list[Line]
    # Párrafos de ``lines`` con las líneas en blanco medidas en la página
    # (``ocr.internal.spacing``). Vacío si no se pudieron medir.
    paragraphs: list[SpacedParagraph] = field(default_factory=list)


def prepare_page(image) -> tuple[Any, dict[str, Any]]:
    """La página en grises, plana, con el papel a blanco, enderezada y sin rayas horizontales, y lo que se midió."""
    image, perspective = rectify_perspective(drop_color_ink(image))
    image, background = normalize_background(image)
    image, skew = deskew(image)
    image, enhanced = enhance_contrast(image)
    measures: dict[str, Any] = {
        "perspective_corrected": perspective,
        "background_normalized": background,
        "deskew_angle": skew,
        "contrast_enhanced": enhanced,
    }
    image, measures["rule_pixels_removed"] = remove_rules(image)
    return image, measures


def detect_regions(image, index: int) -> tuple[list[PageRegion], list[str]]:
    """Partes de la página en orden de lectura y los avisos; sin detector, la página es una sola parte."""
    detector, reason = load_detector()
    if detector is not None:
        try:
            found = reading_order(detector.regions(image.convert("RGB")))
            reason = "el detector no encontró ninguna parte"
        except LayoutModelError as exc:
            found, reason = [], str(exc)
        if found:
            return found, []
    whole = LayoutBlock("text", (0.0, 0.0, float(image.width), float(image.height)), 1.0, 1)
    return [PageRegion("column", [whole], order=1)], [f"Página {index + 1}: {reason}; se lee como una sola parte."]


def refine_lines(lines: Sequence[Line], image) -> list[Line]:
    """Ajusta los bordes horizontales de las líneas a la tinta real de ``image``."""
    if not lines:
        return []
    boxes = ink_edges(image, [line.bbox for line in lines])
    refined: list[Line] = []
    for line, box in zip(lines, boxes):
        if box == line.bbox:
            refined.append(line)
            continue
        words = [Word(word.text, box, word.conf) for word in line.words]
        refined.append(replace(line, words=words, bbox=box))
    return refined


def with_paragraphs(
    readings: Sequence[RegionReading],
    image,
    index: int,
    scale: float,
    scale_y: float,
) -> tuple[list[RegionReading], list[str]]:
    """Las partes con sus párrafos y líneas en blanco medidos sobre ``image``, y los avisos.

    ``image`` es la página enderezada sin reescalar y ``scale`` las unidades de
    las líneas por píxel de esa imagen.
    Es una medida auxiliar: si falla, la lectura sigue sin párrafos y solo se avisa.
    """
    try:
        page = PageImage(image, scale, scale_y) if spacing_available() else None
        measured = [replace(reading, paragraphs=SpacingSegmenter(page).segment(reading.lines)) for reading in readings]
        return measured, []
    except Exception as exc:  # noqa: BLE001 - la lectura no depende de esta medida
        warning = f"Página {index + 1}: no se pudieron medir los huecos entre líneas ({exc})."
        return [replace(reading, paragraphs=[]) for reading in readings], [warning]
