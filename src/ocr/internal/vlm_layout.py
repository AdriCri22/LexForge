"""Renglones de una parte de la página a partir de cajas sin texto, y el texto VLM repartido en ellos.

Los VLM leen bien pero no dan cajas de línea; párrafos, sangrías y huecos
(``ocr.internal.spacing``) las necesitan. Un detector de líneas da las cajas y
aquí se reparte el texto:

1. ``rows_from_boxes``: las cajas en orden de lectura (``spacing.reading_order``),
   sin rayas, puntos ni sellos, con los trozos de un mismo renglón unidos.
2. ``fit_paragraphs``: cada párrafo del VLM ocupa renglones seguidos, los que
   mejor cuadran su número de caracteres con su ancho. Así ninguna palabra cruza
   un salto de párrafo.
3. ``place_text``: dentro de cada párrafo, las palabras se reparten por ancho.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Sequence

from ocr.internal.models import Box, Line, Word
from ocr.internal.spacing import SAME_ROW_OVERLAP, reading_order
from ocr.internal.textutils import union
from ocr.internal.vlm_text import RegionText

# Cajas que no son texto, en alturas de línea medianas: una raya vertical o un
# punto son estrechos o bajos; un sello o una figura, muy altos.
MIN_WIDTH = 0.5
MIN_HEIGHT = 0.4
MAX_HEIGHT = 3.0
# Un renglón que no se usa para ningún párrafo cuesta esta fracción de su capacidad.
SKIP_COST = 0.6


def rows_from_boxes(
    boxes: Sequence[Sequence[float]], offset: tuple[float, float], scale: float, group: int
) -> list[Line]:
    """Renglones vacíos en coordenadas de página, en orden de lectura.

    ``boxes`` son ``(x0, y0, x1, y1, puntuación)`` en píxeles del recorte;
    ``offset`` es el origen del recorte y ``scale`` pasa de sus píxeles a la página.
    """
    if not boxes:
        return []
    heights = sorted(box[3] - box[1] for box in boxes)
    median_height = heights[len(heights) // 2]
    x, y = offset
    lines = []
    for x0, y0, x1, y1, score in (tuple(box[:5]) for box in boxes):
        width, height = x1 - x0, y1 - y0
        if width < MIN_WIDTH * median_height or not MIN_HEIGHT * median_height <= height <= MAX_HEIGHT * median_height:
            continue
        bbox = ((x0 + x) * scale, (y0 + y) * scale, (x1 + x) * scale, (y1 + y) * scale)
        line = Line(words=[], bbox=bbox, size=height * scale, source="vlm", conf=float(score))
        line.group = group
        lines.append(line)
    return merge_rows(reading_order(lines))


def merge_rows(ordered: Sequence[Line]) -> list[Line]:
    """Une los trozos seguidos de un mismo renglón (el criterio de ``spacing.reading_order``).

    Un detector parte a veces un renglón donde hay mucho espacio; si se dejan
    separados y alguno se queda sin palabras, el Markdown reagrupa los renglones
    de otra forma y cambia el orden de las palabras.
    """
    rows: list[list[Line]] = []
    for line in ordered:
        if rows and _same_row(rows[-1][-1], line):
            rows[-1].append(line)
        else:
            rows.append([line])
    merged = []
    for row in rows:
        line = Line(
            words=[word for part in row for word in part.words],
            bbox=union([part.bbox for part in row]),
            size=max(part.size for part in row),
            source=row[0].source,
            conf=min(part.conf for part in row),
        )
        line.group = row[0].group
        merged.append(line)
    return merged


def fit_paragraphs(
    widths: Sequence[float],
    sizes: Sequence[int],
    limits: Sequence[tuple[int, int] | None] | None = None,
) -> list[tuple[int, int]]:
    """Renglones ``[desde, hasta)`` de cada párrafo, en orden, para que sus caracteres cuadren con el ancho.

    Programación dinámica: un párrafo cuesta la diferencia entre sus caracteres y
    la capacidad de sus renglones (ancho por caracteres por unidad de ancho de la
    parte); un renglón sin párrafo cuesta ``SKIP_COST`` de su capacidad. Necesita
    al menos un renglón por párrafo. ``limits`` puede fijar para cada párrafo el
    intervalo ``[primero, último)`` de renglones que puede ocupar; si no cabe,
    devuelve una lista vacía.
    """
    rows, count = len(widths), len(sizes)
    if not count:
        return []
    if count > rows:
        raise ValueError(f"{count} párrafos no caben en {rows} renglones")
    per_width = sum(sizes) / (sum(widths) or 1.0)
    capacity = [0.0]
    for width in widths:
        capacity.append(capacity[-1] + width * per_width)
    widest = max(widths) * per_width
    infinity = float("inf")
    cost = [[infinity] * (rows + 1) for _ in range(count + 1)]
    previous: list[list[tuple[int, int]]] = [[(0, 0)] * (rows + 1) for _ in range(count + 1)]
    cost[0][0] = 0.0
    for placed in range(count + 1):
        for row in range(rows + 1):
            here = cost[placed][row]
            if here == infinity:
                continue
            if row < rows:
                skipped = here + SKIP_COST * widths[row] * per_width
                if skipped < cost[placed][row + 1]:
                    cost[placed][row + 1], previous[placed][row + 1] = skipped, (placed, row)
            if placed == count:
                continue
            limit = limits[placed] if limits is not None else None
            for end in range(row + 1, rows + 1):
                if limit is not None and (row < limit[0] or end > limit[1]):
                    continue
                filled = capacity[end] - capacity[row]
                total = here + abs(filled - sizes[placed])
                if total < cost[placed + 1][end]:
                    cost[placed + 1][end], previous[placed + 1][end] = total, (placed, row)
                if filled > 2 * sizes[placed] + 2 * widest:
                    break
    if cost[count][rows] == infinity:
        return []
    spans, placed, row = [], count, rows
    while placed or row:
        before_placed, before_row = previous[placed][row]
        if before_placed != placed:
            spans.append((before_row, row))
        placed, row = before_placed, before_row
    return spans[::-1]


def _row_limit(
    paragraph: int, text: RegionText, rows: Sequence[Line]
) -> tuple[int, int] | None:
    """Intervalo de renglones que solapa la caja del bloque de ``paragraph``."""
    if paragraph >= len(text.paragraph_boxes):
        return None
    box = text.paragraph_boxes[paragraph]
    if box is None:
        return None
    top, bottom = box[1], box[3]
    centers = [(row.bbox[1] + row.bbox[3]) / 2.0 for row in rows]
    inside = [index for index, center in enumerate(centers) if top <= center <= bottom]
    if not inside:
        inside = [
            index
            for index, row in enumerate(rows)
            if min(bottom, row.bbox[3]) - max(top, row.bbox[1]) > 0
        ]
    if not inside:
        return None
    return inside[0], inside[-1] + 1


def assign(widths: Sequence[float], text: RegionText, rows: Sequence[Line] | None = None) -> list[int]:
    """Renglón de cada palabra de ``text``: nunca retrocede y ninguna cruza un salto de párrafo."""
    groups: dict[int, list[int]] = defaultdict(list)
    # Más párrafos que renglones no tiene solución: la parte va entera como un párrafo.
    single = len(set(text.paragraph_of)) > len(widths)
    for index, paragraph in enumerate(text.paragraph_of):
        groups[0 if single else paragraph].append(index)
    order = sorted(groups)
    sizes = [sum(len(text.tokens[i]) + 1 for i in groups[p]) for p in order]
    spans: list[tuple[int, int]] = []
    if not single and rows is not None and text.paragraph_boxes:
        limits = [_row_limit(paragraph, text, rows) for paragraph in order]
        if any(limit is not None for limit in limits):
            spans = fit_paragraphs(widths, sizes, limits)
    if not spans:
        spans = fit_paragraphs(widths, sizes)
    result = [0] * len(text.tokens)
    for paragraph, (start, end) in zip(order, spans):
        indexes = groups[paragraph]
        row_indexes = list(range(start, end))
        placed = _spread([len(text.tokens[i]) + 1 for i in indexes], [widths[r] for r in row_indexes])
        for index, offset in zip(indexes, placed):
            result[index] = row_indexes[offset]
    return result


def place_text(rows: Sequence[Line], text: RegionText) -> list[Line]:
    """Los renglones con sus palabras; los que se quedan sin ninguna se descartan."""
    if not rows or not text.tokens:
        return []
    owners = assign([row.bbox[2] - row.bbox[0] for row in rows], text, rows)
    words: dict[int, list[str]] = defaultdict(list)
    row_paragraph: dict[int, int] = {}
    mixed: set[int] = set()
    for token, owner, paragraph in zip(text.tokens, owners, text.paragraph_of):
        words[owner].append(token)
        if owner in row_paragraph and row_paragraph[owner] != paragraph:
            mixed.add(owner)
        else:
            row_paragraph[owner] = paragraph
    result = []
    for index, row in enumerate(rows):
        if index in words:
            line = Line(words=[Word(" ".join(words[index]), row.bbox, row.conf)], bbox=row.bbox,
                        size=row.size, source=row.source, conf=row.conf)
            line.group = row.group
            if index not in mixed:
                line.paragraph = row_paragraph.get(index)
            result.append(line)
    return result


def region_row(box: Box, group: int) -> Line:
    """La parte entera como un solo renglón, cuando el detector no encuentra ninguno."""
    line = Line(words=[], bbox=box, size=box[3] - box[1], source="vlm", conf=0.0)
    line.group = group
    return line


def _same_row(last: Line, line: Line) -> bool:
    height = min(last.bbox[3] - last.bbox[1], line.bbox[3] - line.bbox[1])
    centers = abs((last.bbox[1] + last.bbox[3]) - (line.bbox[1] + line.bbox[3])) / 2.0
    return centers < SAME_ROW_OVERLAP * max(1.0, height)


def _spread(sizes: Sequence[int], weights: Sequence[float]) -> list[int]:
    """Posición (0..len(weights)-1) de cada palabra seguida, en proporción a ``weights``."""
    total_weight = sum(weights) or 1.0
    bounds, accumulated = [], 0.0
    for weight in weights:
        accumulated += weight / total_weight
        bounds.append(accumulated)
    total, accumulated, result = float(sum(sizes)), 0.0, []
    for size in sizes:
        middle = (accumulated + size / 2) / total
        accumulated += size
        result.append(min(bisect.bisect_left(bounds, middle), len(weights) - 1))
    return result
