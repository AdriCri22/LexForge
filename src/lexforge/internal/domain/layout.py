"""Rejilla de la página: columnas y orden de lectura."""

from __future__ import annotations

import math
from collections.abc import Sequence

from lexforge.internal.domain.geometry import _median
from lexforge.internal.domain.models import Box, Line


def line_columns(lines: Sequence[Line], page_width: float) -> list[tuple[float, float]]:
    """Columnas detectadas por los huecos verticales entre cajas de línea.

    Un pasillo tipográfico real no está cubierto por ninguna línea de la banda
    de cuerpo. Un falso corte del OCR (que parte una línea en dos cajas) sí
    queda cubierto por otras líneas de la misma columna, así que no genera
    columna propia. Es más robusto que la proyección de tinta, que confunde el
    fondo gris del escaneo con texto.
    """
    if len(lines) < 6:
        return []
    bin_width = max(2.0, page_width * 0.004)
    bins = int(page_width / bin_width) + 2
    coverage = [0] * bins
    for line in lines:
        start = max(0, int(line.bbox[0] // bin_width))
        end = min(bins - 1, int(line.bbox[2] // bin_width))
        for index in range(start, end + 1):
            coverage[index] += 1
    occupied = [index for index, count in enumerate(coverage) if count > 0]
    if not occupied:
        return []
    left, right = occupied[0], occupied[-1]
    limit = max(4, int(len(lines) * 0.02))
    min_run = max(1, int(page_width * 0.004 / bin_width))
    cuts: list[float] = []
    run_start: int | None = None
    for index in range(left, right + 1):
        if coverage[index] <= limit:
            if run_start is None:
                run_start = index
        elif run_start is not None:
            if index - run_start >= min_run:
                cuts.append((run_start + index) / 2.0 * bin_width)
            run_start = None
    if run_start is not None and right + 1 - run_start >= min_run:
        cuts.append((run_start + right + 1) / 2.0 * bin_width)
    bounds = [left * bin_width] + cuts + [right * bin_width]
    columns = [
        (bounds[i], bounds[i + 1])
        for i in range(len(bounds) - 1)
        if bounds[i + 1] - bounds[i] >= max(24.0, page_width * 0.10)
    ]
    return columns if len(columns) >= 2 else []


def column_index(line: Line, columns: Sequence[tuple[float, float]]) -> int:
    """Columna con la que la línea comparte más anchura."""
    best = 0
    bestoverlap = float("-inf")
    for index, (x0, x1) in enumerate(columns):
        overlap = min(line.bbox[2], x1) - max(line.bbox[0], x0)
        if overlap > bestoverlap:
            bestoverlap = overlap
            best = index
    return best


def has_parallel_columns(
    lines: Sequence[Line], columns: Sequence[tuple[float, float]]
) -> bool:
    """¿Hay columnas que discurren en paralelo?

    En una maqueta multicolumna hay líneas de columnas distintas a la misma
    altura. En un texto a una columna con sangrías, las líneas se suceden
    verticalmente y nunca comparten fila, así que las sangrías no se confunden
    con columnas.
    """
    if len(columns) < 2 or len(lines) < 6:
        return False
    slots = [
        (
            column_index(line, columns),
            (line.bbox[1] + line.bbox[3]) / 2.0,
            max(1.0, line.bbox[3] - line.bbox[1]),
        )
        for line in lines
        if (line.bbox[2] - line.bbox[0]) > 4.0
    ]
    slots.sort(key=lambda slot: slot[1])
    shared = sum(
        1
        for (first, y1, h1), (second, y2, h2) in zip(slots, slots[1:])
        if first != second and abs(y1 - y2) <= max(h1, h2) * 0.6
    )
    return shared >= max(3, int(len(slots) * 0.10))


def _best_split(
    ids: list[int], boxes: Sequence[Box], axis: int, min_gap: float
) -> tuple[list[int], list[int]] | None:
    if len(ids) < 2:
        return None
    start, end = (0, 2) if axis == 0 else (1, 3)
    ordered = sorted(ids, key=lambda i: boxes[i][start])
    groups: list[list[int]] = []
    current = [ordered[0]]
    current_end = boxes[ordered[0]][end]
    for idx in ordered[1:]:
        s = boxes[idx][start]
        e = boxes[idx][end]
        if s - current_end >= min_gap:
            groups.append(current)
            current = [idx]
            current_end = e
        else:
            current.append(idx)
            current_end = max(current_end, e)
    groups.append(current)
    if len(groups) < 2:
        return None
    best_index = -1
    best_gap = -1.0
    for g in range(1, len(groups)):
        left_max = max(boxes[i][end] for i in groups[g - 1])
        right_min = min(boxes[i][start] for i in groups[g])
        gap = right_min - left_max
        if gap > best_gap:
            best_gap = gap
            best_index = g
    if best_index <= 0:
        return None
    left = [i for group in groups[:best_index] for i in group]
    right = [i for group in groups[best_index:] for i in group]
    return left, right


def xy_cut_order(boxes: Sequence[Box]) -> list[int]:
    """L3a: orden de lectura por cortes recursivos.

    Prioriza el corte vertical (columnas) cuando existe un pasillo real; si no,
    corta horizontalmente. Un titular a todo el ancho impide el corte vertical
    y fuerza a separar primero arriba/abajo, que es el orden correcto.
    """
    if not boxes:
        return []
    heights = [b[3] - b[1] for b in boxes if b[3] > b[1]]
    lh = _median(heights) or 10.0
    min_x = max(10.0, lh * 1.1)
    min_y = max(0.5, lh * 0.55)

    def recurse(ids: list[int]) -> list[int]:
        if len(ids) <= 1:
            return list(ids)
        split = _best_split(ids, boxes, 0, min_x)
        if split:
            left, right = split
            minimum = max(2, math.ceil(0.08 * len(ids)))
            if len(left) >= minimum and len(right) >= minimum:
                return recurse(left) + recurse(right)
        split = _best_split(ids, boxes, 1, min_y)
        if split:
            top, bottom = split
            if top and bottom:
                return recurse(top) + recurse(bottom)
        return sorted(ids, key=lambda i: (round(boxes[i][1], 1), boxes[i][0]))

    return recurse(list(range(len(boxes))))


def _row_major_order(lines: Sequence[Line]) -> list[Line]:
    """Ordena por columna, fila y posición horizontal.

    Vision asigna a veces a dos fragmentos de una misma línea alturas que
    difieren en un par de puntos; ordenar por ``bbox[1]`` invierte su orden e
    inserta texto de una fila en medio de otra. Se agrupan primero en filas por
    el centro vertical.
    """
    ordered = sorted(
        lines, key=lambda line: (line.group, (line.bbox[1] + line.bbox[3]) / 2.0, line.bbox[0])
    )
    result: list[Line] = []
    row: list[Line] = []
    center = 0.0
    for line in ordered:
        cy = (line.bbox[1] + line.bbox[3]) / 2.0
        height = max(1.0, line.bbox[3] - line.bbox[1])
        if row:
            # Usar la altura mínima evita que una caja OCR inflada absorba la
            # línea siguiente como si fuera un fragmento de la misma fila.
            row_height = min(max(1.0, item.bbox[3] - item.bbox[1]) for item in row)
            same_row = line.group == row[0].group and abs(cy - center) <= max(
                1.5, min(height, row_height) * 0.55
            )
        else:
            same_row = False
        if row and not same_row:
            row.sort(key=lambda item: item.bbox[0])
            result.extend(row)
            row = []
        center = cy if not row else (center * len(row) + cy) / (len(row) + 1)
        row.append(line)
    if row:
        row.sort(key=lambda item: item.bbox[0])
        result.extend(row)
    return result