"""Trozos de una parte de la página para que los VLM la lean sin reducirla.

El lector reduce por dentro la imagen que recibe. Los límites de reducción
(``MAX_PIXELS`` para el total y ``MAX_LONGEST_EDGE`` para el lado mayor) son los
medidos en el banco de validación. Una columna de página entera (unos 1250 ×
4500 px con la x a 30 px) llega con la x a 10-13 px y se pierden letras.

La parte se corta entre renglones del detector en trozos que no se reduzcan.
Solo se trocea si la reducción sería notable (``MAX_REDUCTION``) y cada trozo tiene
al menos ``MIN_TILE_HEIGHT`` px: en una parte muy ancha los trozos serían tiras de
2-3 renglones y el VLM, sin contexto, lee peor que con la parte reducida.
Medido en el banco de validación: diferencias de texto de 142 a 119 y CER de
0,0065 a 0,0057; trocear en tiras de 450 px lo empeora (147 y 0,0100).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

MAX_PIXELS = 1_003_520
MAX_LONGEST_EDGE = 1540
MAX_REDUCTION = 0.8
MIN_TILE_HEIGHT = 650
# Margen blanco alrededor de cada trozo, como el de las partes (``regions.WHITE_MARGIN``).
TILE_MARGIN = 24
# Holgura que se reserva por si el corte cae cerca de un renglón.
TILE_PAD = 6

Box = Sequence[float]


@dataclass(frozen=True)
class Tile:
    """Franja ``[top, bottom)`` de la parte, en sus píxeles, y las cajas de renglón que contiene."""

    top: int
    bottom: int
    boxes: list[Box]


def model_scale(width: int, height: int) -> float:
    """Factor al que quedaría una imagen de ``width`` × ``height`` px tras la reducción."""
    primary = math.sqrt(MAX_PIXELS / (width * height))
    return min(1.0, primary, MAX_LONGEST_EDGE / max(width, height))


def tile_height(width: int) -> int:
    """Alto máximo de un trozo de ``width`` px que no se reduce.

    Si la parte es más ancha que ``MAX_LONGEST_EDGE``, trocear no lo evita y solo
    cuenta ``MAX_PIXELS``.
    """
    side = width + 2 * TILE_MARGIN
    limit = MAX_PIXELS / side
    if side <= MAX_LONGEST_EDGE:
        limit = min(limit, MAX_LONGEST_EDGE)
    return int(limit - 2 * TILE_MARGIN - 2 * TILE_PAD)


def split(width: int, height: int, boxes: Sequence[Box]) -> list[Tile]:
    """Trozos de una parte de ``width`` × ``height`` px con las cajas ``boxes`` (``x0, y0, x1, y1, …``).

    Una sola franja (la parte entera) si no hace falta trocear. Los trozos cubren
    la parte sin solaparse y se cortan a media distancia entre dos renglones, así
    ningún renglón queda partido y uno que el detector no vio cae en algún trozo.
    """
    limit = tile_height(width)
    if not boxes or model_scale(width, height) >= MAX_REDUCTION or limit < MIN_TILE_HEIGHT:
        return [Tile(0, height, list(boxes))]
    groups = _bands(boxes, limit)
    edges = [0]
    for previous, following in zip(groups, groups[1:]):
        edges.append(int((max(box[3] for box in previous) + min(box[1] for box in following)) / 2))
    edges.append(height)
    return [Tile(top, bottom, group) for (top, bottom), group in zip(zip(edges, edges[1:]), groups)]


def _bands(boxes: Sequence[Box], limit: float) -> list[list[Box]]:
    """Las cajas de arriba abajo en grupos de alto ``limit`` como mucho; no se corta entre cajas que se solapan."""
    groups: list[list[Box]] = []
    for box in sorted(boxes, key=lambda box: box[1]):
        if groups:
            current = groups[-1]
            top, bottom = min(b[1] for b in current), max(b[3] for b in current)
            if box[1] < bottom or box[3] - top <= limit:
                current.append(box)
                continue
        groups.append([box])
    return groups
