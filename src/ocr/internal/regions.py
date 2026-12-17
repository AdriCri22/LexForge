"""Partes de una página: cabecera, columnas y pie, en orden de lectura.

:class:`PageRegionDetector` usa el modelo de maquetación PP-DocLayoutV3 (Baidu,
cargado con ``transformers``) para encontrar los bloques de la página y su
clase (``header``, ``number``, ``text``, ``paragraph_title``, ``footer``…), y los
agrupa en las partes que interesan para leer la página:

* **header**: lo que hay encima del cuerpo y va por hoja, no por columna
  (bloques ``header``, un ``number`` de página arriba y cualquier bloque que
  queda entre la cabecera y el comienzo de todas las demás columnas).
* **column**: los bloques del cuerpo agrupados por su posición horizontal. Un
  bloque que cruza varias columnas (un título a todo el ancho) es una columna
  propia y parte el cuerpo en franjas.
* **footer**: lo que hay debajo del cuerpo (``footer``, ``number`` abajo).

No hay más tipos: el resto de clases del modelo (``text``,
``paragraph_title``, ``table``…) solo sirven para formar las columnas.

Orden: cabecera, luego cada franja de arriba abajo y, dentro de la franja, las
columnas de izquierda a derecha, y por último el pie.

La dependencia es opcional (``requirements-neural.txt``): sin ``transformers``
:func:`load_detector` devuelve ``None`` y el motivo; si el modelo no se puede
cargar, la inferencia lanza :class:`LayoutModelError`. Corre en la GPU si PyTorch
la ve (``LEXFORGE_DEVICE``).
"""

from __future__ import annotations

import importlib.util
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from ocr.internal.cache import cached, image_key
from ocr.internal.settings import OcrSettings

MODEL = "PaddlePaddle/PP-DocLayoutV3_safetensors"
# Confianza mínima de un bloque del modelo.
MIN_SCORE = 0.4
# Clases del modelo que forman cabecera o pie por su posición.
HEADER_LABELS = frozenset({"header"})
FOOTER_LABELS = frozenset({"footer"})
PAGE_NUMBER_LABELS = frozenset({"number"})
# Dos bloques son de la misma columna si se solapan en horizontal al menos esta
# fracción del más estrecho.
COLUMN_OVERLAP = 0.5
# Un bloque del cuerpo es «a todo el ancho» si ocupa al menos esta fracción del
# cuerpo y solapa con más de una columna.
FULL_WIDTH_SHARE = 0.6
# Margen (px) para considerar que un bloque empieza debajo de la cabecera: las
# cajas del modelo pueden solaparse unos píxeles.
HEADER_SLACK = 10.0
# Hueco máximo (en alturas de línea) entre dos bloques de la cabecera: uno más
# separado ya es el cuerpo (el título del documento bajo el número de página).
HEADER_ROW_GAP = 1.5
# Dos grupos de bloques están lado a lado (columnas distintas) si algún bloque
# de uno comparte al menos esta fracción de altura con uno del otro.
SIDE_BY_SIDE_OVERLAP = 0.3
# Tinta de cabecera que no detecta el modelo, en alturas de línea de la cabecera:
# tamaño de una letra, distancia para unir letras en una caja, ancho mínimo de
# la caja, margen alrededor de los bloques ya detectados y hueco con el cuerpo.
HEADER_INK_MIN_HEIGHT = 0.25
HEADER_INK_MAX_HEIGHT = 1.6
HEADER_INK_MAX_ASPECT = 8.0
# Una raya horizontal es ancha y fina; un componente ancho con altura de texto
# (una palabra que el escaneo ha unido) no se descarta.
INK_RULE_MAX_HEIGHT = 0.5
HEADER_INK_JOIN = 0.8
HEADER_INK_ROW_JOIN = 1.2
HEADER_INK_MIN_WIDTH = 1.0
HEADER_INK_PAD = 0.1
HEADER_INK_GAP = 0.5
# Diferencia mínima (niveles de gris) entre un píxel y la media de su entorno
# para contar como tinta.
HEADER_INK_CONTRAST = 25
# Texto del cuerpo sin bloque: grupos de tinta de al menos esta anchura (en
# alturas de línea) y con estas letras como mínimo. Las líneas de un mismo
# grupo se juntan si las separa menos de BODY_INK_ROW_JOIN alturas.
BODY_INK_MIN_WIDTH = 2.0
BODY_INK_MIN_LETTERS = 4
BODY_INK_ROW_JOIN = 0.6

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class LayoutBlock:
    """Bloque que detecta el modelo, con su clase y su orden de lectura."""

    label: str
    bbox: Box
    score: float
    order: int


@dataclass
class PageRegion:
    """Parte de la página: ``header``, ``column`` o ``footer``."""

    kind: str
    blocks: list[LayoutBlock] = field(default_factory=list)
    order: int = 0

    @property
    def bbox(self) -> Box:
        return (
            min(block.bbox[0] for block in self.blocks),
            min(block.bbox[1] for block in self.blocks),
            max(block.bbox[2] for block in self.blocks),
            max(block.bbox[3] for block in self.blocks),
        )


def _width(box: Box) -> float:
    return max(0.0, box[2] - box[0])


def _overlap(first: Box, second: Box) -> float:
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0]))


def _same_column(first: Box, second: Box) -> bool:
    narrow = max(1.0, min(_width(first), _width(second)))
    return _overlap(first, second) >= COLUMN_OVERLAP * narrow


def group_regions(blocks: Sequence[LayoutBlock]) -> list[PageRegion]:
    """Agrupa los bloques del modelo en cabecera, franjas de columnas y pie."""
    blocks = [block for block in blocks if block.score >= MIN_SCORE]
    if not blocks:
        return []
    special = HEADER_LABELS | FOOTER_LABELS | PAGE_NUMBER_LABELS
    body = [block for block in blocks if block.label not in special]
    body_top = min((block.bbox[1] for block in body), default=float("inf"))
    body_bottom = max((block.bbox[3] for block in body), default=float("-inf"))

    header, footer = [], []
    for block in blocks:
        if block.label in HEADER_LABELS:
            header.append(block)
        elif block.label in FOOTER_LABELS:
            footer.append(block)
        elif block.label in PAGE_NUMBER_LABELS:
            center = (block.bbox[1] + block.bbox[3]) / 2.0
            if center <= body_top:
                header.append(block)
            elif center >= body_bottom:
                footer.append(block)
            else:
                body.append(block)

    header, demoted = _top_band(header)
    body.extend(demoted)

    if header:
        body, lifted = _lift_into_header(body, max(block.bbox[3] for block in header))
        header.extend(lifted)

    regions: list[PageRegion] = []
    if header:
        regions.append(PageRegion("header", sorted(header, key=lambda b: (b.bbox[1], b.bbox[0]))))
    regions.extend(_body_regions(body))
    if footer:
        regions.append(PageRegion("footer", sorted(footer, key=lambda b: (b.bbox[1], b.bbox[0]))))
    for order, region in enumerate(regions, start=1):
        region.order = order
    return regions


def _top_band(header: Sequence[LayoutBlock]) -> tuple[list[LayoutBlock], list[LayoutBlock]]:
    """La cabecera es la franja continua de arriba; lo que queda separado, no.

    El modelo marca a veces como ``header`` el título del documento
    (``REGLAMENT``), que está bastante más abajo que el número de página. Se
    acepta el bloque más alto y los que lo siguen sin un hueco mayor que
    :data:`HEADER_ROW_GAP` alturas de línea; el resto vuelve al cuerpo.
    """
    if not header:
        return [], []
    ordered = sorted(header, key=lambda block: block.bbox[1])
    heights = sorted(block.bbox[3] - block.bbox[1] for block in ordered)
    line_height = max(1.0, heights[len(heights) // 2])
    accepted = [ordered[0]]
    bottom = ordered[0].bbox[3]
    demoted = []
    for block in ordered[1:]:
        if block.bbox[1] <= bottom + HEADER_ROW_GAP * line_height:
            accepted.append(block)
            bottom = max(bottom, block.bbox[3])
        else:
            demoted.append(block)
    return accepted, demoted


def _lift_into_header(
    body: Sequence[LayoutBlock], header_bottom: float
) -> tuple[list[LayoutBlock], list[LayoutBlock]]:
    """Bloques del cuerpo que en realidad van por hoja, con la cabecera.

    El modelo etiqueta a veces como título (``doc_title``) una línea de la
    cabecera, como ``Administració Local`` bajo el nombre del boletín. Por
    posición se reconoce: está debajo de la cabecera y termina antes de que
    empiece cualquiera de las otras columnas. Se repite por si hay varias.
    """
    remaining = list(body)
    lifted: list[LayoutBlock] = []
    while True:
        columns = _side_by_side(_columns_of(remaining))
        if len(columns) < 2:
            return remaining, lifted
        starts = [min(block.bbox[1] for block in column) for column in columns]
        moved = None
        for index, column in enumerate(columns):
            first = min(column, key=lambda block: block.bbox[1])
            others = min(start for position, start in enumerate(starts) if position != index)
            if first.bbox[1] >= header_bottom - HEADER_SLACK and first.bbox[3] <= others:
                moved = first
                break
        if moved is None:
            return remaining, lifted
        remaining.remove(moved)
        lifted.append(moved)


def _columns_of(blocks: Sequence[LayoutBlock]) -> list[list[LayoutBlock]]:
    """Columnas: grupos de bloques que se solapan en horizontal, de izquierda a derecha."""
    columns: list[list[LayoutBlock]] = []
    for block in sorted(blocks, key=lambda b: b.bbox[0]):
        for column in columns:
            if any(_same_column(block.bbox, other.bbox) for other in column):
                column.append(block)
                break
        else:
            columns.append([block])
    for column in columns:
        column.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return sorted(columns, key=lambda column: min(b.bbox[0] for b in column))


def _vertical_overlap(first: Box, second: Box) -> bool:
    shared = min(first[3], second[3]) - max(first[1], second[1])
    shorter = max(1.0, min(first[3] - first[1], second[3] - second[1]))
    return shared >= SIDE_BY_SIDE_OVERLAP * shorter


def _side_by_side(columns: list[list[LayoutBlock]]) -> list[list[LayoutBlock]]:
    """Solo son columnas los grupos que están uno al lado del otro.

    Un grupo de bloques que no comparte altura con ningún otro (un título
    centrado, un párrafo sangrado de una página a una columna) no es una
    columna: se une al grupo con el que más se solapa en horizontal, o al más
    cercano.
    """
    if len(columns) < 2:
        return columns
    parallel = [
        any(
            other is not column
            and any(_vertical_overlap(a.bbox, b.bbox) for a in column for b in other)
            for other in columns
        )
        for column in columns
    ]
    real = [column for column, is_real in zip(columns, parallel) if is_real]
    if len(real) < 2:
        merged = [block for column in columns for block in column]
        return [sorted(merged, key=lambda b: (b.bbox[1], b.bbox[0]))]
    for column, is_real in zip(columns, parallel):
        if is_real:
            continue
        box = (
            min(b.bbox[0] for b in column),
            0.0,
            max(b.bbox[2] for b in column),
            0.0,
        )
        min(real, key=partial(_column_distance, box)).extend(column)
    for column in real:
        column.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return sorted(real, key=lambda column: min(b.bbox[0] for b in column))


def _column_distance(
    box: tuple[float, float, float, float], target: Sequence[LayoutBlock]
) -> tuple[float, float]:
    target_box = (
        min(block.bbox[0] for block in target),
        0.0,
        max(block.bbox[2] for block in target),
        0.0,
    )
    center = (box[0] + box[2]) / 2.0
    target_center = (target_box[0] + target_box[2]) / 2.0
    return (-_overlap(box, target_box), abs(center - target_center))


def _body_regions(body: Sequence[LayoutBlock]) -> list[PageRegion]:
    """Franjas de arriba abajo, partidas por los bloques a todo el ancho."""
    if not body:
        return []
    left = min(block.bbox[0] for block in body)
    right = max(block.bbox[2] for block in body)
    span = max(1.0, right - left)
    narrow = [block for block in body if _width(block.bbox) < FULL_WIDTH_SHARE * span]
    columns = _side_by_side(_columns_of(narrow))
    if len(columns) < 2:
        # Una sola columna: los bloques sangrados o cortos no son columnas
        # aparte aunque no se solapen en horizontal con los largos.
        return [PageRegion("column", sorted(body, key=lambda b: (b.bbox[1], b.bbox[0])))]
    wide = []
    for block in body:
        if block in narrow:
            continue
        touched = sum(1 for column in columns if any(_overlap(block.bbox, b.bbox) > 0 for b in column))
        if len(columns) >= 2 and touched >= 2:
            wide.append(block)
        else:
            narrow.append(block)
    if not wide:
        return [PageRegion("column", column) for column in _side_by_side(_columns_of(narrow))]

    regions: list[PageRegion] = []
    cuts = sorted(wide, key=lambda b: b.bbox[1])
    top = float("-inf")
    for cut in [*cuts, None]:
        bottom = cut.bbox[1] if cut is not None else float("inf")
        band = [b for b in narrow if top <= (b.bbox[1] + b.bbox[3]) / 2.0 < bottom]
        regions.extend(PageRegion("column", column) for column in _side_by_side(_columns_of(band)))
        if cut is not None:
            # Un bloque que cruza las columnas es una columna a todo el ancho.
            regions.append(PageRegion("column", [cut]))
            top = cut.bbox[3]
    return regions


def _inside(point: tuple[float, float], box: Box, pad: float) -> bool:
    return box[0] - pad <= point[0] <= box[2] + pad and box[1] - pad <= point[1] <= box[3] + pad


def _line_height_of(gray, box: Box, cv2, np) -> float:
    """Altura de línea estimada con las letras de un bloque de texto."""
    x0, y0, x1, y1 = (int(value) for value in box)
    crop = gray[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
    if crop.size == 0:
        return 20.0
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    heights = [int(h) for h in stats[1:, cv2.CC_STAT_HEIGHT] if h >= 4]
    if not heights:
        return 20.0
    # Mediana de las letras ≈ altura de la x; una línea mide algo más del doble.
    return max(8.0, 2.0 * float(np.median(heights)))


def missing_header_ink(
    image, blocks: Sequence[LayoutBlock], regions: Sequence[PageRegion]
) -> list[LayoutBlock]:
    """Texto de la franja de cabecera que el modelo no ha detectado.

    El modelo se salta a veces partes de la cabecera: una fecha sobre la sombra
    del borde del escaneo (``28/2/1997``) o la sección bajo el boletín
    (``Administració Local``). Se buscan en la imagen componentes de tinta del
    tamaño de una letra que no estén dentro de ningún bloque, en la franja de
    la cabecera:

    * con varias columnas, desde arriba hasta donde empiezan las columnas;
    * con una sola columna, solo las filas de la cabecera (para no llevarse un
      título del cuerpo como ``ANUNCI``).

    Se descartan las manchas grandes (la sombra del borde) y las rayas. Los
    componentes cercanos se agrupan en cajas, que se devuelven como bloques
    ``header``.

    Si el modelo no ha detectado ninguna cabecera, se busca la tinta sin caja
    que hay encima del primer bloque del cuerpo (un membrete como ``Àrea
    d'Hisenda / Inspecció de Tributs``). La tinta que toca el borde superior de
    la imagen no cuenta: es la línea cortada de la página anterior.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:  # pragma: no cover - opencv es dependencia del proyecto
        return []
    gray_page = np.asarray(image.convert("L"))
    band = _header_band(gray_page, regions, cv2, np)
    if band is None:
        return []
    band_bottom, line_height, header_rows = band
    ink = _local_ink(gray_page[:band_bottom], line_height, cv2)
    # La tinta que toca el borde superior es la línea cortada de la página anterior.
    keep, _ = _uncovered_letters(ink, blocks, line_height, cv2, np, lambda x, y, w, h: y > 1)
    if not keep.any():
        return []
    return _header_boxes(keep, header_rows, line_height, cv2, np)


def _header_band(gray_page, regions: Sequence[PageRegion], cv2, np):
    """``(fondo de la franja, altura de línea, bloques de la cabecera)`` o ``None`` si no hay franja."""
    header = next((region for region in regions if region.kind == "header"), None)
    columns = [region for region in regions if region.kind == "column"]
    if header is not None:
        line_height = max(8.0, float(np.median([block.bbox[3] - block.bbox[1] for block in header.blocks])))
        header_bottom = header.bbox[3]
        if len(columns) >= 2:
            band_bottom = min(region.bbox[1] for region in columns) - HEADER_INK_GAP * line_height
        else:
            band_bottom = header_bottom + HEADER_INK_GAP * line_height
        band_bottom = int(max(header_bottom, band_bottom))
        header_rows = list(header.blocks)
    else:
        if not columns:
            return None
        first = min((block for region in columns for block in region.blocks), key=lambda b: b.bbox[1])
        line_height = _line_height_of(gray_page, first.bbox, cv2, np)
        band_bottom = int(first.bbox[1] - HEADER_INK_GAP * line_height)
        header_rows = []
    if band_bottom <= 0:
        return None
    return band_bottom, line_height, header_rows


def _local_ink(gray, line_height: float, cv2):
    """Tinta con umbral local.

    En una fotocopia con el fondo gris, Otsu global convierte todo el fondo en
    tinta y las letras se pierden en una mancha enorme.
    """
    window = max(15, int(2 * line_height) | 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, HEADER_INK_CONTRAST
    )


def _uncovered_letters(ink, blocks: Sequence[LayoutBlock], line_height: float, cv2, np, accept):
    """Máscara y centros de los componentes del tamaño de una letra que no cubre ningún bloque.

    Se descartan las sombras y manchas grandes, el polvo y las rayas
    horizontales; ``accept(x, y, w, h)`` añade el criterio propio de quien llama.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    covered = [block.bbox for block in blocks if block.score >= MIN_SCORE]
    pad = HEADER_INK_PAD * line_height
    # Qué componentes se quedan; la máscara se pinta al final de una sola pasada
    # (``lut[labels]``): pintar cada letra con ``labels == index`` recorría la página
    # entera por letra y costaba ~3 s por página.
    lut = np.zeros(count, dtype=np.uint8)
    centers = []
    for index in range(1, count):
        x, y, w, h, _ = (int(value) for value in stats[index])
        if h > HEADER_INK_MAX_HEIGHT * line_height or h < HEADER_INK_MIN_HEIGHT * line_height:
            continue  # sombra, mancha grande o polvo
        if w > HEADER_INK_MAX_ASPECT * h and h <= INK_RULE_MAX_HEIGHT * line_height:
            continue  # raya horizontal fina
        if not accept(x, y, w, h):
            continue
        center = (x + w / 2.0, y + h / 2.0)
        if any(_inside(center, box, pad) for box in covered):
            continue
        lut[index] = 255
        centers.append(center)
    return lut[labels], centers


def _header_boxes(keep, header_rows: Sequence[LayoutBlock], line_height: float, cv2, np) -> list[LayoutBlock]:
    """Las letras de una misma palabra o frase, juntas en una caja ``header``."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(3, int(HEADER_INK_ROW_JOIN * line_height)), max(1, int(0.2 * line_height)))
    )
    joined = cv2.dilate(keep, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    # Filas de la cabecera ya detectada: si un grupo es más alto que una línea
    # (letras pegadas a la sombra del borde), se queda solo la tinta de esas filas.
    pad = HEADER_INK_PAD * line_height
    rows = np.zeros(keep.shape[0], dtype=bool)
    for block in header_rows:
        top = max(0, int(block.bbox[1] - pad))
        rows[top : max(top, int(block.bbox[3] + pad))] = True
    found = []
    for index in range(1, count):
        x, y, w, h, _ = (int(value) for value in stats[index])
        box = keep[y : y + h, x : x + w]
        ys, xs = np.nonzero(box)
        if xs.size and (ys.max() - ys.min() + 1) > HEADER_INK_MAX_HEIGHT * line_height:
            inside = rows[y + ys]
            ys, xs = ys[inside], xs[inside]
        if xs.size == 0:
            continue
        x0, x1 = x + int(xs.min()), x + int(xs.max()) + 1
        y0, y1 = y + int(ys.min()), y + int(ys.max()) + 1
        if (x1 - x0) < HEADER_INK_MIN_WIDTH * line_height:
            continue  # motas sueltas
        if (y1 - y0) > HEADER_INK_MAX_HEIGHT * line_height:
            continue  # grano del fondo o sombra del borde: más alto que una línea
        found.append(LayoutBlock("header", (float(x0), float(y0), float(x1), float(y1)), 1.0, 0))
    return found


def missing_body_ink(
    image, blocks: Sequence[LayoutBlock], regions: Sequence[PageRegion]
) -> list[LayoutBlock]:
    """Texto del cuerpo que el modelo no ha cubierto con ningún bloque.

    El modelo se salta a veces títulos de una columna (``ORDENANÇA DE NETEJA``,
    ``TÍTOL I``, ``ARTICLE 1r.``): al leer por regiones, ese texto se perdería.
    Entre la cabecera y el pie se buscan letras que no están dentro de ningún
    bloque, se juntan en líneas y en grupos de líneas, y cada grupo que cae en
    una sola columna se devuelve como bloque ``text``. Se descartan las motas,
    la sombra del borde y las rayas, con los mismos criterios que
    :func:`missing_header_ink`.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:  # pragma: no cover - opencv es dependencia del proyecto
        return []
    columns = [region for region in regions if region.kind == "column"]
    if not columns:
        return []
    gray = np.asarray(image.convert("L"))
    largest = max(
        (block for region in columns for block in region.blocks),
        key=lambda b: _width(b.bbox) * (b.bbox[3] - b.bbox[1]),
    )
    line_height = _line_height_of(gray, largest.bbox, cv2, np)
    top = max((region.bbox[3] for region in regions if region.kind == "header"), default=0.0)
    bottom = min((region.bbox[1] for region in regions if region.kind == "footer"), default=float(gray.shape[0]))
    top, bottom = int(top), int(min(bottom, gray.shape[0]))
    if bottom - top < line_height:
        return []
    ink = _local_ink(gray, line_height, cv2)
    ink[:top] = 0
    ink[bottom:] = 0
    keep, letters = _uncovered_letters(ink, blocks, line_height, cv2, np, lambda x, y, w, h: True)
    if len(letters) < BODY_INK_MIN_LETTERS:
        return []
    return _body_boxes(keep, letters, columns, line_height, cv2, np)


def _body_boxes(keep, letters, columns: Sequence[PageRegion], line_height: float, cv2, np) -> list[LayoutBlock]:
    """Grupos de líneas de letras sueltas que caen en una sola columna, como bloques ``text``."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(3, int(HEADER_INK_JOIN * line_height)), max(1, int(BODY_INK_ROW_JOIN * line_height))),
    )
    joined = cv2.dilate(keep, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h, _ = (int(value) for value in stats[index])
        ys, xs = np.nonzero(keep[y : y + h, x : x + w])
        if xs.size == 0:
            continue
        box = (float(x + xs.min()), float(y + ys.min()), float(x + xs.max() + 1), float(y + ys.max() + 1))
        if _width(box) < BODY_INK_MIN_WIDTH * line_height:
            continue
        inside = sum(1 for cx, cy in letters if _inside((cx, cy), box, 0.0))
        if inside < BODY_INK_MIN_LETTERS:
            continue
        touched = {
            index
            for index, region in enumerate(columns)
            if _overlap(box, region.bbox) > 0
            and min(box[3], region.bbox[3]) > max(box[1], region.bbox[1])
        }
        if len(columns) > 1 and len(touched) > 1:
            continue  # cruzaría columnas a la misma altura: no se sabe a cuál pertenece
        found.append(LayoutBlock("text", box, 1.0, 0))
    return found


# Holgura alrededor de la caja del detector (ajusta a la tinta) y margen blanco
# que se añade al recorte: el texto pegado al borde se lee peor.
CROP_PAD = 4
WHITE_MARGIN = 24
KIND_ORDER = {"header": 0, "column": 1, "footer": 2}
# Grupo (``Line.group``) de las partes que no son una columna: cabecera, pie y
# bloques que cruzan varias columnas. Es el mismo convenio que usa ``lexforge``
# para las líneas a todo el ancho.
FULL_WIDTH_GROUP = -1


def reading_order(regions: Sequence[PageRegion]) -> list[PageRegion]:
    """Cabecera, columnas en el orden del detector (franja a franja) y pie."""
    return sorted(regions, key=lambda region: (KIND_ORDER.get(region.kind, 1), region.order))


def crop_region(image, region: PageRegion):
    """Recorte de la región con holgura y margen blanco, y su origen en la página.

    Devuelve ``(recorte, (x, y))``: ``(x, y)`` es el píxel de la página que cae
    en la esquina superior izquierda del recorte (negativo si el margen blanco
    sobresale), para devolver las cajas a coordenadas de página.
    """
    from PIL import ImageOps

    x0, y0, x1, y1 = region.bbox
    left = max(0, int(x0) - CROP_PAD)
    top = max(0, int(y0) - CROP_PAD)
    right = min(image.width, int(x1 + 0.999) + CROP_PAD)
    bottom = min(image.height, int(y1 + 0.999) + CROP_PAD)
    piece = ImageOps.expand(image.crop((left, top, right, bottom)), border=WHITE_MARGIN, fill=255)
    return piece, (left - WHITE_MARGIN, top - WHITE_MARGIN)


def column_groups(regions: Sequence[PageRegion]) -> list[int]:
    """Grupo de cada región: columna de izquierda a derecha, o ancho completo.

    Cabecera, pie y las partes que cruzan dos columnas o más valen
    :data:`FULL_WIDTH_GROUP`. Las columnas que comparten posición horizontal
    (la misma columna en franjas distintas) comparten grupo.
    """
    boxes = [region.bbox for region in regions]
    groups = [FULL_WIDTH_GROUP] * len(regions)
    body = [index for index, region in enumerate(regions) if region.kind == "column"]

    def spans(index: int) -> bool:
        touched: list[Box] = []
        for other in body:
            if other == index or _overlap(boxes[index], boxes[other]) <= 0:
                continue
            if _same_column(boxes[index], boxes[other]) and _width(boxes[other]) >= _width(boxes[index]):
                continue
            if all(_overlap(boxes[other], seen) <= 0 for seen in touched):
                touched.append(boxes[other])
        return len(touched) >= 2

    narrow = [index for index in body if not spans(index)]
    clusters: list[list[int]] = []
    for index in sorted(narrow, key=lambda i: boxes[i][0]):
        for cluster in clusters:
            if any(_same_column(boxes[index], boxes[other]) for other in cluster):
                cluster.append(index)
                break
        else:
            clusters.append([index])
    clusters.sort(key=lambda cluster: min(boxes[i][0] for i in cluster))
    for number, cluster in enumerate(clusters):
        for index in cluster:
            groups[index] = number
    return groups


class LayoutModelError(RuntimeError):
    """PP-DocLayoutV3 no se pudo cargar (modelo sin descargar, ``transformers`` antiguo…)."""


def torch_device(requested: str) -> str:
    """Dispositivo de PyTorch para ``LEXFORGE_DEVICE``: ``auto`` es CUDA si PyTorch la ve.

    ``gpu`` y ``gpu:N`` (los nombres de Paddle) son ``cuda`` y ``cuda:N``.
    """
    if requested.startswith("gpu"):
        requested = "cuda" + requested[3:]
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class PageRegionDetector:
    """Detecta las partes de una página con PP-DocLayoutV3.

    El modelo se carga la primera vez que hay que inferir: con la caché caliente
    no se carga nunca (en CPU tarda ~50 s). Si no se puede cargar, el error se
    recuerda y cada llamada lo vuelve a lanzar sin reintentar.
    """

    def __init__(self, name: str = MODEL, device: str = "auto") -> None:
        self._name = name
        self._device = device
        self._loaded: tuple[Any, Any, str] | None = None
        self._error: LayoutModelError | None = None
        self._lock = threading.Lock()

    def blocks(self, image) -> list[LayoutBlock]:
        """Bloques del modelo en píxeles de ``image``, en su orden de lectura.

        La salida del modelo se guarda en la caché (``ocr.internal.cache``) por imagen
        y modelo; agruparla en partes (``regions``) se calcula siempre.
        """
        rgb = image.convert("RGB")
        found = cached("regions", image_key(rgb, "regions", self._name), lambda: self._infer(rgb))
        return [LayoutBlock(b["label"], tuple(b["bbox"]), b["score"], b["order"]) for b in found]

    def _load(self) -> tuple[Any, Any, str]:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._loaded is None:
                try:
                    from transformers import (
                        AutoImageProcessor,
                        AutoModelForObjectDetection,
                    )

                    device = torch_device(self._device)
                    model = AutoModelForObjectDetection.from_pretrained(self._name).to(device)
                    model.eval()
                    self._loaded = (model, AutoImageProcessor.from_pretrained(self._name), device)
                except Exception as exc:
                    self._error = LayoutModelError(f"PP-DocLayoutV3 no se pudo cargar: {exc}")
                    raise self._error from exc
            return self._loaded

    def _infer(self, rgb) -> list[dict[str, Any]]:
        import torch

        model, processor, device = self._load()
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_object_detection(
            outputs, target_sizes=[rgb.size[::-1]]
        )[0]
        labels = model.config.id2label
        width, height = rgb.size
        found = []
        for order, (score, label, box) in enumerate(
            zip(result["scores"].tolist(), result["labels"].tolist(), result["boxes"].tolist()), start=1
        ):
            x0, y0, x1, y1 = (float(value) for value in box)
            found.append({
                "label": str(labels[int(label)]),
                "bbox": [max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)],
                "score": float(score),
                "order": order,
            })
        return found

    def regions(self, image) -> list[PageRegion]:
        blocks = self.blocks(image)
        regions = group_regions(blocks)
        missing = missing_header_ink(image, blocks, regions)
        if missing:
            blocks = [*blocks, *missing]
            regions = group_regions(blocks)
        body = missing_body_ink(image, blocks, regions)
        if body:
            regions = group_regions([*blocks, *body])
        return regions


def transformers_installed() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


_DETECTORS: dict[str, PageRegionDetector | None] = {}


def load_detector() -> tuple[PageRegionDetector | None, str]:
    """Detector compartido y, si no se puede usar, el motivo.

    Solo comprueba que ``transformers`` y ``torch`` están instalados: el modelo se
    carga en la primera inferencia (``LayoutModelError`` si falla).
    """
    if MODEL not in _DETECTORS:
        _DETECTORS[MODEL] = (
            PageRegionDetector(MODEL, OcrSettings.from_env().device) if transformers_installed() else None
        )
    detector = _DETECTORS[MODEL]
    return detector, "" if detector is not None else "Falta 'transformers>=5' y 'torch' (requirements-neural.txt)"
