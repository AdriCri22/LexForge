"""Huecos verticales entre líneas: cuántas líneas en blanco hay entre dos líneas.

Complementa a :mod:`ocr.internal.layout` sin tocarlo. ``ParagraphSegmenter``
decide dónde empieza un párrafo (sangría, viñeta, línea corta). Este módulo
decide cuántas líneas en blanco lo preceden, midiendo la imagen.

Criterio:

1. **Renglones de la imagen.** Las letras (componentes conexos del tamaño de la
   altura de x) se agrupan por altura en renglones. La posición de cada renglón
   es su línea base (la mediana del borde inferior de sus letras). Contar
   letras, y no densidad de tinta, hace que una línea corta (``mobiliari.``)
   cuente igual que una larga. Medir la imagen, y no las cajas del OCR, hace
   que una línea que el OCR perdió o juntó con otra no parezca un hueco.
2. **Distancias.** La distancia entre las líneas base de renglones seguidos.
3. **Grupos por parecido.** Se estima la densidad de las distancias y se corta
   en sus valles (``group_gaps``); dos grupos seguidos cuyas medianas difieren
   menos de ``SIMILAR_GROUPS`` se funden. El interlineado normal es el grupo
   más pequeño que se repite (al menos ``BASE_MIN_SHARE`` del grupo más
   poblado). Ese grupo y los menores (cajas que se pisan, ruido) no son hueco.
   Cada grupo mayor es un hueco, con tantas líneas en blanco como
   interlineados extra caben en su mediana (redondeando, mínimo 1).

La imagen es aquella en cuyas coordenadas están las cajas del OCR (la página,
con ``OcrEngine.read_regions``). Solo se mira la parte que cubren las líneas de
cada columna.

Cada línea del OCR toma el nivel de la distancia entre su primer renglón y el
renglón anterior de la imagen. Si una caja del OCR abarca dos renglones, cuenta
el de arriba. Sin imagen, los renglones son las propias líneas del OCR (el
centro de cada caja), con el mismo agrupamiento.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ocr.internal import preprocess as _pre
from ocr.internal.layout import Paragraph, ParagraphSegmenter, columns, join_lines
from ocr.internal.models import Line
from ocr.internal.textutils import median

# Agrupamiento por densidad. Las distancias se pasan a interlineados
# (``scale``) y se suaviza su histograma con un núcleo gaussiano de esta anchura,
# que es la dispersión típica de la medida (±1 o 2 píxeles en un interlineado de
# 30).
DENSITY_BANDWIDTH = 0.03
DENSITY_STEP = 0.005
# Dos picos son grupos distintos si entre ellos la densidad baja de esta
# fracción del pico más bajo de los dos.
VALLEY_RATIO = 0.5
# Dos grupos seguidos son el mismo si la mediana del mayor no supera a la del
# menor en más de esta fracción.
SIMILAR_GROUPS = 0.15
# El interlineado normal es el grupo más pequeño con al menos esta fracción de
# las distancias del grupo más poblado (y al menos ``BASE_MIN_COUNT``).
BASE_MIN_SHARE = 0.2
BASE_MIN_COUNT = 2
# Una distancia es hueco si supera al interlineado normal en más de
# ``NOISE_SIGMAS`` veces el ruido de la medida (``MAD_TO_SIGMA`` por la
# desviación absoluta mediana del grupo normal, y nunca menos de
# ``NOISE_FLOOR`` del interlineado) y en al menos ``MIN_BLANK_STEP`` del
# interlineado.
NOISE_SIGMAS = 3.0
MAD_TO_SIGMA = 1.4826
NOISE_FLOOR = 0.02
# Medido en las páginas de validación: el aire extra tras un título sin línea en
# blanco llega a 1,12 interlineados (página 05) y el espacio de párrafo más
# pequeño que se ve como hueco es 1,14 (página 10).
MIN_BLANK_STEP = 0.13
# Letras: componentes con altura entre estas fracciones de la altura de x. Los
# más bajos son tildes, puntos y comas; los más altos, sellos, rayas o letras
# pegadas de dos renglones.
GLYPH_MIN_HEIGHT = 0.6
GLYPH_MAX_HEIGHT = 2.6
# Dos letras son del mismo renglón si sus centros distan menos que esto, en
# alturas de x.
ROW_SPLIT = 0.6
# La altura de x válida, en fracciones de la altura mediana de las cajas del OCR
# (que incluyen ascendentes y descendentes), y la que se usa si la estimación
# sobre la imagen cae fuera.
X_HEIGHT_MIN_SHARE = 0.25
X_HEIGHT_MAX_SHARE = 0.8
X_HEIGHT_FALLBACK = 0.5
# Para ese contraste solo cuentan las líneas que ocupan al menos esta fracción
# del ancho de la columna.
TEXT_LINE_MIN_WIDTH = 0.25
# Un renglón necesita que sus letras sumen al menos este ancho, en alturas de x
# (descarta motas sueltas). Se mide el ancho y no el número de letras porque en
# un escaneo con tinta corrida una palabra entera es un solo componente.
ROW_MIN_WIDTH = 1.5
# Las letras de un renglón miden al menos una altura de x; la mediana de sus
# alturas no baja de esta fracción. Descarta trazos sueltos que pasan el filtro
# de letra por poco, como la barra de una marca de registro (``+``) o una raya.
ROW_MIN_HEIGHT = 0.8
# Una línea del OCR contiene un renglón si su línea base cae dentro de la caja,
# con esta holgura en alturas de x por abajo. El OCR a veces corta la caja por
# encima de la línea base; la base del renglón siguiente queda a unas dos
# alturas de x, así que una holgura de una no la alcanza.
ROW_IN_LINE_SLACK = 1.0
# Dos líneas del OCR están en el mismo renglón si sus centros distan menos que
# esta fracción de la altura de la más baja; se ordenan de izquierda a derecha.
SAME_ROW_OVERLAP = 0.5
# Posición aproximada de la línea base de una caja OCR sin renglón detectado,
# como fracción de su altura medida desde el borde inferior.
ROW_FROM_BOX_BASELINE = 0.2


@dataclass
class SpacedParagraph(Paragraph):
    """Párrafo con el número de líneas en blanco que lo preceden.

    ``gaps`` tiene, por cada línea de ``lines``, la distancia medida con el
    renglón anterior en interlineados normales (1,0 es el interlineado normal;
    0 si no se midió, como en la primera línea de la columna). ``row_blanks``
    tiene, por línea, las líneas en blanco delante de su renglón: si dos líneas
    del OCR comparten renglón, las dos llevan el hueco, aunque solo la primera
    lo ponga delante del párrafo.
    """

    blank_lines: int = 0
    gaps: list[float] = field(default_factory=list)
    row_blanks: list[int] = field(default_factory=list)


def _scale(values: Sequence[float]) -> float:
    """Escala aproximada del interlineado: la mediana de la mitad baja."""
    ordered = sorted(values)
    return median(ordered[: max(1, (len(ordered) + 1) // 2)]) or 1.0


def group_gaps(values: Sequence[float]) -> list[list[float]]:
    """Distancias agrupadas por parecido, de menor a mayor.

    Se estima la densidad de las distancias (en interlineados aproximados) y se
    corta en cada valle que baja de ``VALLEY_RATIO`` del pico más bajo que lo
    rodea. Así los grupos salen de los datos: no hay una tolerancia fija que
    parta el interlineado normal en dos ni que junte dos grupos cercanos.
    """
    ordered = sorted(values)
    if len(ordered) < 2:
        return [ordered] if ordered else []
    scale = _scale(ordered)
    ratios = [value / scale for value in ordered]
    low, high = ratios[0] - 3 * DENSITY_BANDWIDTH, ratios[-1] + 3 * DENSITY_BANDWIDTH
    steps = int((high - low) / DENSITY_STEP) + 1
    grid = [low + index * DENSITY_STEP for index in range(steps)]
    width = 2.0 * DENSITY_BANDWIDTH**2
    density = [sum(math.exp(-((point - ratio) ** 2) / width) for ratio in ratios) for point in grid]
    # Mínimos locales de la densidad.
    minima = [
        index
        for index in range(1, steps - 1)
        if density[index] <= density[index - 1] and density[index] < density[index + 1]
    ]
    # Un mínimo corta si queda por debajo de ``VALLEY_RATIO`` de los picos que lo
    # rodean: a la izquierda, desde el último corte; a la derecha, hasta el
    # siguiente mínimo.
    cuts: list[float] = []
    start = 0
    for position, index in enumerate(minima):
        end = minima[position + 1] if position + 1 < len(minima) else steps - 1
        left_peak = max(density[start:index + 1])
        right_peak = max(density[index:end + 1])
        if density[index] < VALLEY_RATIO * min(left_peak, right_peak):
            cuts.append(grid[index])
            start = index
    groups: list[list[float]] = [[]]
    position = 0
    for value, ratio in zip(ordered, ratios):
        while position < len(cuts) and ratio > cuts[position]:
            position += 1
            groups.append([])
        groups[-1].append(value)
    # La densidad separa picos por diferencia absoluta; para distancias grandes
    # eso parte grupos que a la vista son el mismo (2,0 y 2,3 interlineados).
    merged: list[list[float]] = []
    for group in (group for group in groups if group):
        if merged and median(group) <= median(merged[-1]) * (1.0 + SIMILAR_GROUPS):
            merged[-1].extend(group)
        else:
            merged.append(group)
    return merged


def gap_levels(values: Sequence[float]) -> tuple[float, list[tuple[float, int]]]:
    """Interlineado normal y, por grupo, ``(valor máximo del grupo, nivel)``.

    El nivel es el número de líneas en blanco que representa el grupo. Los
    grupos deciden si hay hueco: el del interlineado normal y los menores son 0.
    Cuántas líneas en blanco hay sale del tamaño del grupo, como los
    interlineados extra que caben en su mediana (redondeando), con un mínimo de
    1: un espacio de párrafo de 1,25 interlineados es 1, una línea en blanco
    mecanografiada (2,0) es 1, dos (3,0) son 2. Usar el orden del grupo haría
    depender la cuenta de cuántos tamaños distintos tiene la página.
    """
    groups = group_gaps([value for value in values if value > 0])
    if not groups:
        return 0.0, []
    largest = max(len(group) for group in groups)
    needed = max(BASE_MIN_COUNT, BASE_MIN_SHARE * largest)
    base_index = next(
        (index for index, group in enumerate(groups) if len(group) >= needed),
        max(range(len(groups)), key=lambda index: len(groups[index])),
    )
    base_group = groups[base_index]
    base = median(base_group) or base_group[0]
    # Ruido de la medida: la desviación robusta del grupo normal. Un valor es
    # hueco si se aparta del interlineado más que ese ruido, no si cae en otro
    # pico de la densidad: un grupo de párrafo con pocos casos queda tapado por
    # la cola de un grupo normal con muchos.
    spread = median([abs(value - base) for value in base_group]) or 0.0
    noise = max(MAD_TO_SIGMA * spread, NOISE_FLOOR * base)
    threshold = base + max(NOISE_SIGMAS * noise, MIN_BLANK_STEP * base)
    above = [value for group in groups for value in group if value > threshold]
    levels: list[tuple[float, int]] = [(threshold, 0)]
    for group in _similar(above):
        levels.append((group[-1], max(1, math.floor(median(group) / base - 0.5))))
    return base, levels


def _similar(values: Sequence[float]) -> list[list[float]]:
    """Valores ordenados agrupados: cada uno con el anterior si no lo supera en ``SIMILAR_GROUPS``."""
    groups: list[list[float]] = []
    for value in sorted(values):
        if groups and value <= groups[-1][-1] * (1.0 + SIMILAR_GROUPS):
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


def level_of(value: float, levels: Sequence[tuple[float, int]]) -> int:
    """Nivel del grupo al que pertenece ``value`` (calculado con ``gap_levels``)."""
    for top, level in levels:
        if value <= top:
            return level
    return levels[-1][1] if levels else 0


def image_rows(gray, x_height: int, box: tuple[float, float, float, float]) -> list[float]:
    """Líneas base (en píxeles de ``gray``) de los renglones de texto dentro de ``box``."""
    np, cv2 = _pre.np, _pre.cv2
    left, top = max(0, int(box[0])), max(0, int(box[1]))
    right, bottom = min(gray.shape[1], int(box[2] + 0.999)), min(gray.shape[0], int(box[3] + 0.999))
    if right - left < 2 or bottom - top < 2 or x_height <= 0:
        return []
    ink = _pre._ink_mask(gray[top:bottom, left:right])
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    tops = stats[1:, cv2.CC_STAT_TOP].astype(float)
    heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(float)
    keep = (heights >= GLYPH_MIN_HEIGHT * x_height) & (heights <= GLYPH_MAX_HEIGHT * x_height)
    widths = stats[1:, cv2.CC_STAT_WIDTH].astype(float)[keep]
    sizes = heights[keep]
    centers = tops[keep] + sizes / 2.0
    bottoms = tops[keep] + sizes
    order = np.argsort(centers, kind="stable")
    # Por renglón: bordes inferiores, alturas y ancho total de sus letras.
    rows: list[tuple[list[float], list[float], float]] = []
    last = None
    for index in order:
        center = float(centers[index])
        if last is None or center - last > ROW_SPLIT * x_height:
            rows.append(([], [], 0.0))
        row_bottoms, row_heights, width = rows[-1]
        row_bottoms.append(float(bottoms[index]))
        row_heights.append(float(sizes[index]))
        rows[-1] = (row_bottoms, row_heights, width + float(widths[index]))
        last = center
    return [
        top + median(row_bottoms)
        for row_bottoms, row_heights, width in rows
        if width >= ROW_MIN_WIDTH * x_height and median(row_heights) >= ROW_MIN_HEIGHT * x_height
    ]


def _x_height(
    estimate: int, column: Sequence[Line], boxes: dict[int, tuple[float, float, float, float]]
) -> int:
    """Altura de x de la imagen, contrastada con la altura de las líneas del OCR.

    ``estimate`` es la de ``preprocess.estimate_x_height`` sobre la página y
    ``boxes`` las cajas de ``column`` en píxeles. En un escaneo con motas, el
    histograma de componentes puede quedarse con las motas (3 o 4 píxeles). Si
    la estimación no cae entre
    ``X_HEIGHT_MIN_SHARE`` y ``X_HEIGHT_MAX_SHARE`` de la altura mediana de
    línea, se usa ``X_HEIGHT_FALLBACK`` de esa altura.
    """
    # Solo líneas de texto: en un escaneo sucio el OCR devuelve también cajas
    # diminutas (motas leídas como «E»), que bajarían la mediana.
    pixels = [boxes[id(line)] for line in column]
    left = min(box[0] for box in pixels)
    right = max(box[2] for box in pixels)
    wide = [
        box[3] - box[1]
        for box in pixels
        if box[2] - box[0] >= TEXT_LINE_MIN_WIDTH * (right - left)
    ]
    line_height = median(wide or [box[3] - box[1] for box in pixels]) or 0.0
    if line_height <= 0:
        return estimate
    if X_HEIGHT_MIN_SHARE * line_height <= estimate <= X_HEIGHT_MAX_SHARE * line_height:
        return estimate
    return max(1, round(X_HEIGHT_FALLBACK * line_height))


def _line_rows(
    column: Sequence[Line], boxes: dict[int, tuple[float, float, float, float]],
    rows: Sequence[float], slack: float,
) -> dict[int, int]:
    """Índice del primer renglón de cada línea del OCR (por ``id``); ``boxes`` en píxeles."""
    result: dict[int, int] = {}
    for line in column:
        top, bottom = boxes[id(line)][1], boxes[id(line)][3]
        inside = [
            index
            for index, row in enumerate(rows)
            if top <= row <= bottom + slack
        ]
        if inside:
            result[id(line)] = inside[0]
    return result


@dataclass(frozen=True)
class LineGap:
    """Hueco delante del renglón de una línea del OCR.

    ``blank_lines`` y ``ratio`` (distancia con el renglón anterior en
    interlineados normales; 0 si no se midió) son del renglón: las líneas del
    OCR que lo comparten llevan los mismos. ``new_row`` es falso en esas líneas
    que siguen a otra del mismo renglón.
    """

    blank_lines: int = 0
    ratio: float = 0.0
    new_row: bool = True


class PageImage:
    """Imagen de la página preparada una vez para medir todas sus columnas.

    ``scale`` y ``scale_y`` son las unidades de las cajas del OCR por píxel de
    ``image`` (los ``scale`` de ``read_regions``): una caja ``(x0, y0, x1, y1)``
    está en el píxel ``(x0 / scale, y0 / scale_y, …)``. Con 1,0, las cajas ya
    están en píxeles.
    """

    def __init__(self, image, scale: float = 1.0, scale_y: float | None = None) -> None:
        self.gray = _pre._to_array(image)
        self.estimate = _pre.estimate_x_height(self.gray)
        self.scale = scale or 1.0
        self.scale_y = (scale_y if scale_y is not None else scale) or 1.0

    def box(self, line: Line) -> tuple[float, float, float, float]:
        """Caja de la línea en píxeles de la imagen."""
        x0, y0, x1, y1 = line.bbox
        return (x0 / self.scale, y0 / self.scale_y, x1 / self.scale, y1 / self.scale_y)


def _page_image(image, scale: float = 1.0, scale_y: float | None = None) -> PageImage | None:
    if image is None or not _pre.available():
        return None
    if isinstance(image, PageImage):
        return image
    return PageImage(image, scale, scale_y)


def blank_lines(column: Sequence[Line], image=None) -> dict[int, int]:
    """Líneas en blanco delante de cada línea de la columna (por ``id``).

    La primera línea de la columna no lleva ninguna.
    """
    return {key: gap.blank_lines for key, gap in line_gaps(column, image).items()}


def line_gaps(column: Sequence[Line], image=None) -> dict[int, LineGap]:
    """Hueco delante de cada línea de la columna (por ``id``), salvo la primera.

    ``column`` debe estar en orden de lectura (:func:`reading_order`). ``image``
    es una :class:`PageImage` o una imagen con las cajas en sus píxeles. Una
    línea sin renglón propio en la imagen lleva ``LineGap()`` (sin medir).
    """
    if not column:
        return {}
    rows: list[float] = []
    x_height = 0
    page = _page_image(image)
    boxes = {id(line): page.box(line) if page else line.bbox for line in column}
    if page is not None:
        x_height = _x_height(page.estimate, column, boxes)
        box = (
            min(boxes[id(line)][0] for line in column),
            min(boxes[id(line)][1] for line in column),
            max(boxes[id(line)][2] for line in column),
            max(boxes[id(line)][3] for line in column),
        )
        rows = image_rows(page.gray, x_height, box)
    mapped = _line_rows(column, boxes, rows, ROW_IN_LINE_SLACK * x_height) if rows else {}
    if len(rows) >= 2 and len(mapped) >= len(column) // 2:
        positions = {
            id(line): (
                rows[mapped[id(line)]]
                if id(line) in mapped
                else boxes[id(line)][3]
                - ROW_FROM_BOX_BASELINE * (boxes[id(line)][3] - boxes[id(line)][1])
            )
            for line in column
        }
        distances = [after - before for before, after in zip(rows, rows[1:])]
        base, levels = gap_levels(distances)
        result: dict[int, LineGap] = {}
        for previous, line in zip(column, column[1:]):
            index = mapped.get(id(line))
            if index is None:
                result[id(line)] = LineGap()
            elif index == mapped.get(id(previous)):
                # Mismo renglón que la anterior (una mota a la izquierda, dos trozos).
                shared = result.get(id(previous), LineGap())
                result[id(line)] = LineGap(shared.blank_lines, shared.ratio, new_row=False)
            elif index == 0:
                result[id(line)] = LineGap()
            else:
                if mapped.get(id(previous)) is None:
                    value = max(0.0, positions[id(line)] - positions[id(previous)])
                else:
                    value = distances[index - 1]
                result[id(line)] = LineGap(level_of(value, levels), value / base if base else 0.0)
        return result
    # Sin imagen: los renglones son las líneas del OCR.
    centers = [(line.bbox[1] + line.bbox[3]) / 2.0 for line in column]
    distances = [after - before for before, after in zip(centers, centers[1:])]
    base, levels = gap_levels(distances)
    return {
        id(line): LineGap(level_of(value, levels), value / base if base else 0.0)
        for line, value in zip(column[1:], distances)
    }


def reading_order(column: Sequence[Line]) -> list[Line]:
    """Líneas de arriba abajo y, dentro de un mismo renglón, de izquierda a derecha.

    ``columns`` ordena solo por el borde superior; dos trozos del mismo renglón
    (``P. 1-6-92`` y ``A-92/12593-15a``) pueden salir al revés de la lectura.
    """
    ordered = sorted(column, key=lambda line: line.bbox[1])
    rows: list[list[Line]] = []
    for line in ordered:
        if rows:
            last = rows[-1][-1]
            height = min(last.bbox[3] - last.bbox[1], line.bbox[3] - line.bbox[1])
            centers = abs((last.bbox[1] + last.bbox[3]) - (line.bbox[1] + line.bbox[3])) / 2.0
            if centers < SAME_ROW_OVERLAP * max(1.0, height):
                rows[-1].append(line)
                continue
        rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda line: line.bbox[0])]


class SpacingSegmenter(ParagraphSegmenter):
    """Párrafos de ``ParagraphSegmenter`` con las líneas en blanco medidas en la imagen."""

    def __init__(
        self, image=None, indent=None, scale: float = 1.0, scale_y: float | None = None
    ) -> None:
        """``image``: la página (o una :class:`PageImage`); ``scale``: unidades de caja por píxel."""
        super().__init__(indent)
        self.image = _page_image(image, scale, scale_y)

    def segment(self, lines: Sequence[Line]) -> list[Paragraph]:
        result: list[Paragraph] = []
        for column in columns(lines):
            column = reading_order(column)
            gaps = line_gaps(column, self.image)
            segmented = self._segment_column(column)
            spaced = self._respace(segmented, gaps)
            self._reindent(column, segmented, spaced)
            result.extend(spaced)
        return result

    def _reindent(
        self,
        column: Sequence[Line],
        original: Sequence[Paragraph],
        paragraphs: Sequence[SpacedParagraph],
    ) -> None:
        """Recalcula el nivel de cada párrafo con la geometría de su primera línea
        tras partir un párrafo por un hueco medido."""
        trend = self.indent.trend(column)
        margin = self.indent.margin(column, trend)
        tolerance = self.indent.tolerance(column)
        right = max(line.bbox[2] for line in column)
        centered = {
            id(paragraph)
            for paragraph in original
            if all(self.indent.is_centered(line, margin, right, tolerance, trend) for line in paragraph.lines)
        }
        starts = [paragraph.lines[0] for paragraph in original if id(paragraph) not in centered]
        levels = self.indent.levels(column, starts or list(column), trend)
        for paragraph in paragraphs:
            if all(self.indent.is_centered(line, margin, right, tolerance, trend) for line in paragraph.lines):
                paragraph.indent = 0
            else:
                paragraph.indent = self.indent.level_of(
                    paragraph.lines[0], margin, levels, tolerance, trend
                )

    @staticmethod
    def _respace(paragraphs: list[Paragraph], gaps: dict[int, LineGap]) -> list[SpacedParagraph]:
        """Asigna las líneas en blanco; una línea en blanco dentro de un párrafo lo parte.

        El hueco es del renglón: solo la primera línea del OCR de cada renglón
        lo pone delante de su párrafo.
        """
        result: list[SpacedParagraph] = []
        for paragraph in paragraphs:
            for position, line in enumerate(paragraph.lines):
                gap = gaps.get(id(line), LineGap())
                count = gap.blank_lines if gap.new_row else 0
                if position == 0 or count:
                    result.append(
                        SpacedParagraph(
                            lines=[line],
                            indent=paragraph.indent,
                            space_before=count > 0,
                            group=paragraph.group,
                            blank_lines=count,
                            gaps=[gap.ratio],
                            row_blanks=[gap.blank_lines],
                        )
                    )
                else:
                    result[-1].lines.append(line)
                    result[-1].gaps.append(gap.ratio)
                    result[-1].row_blanks.append(gap.blank_lines)
        return result


def render(paragraphs: Sequence[Paragraph], indent_width: int = 3) -> str:
    """Un párrafo por línea, la sangría en espacios y sus líneas en blanco delante."""
    out: list[str] = []
    for index, paragraph in enumerate(paragraphs):
        if index:
            count = getattr(paragraph, "blank_lines", int(paragraph.space_before))
            out.extend([""] * count)
        indentation = " " * (indent_width * paragraph.indent)
        text = join_lines([line.text for line in paragraph.lines])
        out.append(indentation + text)
    return "\n".join(out) + "\n"
