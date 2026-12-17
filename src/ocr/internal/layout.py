"""Sangría y párrafos a partir de la geometría de las líneas del OCR.

El OCR mide en la imagen dónde está cada línea (``Line.bbox``). De esa caja
salen dos datos de estructura, sin mirar qué dice el texto:

* :class:`IndentAnalyzer`: el margen de cada columna y el nivel de sangría de
  una línea según cuánto empieza a la derecha de ese margen.
* :class:`ParagraphSegmenter`: dónde empieza un párrafo nuevo (sangría de
  primera línea, hueco vertical, línea anterior corta y cerrada) y el texto de
  cada párrafo con los cortes por guion deshechos.

No se usan reglas jurídicas (artículos, encabezados, marcadores de lista):
esas decisiones son de ``lexforge``, que interpreta el documento. Este módulo
solo describe la página tal como se ve.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ocr.internal.models import Line
from ocr.internal.textutils import median

# Dos sangrías son del mismo nivel si difieren menos que esta fracción de la
# altura de línea (el mismo criterio que usa ``lexforge`` para los ítems).
INDENT_TOLERANCE = 0.9
# Hueco vertical, por encima del interlineado normal y en alturas de línea, que
# cuenta como línea en blanco entre párrafos.
BLANK_LINE_GAP = 0.5
# Una línea que acaba antes de este punto de la columna y cierra frase marca el
# final del párrafo aunque la siguiente no esté sangrada.
SHORT_LINE_RATIO = 0.85
# Cambio de altura de letra (fracción) que separa un encabezado del cuerpo.
SIZE_CHANGE = 0.25
# Margen de columna: la posición más a la izquierda compartida por al menos
# estas líneas (o esta fracción de la columna).
MARGIN_MIN_LINES = 2
MARGIN_MIN_SHARE = 0.15
# Deriva vertical del borde izquierdo de una columna (escoramiento residual):
# ventanas de renglones, cuantil bajo de sus bordes y recta robusta Theil-Sen.
# Se corrige solo si la deriva supera esta fracción de la tolerancia y las
# ventanas se ajustan a la recta (residuo mediano y máximo pequeños).
DRIFT_WINDOW_MIN_LINES = 10
DRIFT_WINDOWS = 6
DRIFT_QUANTILE = 0.25
DRIFT_MIN_SHARE = 0.25
DRIFT_RESIDUAL_MEDIAN = 0.15
DRIFT_RESIDUAL_MAX = 0.5
# Línea centrada (título): su centro dista del de la columna menos que esto, en
# tolerancias de sangría, y no ocupa más que esta fracción del ancho.
CENTERED_TOLERANCE = 1.0
CENTERED_MAX_WIDTH = 0.8
CENTERED_MIN_INSET = 0.15
# Encabezado corto en su propia línea: pocas palabras, estrecho, sin cerrar
# frase y seguido de una línea mucho más ancha (mismo criterio que ``lexforge``).
HEADING_MAX_WORDS = 5
HEADING_MAX_WIDTH = 0.60
HEADING_WIDER = 1.25
# Mancha en el borde izquierdo (sombra de encuadernación, motas): una primera
# palabra de un carácter, estrecha (fracción de la altura de línea) y de poca
# confianza no cuenta como inicio de línea.
SPECK_MAX_CONF = 0.7
SPECK_MAX_WIDTH = 0.35
# Guiones de corte de palabra al final de línea.
CUT_HYPHENS = ("-", "\u2010", "\u2011", "\u00ad")
SENTENCE_END = (".", ":", ";", "!", "?")
# Rayas y viñetas que abren un ítem de lista (marca tipográfica, no jurídica).
LIST_BULLETS = frozenset("—–•·-")


@dataclass
class Paragraph:
    """Párrafo de una columna, con su sangría y si va precedido de un hueco."""

    lines: list[Line] = field(default_factory=list)
    indent: int = 0
    space_before: bool = False
    group: int = 0

    @property
    def text(self) -> str:
        return join_lines([line.text for line in self.lines])

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            min(line.bbox[0] for line in self.lines),
            min(line.bbox[1] for line in self.lines),
            max(line.bbox[2] for line in self.lines),
            max(line.bbox[3] for line in self.lines),
        )


def join_lines(texts: Sequence[str]) -> str:
    """Une líneas físicas: un guion al final seguido de minúscula es un corte."""
    out = ""
    for raw in texts:
        text = raw.strip()
        if not text:
            continue
        if out.endswith(CUT_HYPHENS) and text[:1].islower():
            out = out[:-1] + text
        else:
            out = f"{out} {text}" if out else text
    return out


def _height(line: Line) -> float:
    return max(1.0, line.bbox[3] - line.bbox[1])


def text_left(line: Line) -> float:
    """Borde izquierdo de la línea sin las manchas sueltas del principio.

    Una mancha a la izquierda del texto (``. Tanmateix``, ``i Badalona``) corre
    la caja de la línea y borra su sangría. Se ignoran las primeras palabras de
    un solo carácter, estrechas y de poca confianza, mientras quede alguna más.
    """
    words = [word for word in line.words if word.text.strip()]
    height = _height(line)
    start = 0
    while start < len(words) - 1:
        word = words[start]
        speck = (
            len(word.text.strip()) <= 1
            and word.conf < SPECK_MAX_CONF
            and word.bbox[2] - word.bbox[0] <= SPECK_MAX_WIDTH * height
        )
        if not speck:
            break
        start += 1
    return words[start].bbox[0] if words else line.bbox[0]


def columns(lines: Sequence[Line]) -> list[list[Line]]:
    """Líneas por columna (``Line.group``), cada columna de arriba abajo."""
    groups: dict[int, list[Line]] = {}
    for line in lines:
        if line.text.strip():
            groups.setdefault(getattr(line, "group", 0), []).append(line)
    return [sorted(group, key=lambda line: line.bbox[1]) for group in groups.values()]


class IndentAnalyzer:
    """Margen de una columna y nivel de sangría de cada línea.

    El margen es el borde izquierdo de las líneas que empiezan más a la
    izquierda. Los niveles se forman agrupando las sangrías que difieren menos
    que ``tolerance``: el nivel 0 es el margen, el 1 la primera sangría que
    aparece en la columna, y así sucesivamente.
    """

    def __init__(self, tolerance_ratio: float = INDENT_TOLERANCE) -> None:
        self.tolerance_ratio = tolerance_ratio

    def tolerance(self, lines: Sequence[Line]) -> float:
        heights = [_height(line) for line in lines]
        return max(3.0, (median(heights) or 10.0) * self.tolerance_ratio)

    def trend(self, lines: Sequence[Line]) -> tuple[float, float] | None:
        """Pendiente y centro vertical de la deriva del borde izquierdo, o ``None``."""
        if len(lines) < DRIFT_WINDOW_MIN_LINES:
            return None
        data = sorted(
            ((line.bbox[1] + line.bbox[3]) / 2.0, text_left(line)) for line in lines
        )
        size = max(3, math.ceil(len(data) / DRIFT_WINDOWS))
        points: list[tuple[float, float]] = []
        for start in range(0, len(data), size):
            chunk = data[start : start + size]
            if len(chunk) < max(3, size // 2):
                continue
            y = sum(item[0] for item in chunk) / len(chunk)
            lefts = sorted(item[1] for item in chunk)
            index = min(len(lefts) - 1, round(DRIFT_QUANTILE * (len(lefts) - 1)))
            points.append((y, lefts[index]))
        if len(points) < 3:
            return None
        slopes = [
            (following[1] - previous[1]) / (following[0] - previous[0])
            for index, previous in enumerate(points)
            for following in points[index + 1 :]
            if abs(following[0] - previous[0]) > 1e-6
        ]
        if not slopes:
            return None
        slope = median(slopes)
        center_y = median(item[0] for item in data)
        intercept = median(left - slope * (y - center_y) for y, left in points)
        tolerance = self.tolerance(lines)
        drift = slope * (data[-1][0] - data[0][0])
        residuals = [abs(left - (intercept + slope * (y - center_y))) for y, left in points]
        if abs(drift) < DRIFT_MIN_SHARE * tolerance:
            return None
        if median(residuals) > DRIFT_RESIDUAL_MEDIAN * tolerance:
            return None
        if max(residuals) > DRIFT_RESIDUAL_MAX * tolerance:
            return None
        return slope, center_y

    @staticmethod
    def _left(line: Line, trend: tuple[float, float] | None) -> float:
        left = text_left(line)
        if trend is None:
            return left
        slope, center_y = trend
        y = (line.bbox[1] + line.bbox[3]) / 2.0
        return left - slope * (y - center_y)

    def margin(self, lines: Sequence[Line], trend: tuple[float, float] | None = None) -> float:
        """Borde izquierdo de la columna: la posición más a la izquierda que
        comparten varias líneas.

        No se usa el mínimo sin más: una mancha o una raya leída como ``|``
        empieza más a la izquierda que el texto y desplazaría todos los niveles.
        """
        if trend is None:
            trend = self.trend(lines)
        lefts = sorted(self._left(line, trend) for line in lines)
        if not lefts:
            return 0.0
        # Media tolerancia: en un escaneo sucio las cajas son altas y la
        # tolerancia completa juntaría la mancha con el texto.
        tolerance = self.tolerance(lines) / 2.0
        needed = max(MARGIN_MIN_LINES, int(MARGIN_MIN_SHARE * len(lefts)))
        for index, left in enumerate(lefts):
            sharing = sum(1 for other in lefts[index:] if other - left <= tolerance)
            if sharing >= needed:
                return left
        return lefts[0]

    def is_centered(
        self,
        line: Line,
        margin: float,
        right: float,
        tolerance: float,
        trend: tuple[float, float] | None = None,
    ) -> bool:
        """¿La línea está centrada en la columna (título) y no sangrada?"""
        left = self._left(line, trend)
        width = max(1.0, right - margin)
        line_width = line.bbox[2] - left
        if line_width > CENTERED_MAX_WIDTH * width:
            return False
        if left - margin < CENTERED_MIN_INSET * width:
            # Un ítem sangrado que acaba antes del borde no es un título.
            return False
        center = (left + line.bbox[2]) / 2.0
        return abs(center - (margin + right) / 2.0) <= CENTERED_TOLERANCE * tolerance

    def levels(
        self,
        lines: Sequence[Line],
        starts: Sequence[Line] | None = None,
        trend: tuple[float, float] | None = None,
    ) -> list[float]:
        """Desplazamientos que representan cada nivel, de izquierda a derecha.

        ``starts`` son las líneas cuyo desplazamiento define niveles (las
        primeras líneas de párrafo); por defecto, todas. Las líneas a la
        izquierda del margen (ruido) cuentan como nivel 0.
        """
        if trend is None:
            trend = self.trend(lines)
        margin = self.margin(lines, trend)
        tolerance = self.tolerance(lines)
        offsets = sorted(max(0.0, self._left(line, trend) - margin) for line in (starts or lines))
        levels = [0.0]
        for offset in offsets:
            if offset - levels[-1] > tolerance:
                levels.append(offset)
        return levels

    def level_of(
        self,
        line: Line,
        margin: float,
        levels: Sequence[float],
        tolerance: float,
        trend: tuple[float, float] | None = None,
    ) -> int:
        """Nivel más profundo que no supera la sangría de ``line``."""
        offset = self._left(line, trend) - margin
        index = 0
        for position, level in enumerate(levels):
            if offset >= level - tolerance * 0.55:
                index = position
        return index


class ParagraphSegmenter:
    """Agrupa las líneas de cada columna en párrafos por su geometría.

    Empieza un párrafo nuevo cuando:

    * hay un hueco vertical mayor que el interlineado normal;
    * cambia mucho la altura de letra (encabezado frente a cuerpo);
    * la línea anterior cierra frase o es corta, y la nueva empieza más a la
      derecha (sangría de primera línea) o la anterior acaba antes del borde
      derecho (párrafos sin sangría, separados solo por la línea corta).

    Una línea más a la derecha tras una línea completa que no cierra frase es
    la continuación de una sangría francesa (``1.`` al margen y el texto
    alineado más adentro). Una línea que acaba en guion nunca cierra párrafo.

    El nivel de sangría de cada párrafo es el de su primera línea, medido desde
    el margen de la columna: las continuaciones de una sangría francesa no lo
    suben.
    """

    def __init__(self, indent: IndentAnalyzer | None = None) -> None:
        self.indent = indent or IndentAnalyzer()

    def segment(self, lines: Sequence[Line]) -> list[Paragraph]:
        paragraphs: list[Paragraph] = []
        for column in columns(lines):
            paragraphs.extend(self._segment_column(column))
        return paragraphs

    def _segment_column(self, column: Sequence[Line]) -> list[Paragraph]:
        heights = [_height(line) for line in column]
        line_height = median(heights) or 10.0
        gaps = [
            current.bbox[1] - previous.bbox[3]
            for previous, current in zip(column, column[1:])
            if current.bbox[1] >= previous.bbox[1]
        ]
        normal_gap = median([gap for gap in gaps if gap < 2 * line_height]) if gaps else 0.0
        tolerance = self.indent.tolerance(column)
        right = max(line.bbox[2] for line in column)
        trend = self.indent.trend(column)
        margin = self.indent.margin(column, trend)
        width = max(1.0, right - margin)

        paragraphs: list[Paragraph] = [Paragraph(lines=[column[0]], group=getattr(column[0], "group", 0))]
        for previous, line in zip(column, column[1:]):
            gap = line.bbox[1] - previous.bbox[3]
            blank = gap > (normal_gap or 0.0) + BLANK_LINE_GAP * line_height
            continues = previous.text.rstrip().endswith(CUT_HYPHENS)
            same_vlm = (
                previous.tile is not None
                and previous.tile == line.tile
                and previous.paragraph is not None
                and line.paragraph is not None
            )
            if same_vlm and previous.paragraph == line.paragraph:
                breaks = self._breaks(
                    previous, line, tolerance, right, width, check_size=False
                )
            else:
                breaks = self._breaks(previous, line, tolerance, right, width)
            if not continues and (blank or breaks):
                paragraphs.append(
                    Paragraph(lines=[line], space_before=blank, group=getattr(line, "group", 0))
                )
            else:
                paragraphs[-1].lines.append(line)

        # El nivel es el de la primera línea (el marcador), medido desde el margen
        # de la columna. En una sangría francesa (``1.`` al margen y el texto que
        # sigue más a la derecha) las continuaciones no suben el nivel.
        # Un párrafo centrado (título) es de nivel 0 y no define niveles.
        centered = {
            id(paragraph)
            for paragraph in paragraphs
            if all(self.indent.is_centered(line, margin, right, tolerance, trend) for line in paragraph.lines)
        }
        starts = [paragraph.lines[0] for paragraph in paragraphs if id(paragraph) not in centered]
        levels = self.indent.levels(column, starts or list(column), trend)
        for paragraph in paragraphs:
            paragraph.indent = (
                0
                if id(paragraph) in centered
                else self.indent.level_of(paragraph.lines[0], margin, levels, tolerance, trend)
            )
        return paragraphs

    @staticmethod
    def _breaks(
        previous: Line,
        line: Line,
        tolerance: float,
        right: float,
        width: float,
        check_size: bool = True,
    ) -> bool:
        previous_text = previous.text.rstrip()
        sizes = (_height(previous), _height(line))
        if check_size and abs(sizes[0] - sizes[1]) > SIZE_CHANGE * max(sizes):
            return True
        short = previous.bbox[2] < right - (1.0 - SHORT_LINE_RATIO) * width
        closed = previous_text.endswith(SENTENCE_END)
        previous_width = previous.bbox[2] - text_left(previous)
        start = line.text.lstrip()[:1]
        if (
            len(previous_text.split()) <= HEADING_MAX_WORDS
            and previous_width < HEADING_MAX_WIDTH * width
            and not closed
            and (start.isupper() or start.isdigit())
            and (line.bbox[2] - text_left(line)) > HEADING_WIDER * previous_width
        ):
            # Encabezado corto en su propia línea (``Artículo 148``) seguido
            # de una línea de cuerpo mucho más ancha.
            return True
        if text_left(line) - text_left(previous) > tolerance:
            # Más a la derecha: sangría de primera línea de un párrafo nuevo si
            # el anterior se cerró; si la línea anterior llega al borde y no
            # cierra frase, es la continuación de una sangría francesa. Si la
            # siguiente empieza en minúscula y no había cierre, es continuación.
            if start.islower() and not closed and not previous_text.endswith(CUT_HYPHENS):
                return False
            return closed or short
        if closed and start in LIST_BULLETS:
            # Raya o viñeta tras una frase cerrada: ítem nuevo aunque la línea
            # anterior llegue al borde (``…construcció:`` / ``—Manyans``).
            return True
        return short and closed
