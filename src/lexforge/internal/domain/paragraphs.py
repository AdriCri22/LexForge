"""Reconstrucción de párrafos a partir de líneas físicas y flujo por columnas."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from lexforge.internal.domain.article_headings import _is_article_heading_shape
from lexforge.internal.domain.geometry import _median, _union
from lexforge.internal.domain.headings import _is_any_legal_heading
from lexforge.internal.domain.layout import _row_major_order, xy_cut_order
from lexforge.internal.domain.line_classification import (
    _is_bare_list_marker,
    _is_heading_line,
    _is_list_start,
    _is_ocr_noise,
    _is_pattern_heading,
)
from lexforge.internal.domain.models import BoilerplateMask, Line, Para, RawPage, Word
from lexforge.internal.domain.patterns import (
    _ARTICLE_RE,
    _CAPITOL_RE,
    _CUT_HYPHENS,
    _SECCIO_RE,
    _SOFT_HYPHEN,
    _TITLE_CONNECTORS,
    _TITOL_RE,
)
from lexforge.internal.domain.text import _upper_ratio, fold_accents

_MISREAD_MARKER_RE = re.compile(
    r"^[-–—]\s*(?P<num>\d{1,2})\s*0\s+(?=[A-ZÀ-Ý])"
)


_MISREAD_T_MARKER_RE = re.compile(r"^T[.,]\s+(?=[A-ZÀ-Ý])")


_CUT_HYPHEN_CHARS = ("-", "\u2010", "\u2011")
_LINE_DASHES = ("\u2013", "\u2014", "\u2015")


def _estimate_text_width(lines: Sequence[Line], page_width: float) -> float:
    widths = sorted(line.bbox[2] - line.bbox[0] for line in lines if line.text.strip())
    if not widths:
        return page_width * 0.8
    if len(widths) <= 2:
        return max(widths)
    return widths[max(0, int(len(widths) * 0.9) - 1)]


def _median_pitch(lines: Sequence[Line]) -> float:
    bottoms = sorted(line.bbox[3] for line in lines)
    diffs = [b - a for a, b in zip(bottoms, bottoms[1:]) if 3.0 <= b - a <= 80.0]
    if diffs:
        return _median(diffs)
    heights = [
        line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]
    ]
    return _median(heights) or 12.0


def _should_break(
    prev: Line,
    line: Line,
    current: Sequence[Line],
    text_width: float,
    body_size: float,
    pitch: float,
) -> bool:
    if _is_list_start(line.text) or _is_bare_list_marker(line.text):
        return True
    prev_text = prev.text.rstrip()
    text = line.text.lstrip()
    if not prev_text:
        return True
    if prev_text.endswith(_CUT_HYPHENS):
        return False
    if abs(line.size - prev.size) > max(1.5, body_size * 0.18):
        return True
    if line.bold != prev.bold and (
        line.size >= body_size * 1.1 or prev.size >= body_size * 1.1
    ):
        return True
    gap = line.bbox[1] - prev.bbox[3]
    prev_width = prev.bbox[2] - prev.bbox[0]
    # Una línea corta sin puntuación final seguida de otra más ancha y con
    # mayúscula suele ser un subtítulo en su propia línea.
    if (
        len(prev_text.split()) <= 5
        and prev_width < text_width * 0.6
        and not prev_text.endswith((".", ",", ";", ":", "!", "?"))
        and text[:1].isupper()
        and (line.bbox[2] - line.bbox[0])
        > max(prev_width * 1.25, text_width * 0.45)
    ):
        return True
    if prev_text[-1] in ".!?;:":
        if gap > pitch * 0.55:
            return True
        return (
            prev_text[-1] in ".!?"
            and text[:1].isupper()
            and prev_width < text_width * 0.62
        )
    if gap > pitch * 0.55:
        return gap > pitch * 1.5
    if text[:1].islower():
        return gap > pitch * 1.2
    if prev_width < text_width * 0.62 and gap > pitch * 0.3:
        return True
    left = min(candidate.bbox[0] for candidate in current[-4:])
    return prev_text[-1] in ".!?;:" and line.bbox[0] - left > body_size * 0.9


def _is_title_continuation(
    prev: Line, line: Line, pitch: float, body_size: float
) -> bool:
    """¿La línea es la segunda mitad de un título en versales partido?"""
    prev_text = prev.text.strip()
    text = line.text.strip()
    if not prev_text or not text:
        return False
    if _upper_ratio(prev_text) < 0.7 or _upper_ratio(text) < 0.7:
        return False
    if _is_pattern_heading(text):
        return False
    if prev_text.endswith((".", ":", ";", "!", "?")):
        return False
    if abs(prev.size - line.size) > max(1.0, body_size * 0.15):
        return False
    return line.bbox[1] - prev.bbox[3] <= pitch * 0.5


def _is_heading_continuation(
    prev: Line, line: Line, pitch: float, body_size: float
) -> bool:
    """¿Una línea en minúscula es la continuación de un título/encabezado?"""
    text = line.text.strip()
    if not text or not text[:1].islower():
        return False
    if prev.text.rstrip().endswith((".", ":", ";", "!", "?")):
        return False
    if abs(prev.size - line.size) > max(1.0, body_size * 0.15):
        return False
    if not _is_pattern_heading(prev.text) and len(prev.text.strip()) > 90:
        return False
    return line.bbox[1] - prev.bbox[3] <= pitch * 0.55


def join_physical_lines(
    texts: Sequence[str], stats: Counter[str] | None = None
) -> str:
    """Une líneas físicas sin reescribir el contenido.

    - Guion de corte (``-``, U+2010, U+2011) o guion blando: se elimina y se
      une sin espacio, que es la reconstrucción correcta del salto de línea.
    - Rayas (``–``, ``—``): se conservan; solo se ajusta el espaciado.
    - Sin guion no se une: falta la evidencia del corte y unir a ciegas
      inventaría palabras (``classificada`` + ``la industrial``).
    """
    out = ""
    for raw in texts:
        line = (raw or "").strip()
        if not line:
            continue
        if out.endswith(_CUT_HYPHEN_CHARS):
            # El siguiente renglón puede empezar con ruido de OCR ("; cipal").
            cleaned = line.lstrip(":;|_*·•,.\"'“”‘’ \t")
            if cleaned[:1].isalnum():
                line = cleaned
            else:
                line = _strip_leading_hyphen(line)
        else:
            line = _strip_leading_hyphen(line)
        trailing_soft = line.endswith(_SOFT_HYPHEN)
        line = line.replace(_SOFT_HYPHEN, "")
        if not line:
            if trailing_soft and out:
                out += _SOFT_HYPHEN
            continue
        out = line if not out else _join_line(out, line, stats)
        if trailing_soft:
            out += _SOFT_HYPHEN
    return out.rstrip(_SOFT_HYPHEN)


def _strip_leading_hyphen(line: str) -> str:
    """Quita un guión suelto al principio si continúa una palabra en minúscula."""
    if line[:1] not in _CUT_HYPHEN_CHARS:
        return line
    rest = line[1:].lstrip()
    return rest if rest[:1].islower() else line


def _join_line(
    out: str, line: str, stats: Counter[str] | None = None
) -> str:
    """Decide cómo se pega la línea siguiente al texto acumulado."""
    if out.endswith(_SOFT_HYPHEN):
        return _count_join(out[:-1], line, stats)
    if out.endswith(_CUT_HYPHEN_CHARS):
        return _join_at_hyphen(out, line, stats)
    if out.endswith(_LINE_DASHES):
        if line[:1].isdigit():
            return out + line
        return out + " " + line
    return out + " " + line


def _join_at_hyphen(
    out: str, line: str, stats: Counter[str] | None = None
) -> str:
    """Resuelve un guión al final de línea: corte, rango o guión propio."""
    stem = out[:-1]
    spaced = stem.endswith((" ", "\t"))
    stem = stem.rstrip()
    if not stem:
        return line
    if spaced:
        return stem + " - " + line
    first = line[:1]
    if first.isdigit():
        return out + line
    if not first.isalpha():
        return stem + " " + line
    if first.islower():
        return _count_join(stem, line, stats)
    words = stem.split()
    if not words or words[-1].isupper():
        return _count_join(stem, line, stats)
    return out + line


def _count_join(
    out: str, line: str, stats: Counter[str] | None = None
) -> str:
    if stats is not None:
        stats["hyphen_joins"] += 1
    return out + line


def build_paragraphs(
    lines: Sequence[Line],
    page_width: float,
    body_size: float = 10.0,
    stats: Counter[str] | None = None,
) -> list[Para]:
    """L3b: agrupa líneas en párrafos y une con guion de corte."""
    usable = [line for line in lines if line.text.strip()]
    if not usable:
        return []
    text_width = _estimate_text_width(usable, page_width)
    pitch = _median_pitch(usable)
    column_left = {
        group: _text_margin([line for line in usable if line.group == group])
        for group in {line.group for line in usable}
    }
    paragraphs: list[Para] = []
    current: list[Line] = []
    current_heading = False

    heading_flags: list[bool] = []
    for idx, line in enumerate(usable):
        flag = _is_heading_line(line, body_size)
        if (
            idx > 0
            and usable[idx - 1].text.rstrip().endswith(_CUT_HYPHENS)
            and line.text[:1].islower()
        ):
            flag = False
        if (
            flag
            and not _is_pattern_heading(line.text)
            and idx + 1 < len(usable)
        ):
            nxt = usable[idx + 1]
            gap = nxt.bbox[1] - line.bbox[3]
            if (
                len(line.text.strip()) > 30
                and not line.text.rstrip().endswith((".", ":", "!", "?"))
                and gap <= pitch * 0.45
                and _upper_ratio(nxt.text.strip()) < 0.7
                and abs(nxt.size - line.size)
                <= max(1.5, body_size * 0.18)
            ):
                flag = False
        heading_flags.append(flag)

    def flush(is_heading: bool) -> None:
        nonlocal current
        if not current:
            return
        text = join_physical_lines([line.text for line in current], stats)
        if is_heading:
            kind = "heading"
        elif _is_list_start(current[0].text) or _is_bare_list_marker(
            current[0].text
        ):
            kind = "list"
        else:
            kind = "body"
        paragraphs.append(
            Para(
                text=text,
                page=current[0].page,
                bbox=_union([line.bbox for line in current]),
                size=current[0].size,
                bold=current[0].bold,
                kind=kind,
                pages=(current[0].page, current[-1].page),
                left=current[0].bbox[0] - column_left[current[0].group],
            )
        )
        current = []

    for idx, line in enumerate(usable):
        if not current:
            current = [line]
            current_heading = heading_flags[idx]
            continue
        prev = current[-1]
        if prev.group != line.group:
            # Un título puede continuar al inicio de la columna siguiente.
            if (
                current_heading
                and heading_flags[idx]
                and _is_title_continuation(prev, line, pitch, body_size)
            ):
                current.append(line)
                continue
            # Una frase puede partirse entre columnas contiguas.
            if (
                line.group == prev.group + 1
                and not current_heading
                and not heading_flags[idx]
                and not prev.text.rstrip().endswith((".", "!", "?", "»", '"'))
                and line.text[:1].islower()
            ):
                current.append(line)
                continue
            flush(current_heading)
            current = [line]
            current_heading = heading_flags[idx]
            continue
        if (
            heading_flags[idx]
            and current_heading
            and _is_title_continuation(prev, line, pitch, body_size)
        ):
            current.append(line)
            continue
        if (
            current_heading
            and not heading_flags[idx]
            and _is_heading_continuation(prev, line, pitch, body_size)
        ):
            current.append(line)
            continue
        if _is_bare_list_marker(line.text):
            flush(current_heading)
            current = [line]
            current_heading = False
            continue
        if _is_bare_list_marker(prev.text) and not heading_flags[idx]:
            current.append(line)
            continue
        if heading_flags[idx]:
            flush(current_heading)
            current = [line]
            current_heading = True
            continue
        if current_heading:
            flush(True)
            current = [line]
            current_heading = False
            continue
        if _is_list_start(line.text) or _is_bare_list_marker(line.text):
            flush(False)
            current = [line]
            current_heading = False
            continue
        if _should_break(prev, line, current, text_width, body_size, pitch):
            flush(False)
            current = [line]
            current_heading = False
            continue
        current.append(line)
        current_heading = False
    flush(current_heading)
    return paragraphs


def _merge_spanning_headings(
    lines: Sequence[Line], text_width: float | None = None
) -> list[Line]:
    """Une títulos que continúan en la columna siguiente a la misma altura.

    En maquetaciones a dos columnas un título puede empezar al final de una
    columna y terminar al inicio de la siguiente ("Artículo 547-10. Efectos de"
    + "la extinción."). El candidato debe ser una línea corta: una línea de
    cuerpo a todo el ancho no es la continuación de un título.
    """
    items = list(lines)
    removed: set[int] = set()
    for i, line in enumerate(items):
        if i in removed:
            continue
        text = line.text.strip()
        if not (
            _is_article_heading_shape(text)
            or _TITOL_RE.match(text)
            or _CAPITOL_RE.match(text)
            or _SECCIO_RE.match(text)
        ):
            continue
        words = text.rstrip(".").split()
        if len(words) < 3:
            continue
        last_word = words[-1].lower() if words else ""
        height = max(1.0, line.bbox[3] - line.bbox[1])
        for j, candidate in enumerate(items):
            if j == i or j in removed or candidate.group == line.group:
                continue
            if abs(candidate.bbox[1] - line.bbox[1]) > height * 0.75:
                continue
            nxt = candidate.text.strip()
            if not nxt or not nxt[:1].islower():
                continue
            if (
                text_width
                and (candidate.bbox[2] - candidate.bbox[0]) > text_width * 0.6
            ):
                continue
            if (
                _is_list_start(nxt)
                or _is_bare_list_marker(nxt)
                or _is_any_legal_heading(nxt)
            ):
                continue
            first_tokens = re.findall(r"[a-zà-ÿ]+", fold_accents(nxt.lower()))
            first_word = first_tokens[0] if first_tokens else ""
            if (
                last_word not in _TITLE_CONNECTORS
                and first_word not in _TITLE_CONNECTORS
            ):
                continue
            bbox = _union([line.bbox, candidate.bbox])
            line.words = [
                Word(
                    text.rstrip() + " " + nxt,
                    bbox,
                    min(line.conf, candidate.conf),
                )
            ]
            line.bbox = bbox
            removed.add(j)
            break
    return [line for index, line in enumerate(items) if index not in removed]


def _merge_column_flow(paragraphs: Sequence[Para]) -> list[Para]:
    """Une frases partidas por el salto de columna.

    En maquetas a dos o tres columnas el texto continúa al pie de la columna
    siguiente; si el párrafo anterior no cierra frase y el siguiente empieza
    en minúscula, es la misma frase.
    """
    out: list[Para] = []
    for para in paragraphs:
        previous = out[-1] if out else None
        previous_accepts = bool(
            previous
            and (
                previous.kind in ("body", "list")
                or (
                    previous.kind == "heading"
                    and _ARTICLE_RE.match(previous.text.strip())
                    and len(previous.text.strip()) > 20
                )
            )
        )
        if (
            previous is not None
            and previous_accepts
            and para.kind == "body"
            and not previous.text.rstrip().endswith((".", "!", "?", ":", ";", "»", '"'))
            and para.text[:1].islower()
        ):
            previous.text = previous.text.rstrip() + " " + para.text.lstrip()
            previous.bbox = _union([previous.bbox, para.bbox])
            previous.pages = (previous.pages[0], para.pages[1])
            continue
        out.append(para)
    return out


def _fix_line_marker(line: Line) -> None:
    """Corrige marcadores de apartado que el OCR leyó como ``-20``.

    En Neteja, el "2." de un apartado se reconoció como "-20". Al corregirlo
    en la línea (antes de agrupar párrafos) el marcador vuelve a separar el
    apartado en vez de quedar embebido en el texto anterior.
    """
    text = line.text.lstrip()
    if _MISREAD_T_MARKER_RE.match(text):
        fixed = "1. " + text[2:].lstrip()
        line.words = [Word(fixed, line.bbox, line.conf)]
        return
    match = _MISREAD_MARKER_RE.match(text)
    if not match:
        return
    rest = text[match.end():]
    fixed = f"{match.group('num')}. {rest}"
    line.words = [Word(fixed, line.bbox, line.conf)]
    return


def paragraphs_from_pages(
    pages: Sequence[RawPage],
    mask: BoilerplateMask,
    body_size: float,
    stats: Counter[str] | None = None,
) -> list[Para]:
    result: list[Para] = []
    for page in pages:
        if page.index in mask.index_pages:
            continue
        lines = [
            line
            for line in page.lines()
            if line.uid not in mask.remove_line_ids
            and line.text.strip()
            and not _is_ocr_noise(line)
        ]
        if not lines:
            continue
        for line in lines:
            _fix_line_marker(line)
        lines = _merge_spanning_headings(
            lines, _estimate_text_width(lines, page.width)
        )
        groups = {line.group for line in lines}
        if len(groups) > 1:
            ordered = _row_major_order(lines)
        else:
            order = xy_cut_order([line.bbox for line in lines])
            ordered = [lines[i] for i in order]
        result.extend(
            _merge_column_flow(
                build_paragraphs(ordered, page.width, body_size, stats)
            )
        )
    _assign_visual_indents(result, body_size)
    return result


_INDENT_TOLERANCE = 0.9


def _text_margin(lines: Sequence[Line]) -> float:
    """Margen de la columna: la coordenada izquierda mínima."""
    return min((line.bbox[0] for line in lines), default=0.0)


def _assign_visual_indents(paragraphs: Sequence[Para], body_size: float) -> None:
    """Deduce la sangría de los ítems a partir de su geometría en la página.

    Solo se comparan los ítems entre sí. Las líneas de cuerpo y los títulos
    pueden estar más a la izquierda que cualquier lista (sangría francesa, o
    títulos al margen) y, si entraran en el cálculo, crearían niveles que
    ninguna lista usa.

    La columna se deduce de la coordenada absoluta y el nivel de la relativa
    (``Para.left``, ya descontado el margen de su columna): una página a tres
    columnas no genera tres niveles, y los ítems de columnas distintas no se
    comparan entre sí aunque su ``left`` difiera por la caja tipográfica.

    Dentro de una columna, dos ítems comparten nivel mientras sus coordenadas
    no difieran más que ``tolerance``. El primer nivel se dibuja con una sangría
    (convención del proyecto) y el resto se cuenta desde ahí. Los párrafos que
    no son ítems conservan la sangría deducida del marcador.
    """
    tolerance = max(3.0, body_size * _INDENT_TOLERANCE)
    column_gap = max(tolerance * 4, body_size * 6)
    for page in {para.page for para in paragraphs}:
        lists = [
            para
            for para in paragraphs
            if para.page == page
            and para.text.strip()
            and _is_list_paragraph(para)
        ]
        if not lists:
            continue
        for column in _split_columns(lists, column_gap):
            levels = _offset_levels([para.left for para in column], tolerance)
            for para in column:
                para.visual_indent = 1 + _level_index(levels, para.left, tolerance)


def _split_columns(
    paragraphs: Sequence[Para], column_gap: float
) -> list[list[Para]]:
    """Agrupa los ítems por columna usando su coordenada izquierda absoluta."""
    ordered = sorted(paragraphs, key=lambda para: para.bbox[0])
    columns: list[list[Para]] = [[ordered[0]]]
    for para in ordered[1:]:
        if para.bbox[0] - columns[-1][-1].bbox[0] > column_gap:
            columns.append([para])
        else:
            columns[-1].append(para)
    return columns


def _offset_levels(offsets: Iterable[float], tolerance: float) -> list[float]:
    """Coordenadas representativas de cada nivel de sangría, de izquierda a derecha."""
    levels: list[float] = []
    for value in sorted(offsets):
        if not levels or value - levels[-1] > tolerance:
            levels.append(value)
    return levels


def _level_index(levels: Sequence[float], left: float, tolerance: float) -> int:
    """Nivel más profundo que no supera ``left`` (con medio margen de holgura)."""
    index = 0
    for position, level in enumerate(levels):
        if left >= level - tolerance / 2:
            index = position
    return index


def _is_list_paragraph(para: Para) -> bool:
    return para.kind == "list" or para.role in ("item", "apartat")


def merge_cross_page(
    paragraphs: Sequence[Para], stats: Counter[str] | None = None
) -> list[Para]:
    out: list[Para] = []
    for para in paragraphs:
        if (
            out
            and para.page > out[-1].pages[1]
            and para.kind == "body"
            and out[-1].kind in ("body", "list")
            and not out[-1].text.rstrip().endswith((".", "!", "?", "»", '"'))
        ):
            prev = out[-1]
            prev.text = _join_line(
                prev.text.rstrip(), para.text.lstrip(), stats
            )
            prev.bbox = _union([prev.bbox, para.bbox])
            prev.pages = (prev.pages[0], para.page)
            continue
        out.append(para)
    return out
