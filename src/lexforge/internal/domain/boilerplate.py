"""Detección de elementos ajenos: cabeceras, pies, folios, sellos e índices."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence

from lexforge.internal.domain.article_headings import _looks_word_article
from lexforge.internal.domain.models import BoilerplateMask, Line, RawPage
from lexforge.internal.domain.patterns import (
    _ANNEX_RE,
    _ANNOUNCE_RE,
    _ARTICLE_RE,
    _CAPITOL_RE,
    _DATE_NUM_RE,
    _DATE_ONLY_RE,
    _DISP_GROUP_RE,
    _INDEX_LEADER_RE,
    _INDEX_LINE_RE,
    _INDEX_TITLE_RE,
    _KICKER_RE,
    _MASTHEAD_FRAGMENT_RE,
    _MASTHEAD_RE,
    _PAGE_NO_RE,
    _PREAMBLE_RE,
    _PRINT_CODE_RE,
    _ROMAN_VALID_RE,
    _RUNNING_ISSUE_RE,
    _STAMP_RE,
    _TITOL_RE,
)
from lexforge.internal.domain.text import fold_accents


def matches_exact_masthead(text: str) -> bool:
    """Comprobación exacta para recortar solo la cabecera real."""
    return bool(_MASTHEAD_RE.match(text.strip()))


def _looks_masthead(text: str) -> bool:
    """¿Es la cabecera del boletín, aunque el OCR la haya deformado?

    Los escaneos viejos producen variantes como "BUTELETI OFICIAL DE LA
    PROVINCIA DE BARCELONA", que ninguna expresión exacta cubre.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 90:
        return False
    folded = fold_accents(stripped.lower())
    if "oficial de la provincia" in folded:
        return True
    if "oficial" in folded and folded.startswith(("but", "bue", "diari")):
        return True
    return bool(_MASTHEAD_RE.match(stripped) or _MASTHEAD_FRAGMENT_RE.match(stripped))


def _is_page_number(text: str) -> bool:
    """Folio real: evita que palabras como 'civil' pasen por números romanos."""
    if not _PAGE_NO_RE.match(text):
        return False
    core = re.sub(r"^[-–—(\[]?\s*|\s*[-–—)\]]?$", "", text.strip())
    core = re.sub(r"(?i)^p[aá]g(?:ina)?\.?\s*", "", core).strip()
    if re.fullmatch(r"[IVXLCDM]+", core):
        return bool(_ROMAN_VALID_RE.match(core))
    return True


def _is_running_header_line(text: str) -> bool:
    return (
        _looks_masthead(text)
        or bool(_RUNNING_ISSUE_RE.match(text))
        or bool(_DATE_NUM_RE.match(text))
        or bool(_PRINT_CODE_RE.match(text))
        or _is_page_number(text)
        or bool(_DATE_ONLY_RE.match(text))
    )


def _signature(text: str) -> str:
    t = fold_accents(text.lower())
    t = re.sub(r"\d+", "#", t)
    t = re.sub(r"[^a-z#]+", " ", t)
    return " ".join(t.split())


def _is_structural_header(text: str) -> bool:
    t = text.strip()
    if _KICKER_RE.match(t) or _ANNOUNCE_RE.match(t):
        return True
    if _TITOL_RE.match(t) or _CAPITOL_RE.match(t) or _DISP_GROUP_RE.match(t):
        return True
    if _ARTICLE_RE.match(t) or _looks_word_article(t) or _ANNEX_RE.match(t):
        return True
    words = t.split()
    # Un nombre de municipio u otro encabezado estructural.
    return len(words) == 1 and words[0].isalpha()


def is_index_page(lines: Sequence[Line], page_index: int, page_count: int) -> bool:
    texts = [line.text.strip() for line in lines if line.text.strip()]
    if not texts:
        return False
    if page_index > max(3, int(page_count * 0.20)):
        return False
    has_title = any(_INDEX_TITLE_RE.match(t) for t in texts[:8])
    dotted = sum(1 for t in texts if _INDEX_LINE_RE.search(t))
    leaders = sum(1 for t in texts if _INDEX_LEADER_RE.search(t))
    total = len(texts)
    if has_title and leaders >= 2:
        return True
    if leaders >= 4 and leaders / float(total) >= 0.30:
        return True
    if has_title and dotted >= 1:
        return True
    if dotted >= 4 and dotted / float(total) >= 0.35:
        return True
    return has_title and dotted >= 2 and total <= 8


TOP_BAND_SHARE = 0.16
BOTTOM_BAND_SHARE = 0.84
LEFT_SIDE_SHARE = 0.12
RIGHT_SIDE_SHARE = 0.88
MAX_STAMP_LENGTH = 160
REPEATED_SIGNATURE_SHARE = 0.30
INDEX_PAGE_LIMIT_SHARE = 0.25
INDEX_LEADER_CONTINUATION_SHARE = 0.12
FRONT_MATTER_MIN_PAGES = 40
FRONT_MATTER_MAX_SHARE = 0.10
MAX_PREAMBLE_LINE_LENGTH = 70


def detect_boilerplate(pages: Sequence[RawPage]) -> BoilerplateMask:
    """L5: marca líneas ajenas al contenido y páginas de índice.

    Estrategia:
      1. Firmas repetidas en las bandas superior/inferior (>= 30 % de páginas).
      2. Folios, fechas sueltas y sellos, también en márgenes laterales.
      3. Estructura jurídica y nombres de municipio quedan protegidos.
      4. Índices con líneas de puntos conductores, solo al principio.
    """
    mask = BoilerplateMask()
    _assign_line_uids(pages)
    total_pages = max(1, len(pages))
    pages_by_sig, band_candidates = _collect_band_candidates(pages, mask)
    threshold = max(2, math.ceil(total_pages * REPEATED_SIGNATURE_SHARE))
    _mark_repeated_band_lines(mask, pages_by_sig, band_candidates, threshold)
    _mark_index_pages(pages, mask, total_pages)
    _mark_front_matter_pages(pages, mask, total_pages)
    return mask


def _assign_line_uids(pages: Sequence[RawPage]) -> None:
    uid = 0
    for page in pages:
        for block in page.blocks:
            for line in block.lines:
                line.uid = uid
                uid += 1


def _collect_band_candidates(
    pages: Sequence[RawPage], mask: BoilerplateMask
) -> tuple[dict[str, set[int]], list[tuple[Line, str, bool]]]:
    pages_by_sig: dict[str, set[int]] = defaultdict(set)
    band_candidates: list[tuple[Line, str, bool]] = []
    for page in pages:
        for line in page.lines():
            text = line.text.strip()
            if not text:
                mask.remove_line_ids.add(line.uid)
                continue
            in_top = line.bbox[3] <= page.height * TOP_BAND_SHARE
            in_bottom = line.bbox[1] >= page.height * BOTTOM_BAND_SHARE
            if _is_in_side_band(line, page) and (
                _DATE_ONLY_RE.match(text)
                or _is_page_number(text)
                or _STAMP_RE.match(text)
            ):
                _remove_line(mask, line, "margin_lines")
                continue
            if _STAMP_RE.match(text) and len(text) < MAX_STAMP_LENGTH:
                _remove_line(mask, line, "stamp_lines")
                continue
            if _MASTHEAD_RE.match(text) or _PRINT_CODE_RE.match(text):
                _remove_line(mask, line, "header_lines")
                continue
            if not (in_top or in_bottom):
                continue
            if _is_running_header_line(text):
                _remove_line(mask, line, "header_lines" if in_top else "footer_lines")
                continue
            if _is_structural_header(text):
                continue
            signature = _signature(text)
            if not signature:
                mask.remove_line_ids.add(line.uid)
                continue
            pages_by_sig[signature].add(page.index)
            band_candidates.append((line, signature, in_top))
    return pages_by_sig, band_candidates


def _is_in_side_band(line: Line, page: RawPage) -> bool:
    return (
        line.bbox[0] > page.width * RIGHT_SIDE_SHARE
        or line.bbox[2] < page.width * LEFT_SIDE_SHARE
    )


def _remove_line(mask: BoilerplateMask, line: Line, stat_name: str) -> None:
    mask.remove_line_ids.add(line.uid)
    mask.stats[stat_name] += 1


def _mark_repeated_band_lines(
    mask: BoilerplateMask,
    pages_by_sig: dict[str, set[int]],
    band_candidates: Sequence[tuple[Line, str, bool]],
    threshold: int,
) -> None:
    kept_first: set[str] = set()
    for line, signature, in_top in band_candidates:
        if len(pages_by_sig[signature]) < threshold:
            continue
        mask.repeated_signatures.add(signature)
        if line.page == 0 and signature not in kept_first and "#" not in signature:
            kept_first.add(signature)
            continue
        if line.uid not in mask.remove_line_ids:
            _remove_line(mask, line, "header_lines" if in_top else "footer_lines")


def _mark_index_pages(
    pages: Sequence[RawPage], mask: BoilerplateMask, total_pages: int
) -> None:
    in_index = False
    index_limit = max(3, int(total_pages * INDEX_PAGE_LIMIT_SHARE))
    for page in pages:
        page_lines = page.lines()
        texts = [line.text.strip() for line in page_lines if line.text.strip()]
        has_title = any(_INDEX_TITLE_RE.match(text) for text in texts[:8])
        leaders = sum(1 for text in texts if _INDEX_LEADER_RE.search(text))
        ratio = leaders / float(max(1, len(texts)))
        if page.index <= index_limit and (
            is_index_page(page_lines, page.index, total_pages)
            or has_title
            or (in_index and leaders >= 2 and ratio >= INDEX_LEADER_CONTINUATION_SHARE)
        ):
            mask.index_pages.add(page.index)
            mask.stats["index_pages"] += 1
            in_index = True
        elif in_index and leaders == 0 and not has_title:
            in_index = False


def _mark_front_matter_pages(
    pages: Sequence[RawPage], mask: BoilerplateMask, total_pages: int
) -> None:
    front_cut = _find_front_cut(pages, mask)
    if (
        front_cut is None
        or total_pages < FRONT_MATTER_MIN_PAGES
        or front_cut > max(2, int(total_pages * FRONT_MATTER_MAX_SHARE))
    ):
        return
    for page in pages:
        if page.index < front_cut and page.index not in mask.index_pages:
            mask.index_pages.add(page.index)
            mask.stats["front_matter_pages"] += 1


def _find_front_cut(pages: Sequence[RawPage], mask: BoilerplateMask) -> int | None:
    for page in pages:
        if page.index in mask.index_pages:
            continue
        for line in page.lines():
            text = line.text.strip()
            if len(text) <= MAX_PREAMBLE_LINE_LENGTH and _PREAMBLE_RE.match(text):
                return page.index
    return None