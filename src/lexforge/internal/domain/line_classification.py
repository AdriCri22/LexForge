"""Clasificación de líneas: encabezados, ítems de lista y ruido de OCR."""

from __future__ import annotations

import re

from lexforge.internal.domain.article_headings import _is_article_heading_shape
from lexforge.internal.domain.models import Line
from lexforge.internal.domain.patterns import (
    _ANNEX_RE,
    _ANNOUNCE_RE,
    _ARTICLE_BROKEN_RE,
    _BARE_LIST_RE,
    _CAPITOL_RE,
    _DIGIT_STAMP_RE,
    _DISP_GROUP_RE,
    _DISP_ONE_RE,
    _KICKER_RE,
    _LIST_ITEM_RE,
    _LIST_RE,
    _PREAMBLE_RE,
    _SECCIO_RE,
    _TITOL_RE,
)
from lexforge.internal.domain.text import _upper_ratio, _zipf_max

_MAX_HEADING_LENGTH = 150


def _is_list_start(text: str) -> bool:
    return bool(_LIST_RE.match(text.strip()))


def _is_bare_list_marker(text: str) -> bool:
    return bool(_BARE_LIST_RE.match(text.strip()))


def _list_depth(text: str, last_depth: int, last_kind: str) -> tuple[int, str]:
    """Profundidad del marcador según su forma y el marcador anterior."""
    match = _LIST_ITEM_RE.match(text)
    if not match:
        return max(1, last_depth), last_kind
    marker = match.group("marker")
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3})*[.)]", marker):
        return max(1, marker.count(".")), "numeric"
    if re.fullmatch(r"\d{1,3}\.[ªº]", marker):
        depth = last_depth + 1 if last_kind == "numeric" else max(1, last_depth)
        return depth, "ordinal"
    if re.fullmatch(r"[A-Za-z][.)]", marker):
        if last_kind in ("numeric", "ordinal"):
            return last_depth + 1, "alpha"
        if last_kind in ("alpha", "roman"):
            return max(1, last_depth), "alpha"
        return 1, "alpha"
    if re.fullmatch(r"[ivxlcdm]{1,6}[.)]", marker):
        if last_kind in ("numeric", "ordinal", "alpha"):
            return last_depth + 1, "roman"
        if last_kind == "roman":
            return max(1, last_depth), "roman"
        return 1, "roman"
    return max(1, last_depth if last_kind else 1), "bullet"


def _is_pattern_heading(text: str) -> bool:
    """Encabezado reconocido por su forma jurídica (no por tipografía)."""
    return bool(
        _is_article_heading_shape(text)
        or _ARTICLE_BROKEN_RE.match(text)
        or _TITOL_RE.match(text)
        or _CAPITOL_RE.match(text)
        or _SECCIO_RE.match(text)
        or _DISP_GROUP_RE.match(text)
        or _DISP_ONE_RE.match(text)
        or _ANNEX_RE.match(text)
        or _PREAMBLE_RE.match(text)
        or _ANNOUNCE_RE.match(text)
        or _KICKER_RE.match(text)
    )


def _is_heading_line(line: Line, body_size: float) -> bool:
    text = line.text.strip()
    if not text or len(text) > _MAX_HEADING_LENGTH:
        return False
    if (
        _is_article_heading_shape(text)
        or _TITOL_RE.match(text)
        or _CAPITOL_RE.match(text)
        or _SECCIO_RE.match(text)
        or _DISP_GROUP_RE.match(text)
        or _DISP_ONE_RE.match(text)
        or _ANNEX_RE.match(text)
        or _PREAMBLE_RE.match(text)
        or _ANNOUNCE_RE.match(text)
        or _KICKER_RE.match(text)
    ):
        return True
    if _is_list_start(text) or _is_bare_list_marker(text):
        return False
    # Una continuación entre paréntesis ("... de les OO.MM.).") no es título.
    if re.search(r"\)\s*\.\s*$", text):
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if (
        _upper_ratio(text) >= 0.80
        and len(text) <= 100
        and (len(text) <= 40 or line.bold or line.size >= body_size * 1.10)
    ):
        return True
    return (
        (line.bold or line.size >= body_size * 1.25)
        and len(text) <= 90
        and text[0].isupper()
        and text[-1] not in ",;"
    )


def _is_ocr_noise(line: Line) -> bool:
    if line.source not in ("ocr", "vision"):
        return False
    text = line.text.strip()
    if not text:
        return True
    if re.fullmatch(r"[-–—.,;:*_]+", text):
        return True
    if len(text) <= 8 and text.isupper() and _zipf_max(text) == 0.0:
        return True  # fragmento suelto de una palabra partida ("CIONS")
    if len(text) == 1 and text in "èéàòóíúüç":
        return True
    if _DIGIT_STAMP_RE.match(text):
        return True  # sello de biblioteca impreso en el pasillo
    # Un encabezado jurídico corto ("Art. 4.-") no es ruido aunque la
    # confianza del OCR sea baja: es estructura esencial.
    if _is_pattern_heading(text) or _is_bare_list_marker(text) or _is_list_start(text):
        return False
    words = re.findall(r"[A-Za-zÀ-ÿ]{2,}", text)
    alpha = sum(1 for c in text if c.isalpha())
    if line.conf < 0.35 and len(text) <= 5:
        return True
    if line.conf < 0.30 and len(words) < 2:
        return True
    return len(text) >= 8 and alpha / max(1, len(text)) < 0.45 and len(words) < 2