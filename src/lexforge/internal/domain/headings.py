"""Análisis de títulos legales: validez, sufijos estructurales y continuaciones."""

from __future__ import annotations

import re
from collections.abc import Sequence

from lexforge.internal.domain.article_headings import (
    _MAX_ARTICLE_TITLE_WORDS,
    _looks_title_like,
    _looks_word_article,
    _starts_like_article,
)
from lexforge.internal.domain.line_classification import (
    _is_bare_list_marker,
    _is_list_start,
)
from lexforge.internal.domain.models import Para
from lexforge.internal.domain.patterns import (
    _ANNEX_RE,
    _ANNOUNCE_RE,
    _ARTICLE_BROKEN_RE,
    _ARTICLE_RE,
    _CAPITOL_RE,
    _DISP_GROUP_RE,
    _DISP_ONE_RE,
    _KICKER_RE,
    _PREAMBLE_RE,
    _SECCIO_RE,
    _TITLE_CONNECTORS,
    _TITOL_RE,
)
from lexforge.internal.domain.text import _upper_ratio, fold_accents

_MAX_TITLE_LENGTH = 80


_MAX_STRUCTURAL_TITLE_WORDS = 10


def _is_any_legal_heading(text: str) -> bool:
    return bool(
        _ARTICLE_RE.match(text)
        or _ARTICLE_BROKEN_RE.match(text)
        or _looks_word_article(text)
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


def _is_article_title_candidate(para: Para, text: str) -> bool:
    """Título válido para el artículo que se acaba de abrir.

    Se llama solo en ese contexto, así que una palabra de anuncio como
    ``Resolució`` puede ser título de artículo.
    """
    t = text.strip()
    if not t or len(t) > _MAX_TITLE_LENGTH:
        return False
    if _starts_like_article(t):
        return False
    if (_is_any_legal_heading(t) and not _ANNOUNCE_RE.match(t)) or _is_list_start(t):
        return False
    if (
        t.endswith((".", ";", ":"))
        and _upper_ratio(t) < 0.80
        and (t.endswith((":", ";")) or len(t) > 60 or len(t.split()) > 8)
    ):
        return False
    return _upper_ratio(t) >= 0.70 or len(t.split()) <= 8


def _looks_municipality(text: str) -> bool:
    t = text.strip()
    if not t or len(t) > 30 or len(t.split()) > 4:
        return False
    if _is_any_legal_heading(t):
        return False
    if t.endswith((".", ":", ";", ")", "»")):
        return False
    if not t[:1].isupper():
        return False
    return _upper_ratio(t) <= 0.60


def _title_continues(title: str, next_text: str) -> bool:
    if (
        not next_text
        or not next_text[:1].islower()
        or len(next_text.split()) > _MAX_ARTICLE_TITLE_WORDS
        or _is_list_start(next_text)
        or _is_bare_list_marker(next_text)
        or _is_any_legal_heading(next_text)
    ):
        return False
    words = title.rstrip(".").split()
    last_word = words[-1].lower() if words else ""
    first_tokens = re.findall(r"[a-zà-ÿ]+", fold_accents(next_text.lower()))
    first_word = first_tokens[0] if first_tokens else ""
    return last_word in _TITLE_CONNECTORS or first_word in _TITLE_CONNECTORS


_STRUCTURAL_TITLE_PATTERNS = {
    "titulo": _TITOL_RE,
    "capitulo": _CAPITOL_RE,
    "seccion": _SECCIO_RE,
}


def _structural_title_suffix(
    text: str,
    role: str,
    items: Sequence[tuple[Para, str]],
    index: int,
    advance: int,
) -> tuple[str, int]:
    """Devuelve el título que continúa en la línea siguiente, si existe."""
    pattern = _STRUCTURAL_TITLE_PATTERNS.get(role)
    if pattern is None or advance != 1 or index + 1 >= len(items):
        return "", advance
    match = pattern.match(text)
    if not match or match.group(1).strip():
        return "", advance
    next_text = items[index + 1][1].strip()
    if not _is_structural_title(next_text):
        return "", advance
    return next_text, 2


def _is_structural_title(text: str) -> bool:
    return (
        bool(text)
        and _looks_title_like(text)
        and not _is_any_legal_heading(text)
        and not _is_list_start(text)
        and not _is_bare_list_marker(text)
        and len(text.split()) <= _MAX_STRUCTURAL_TITLE_WORDS
    )