"""Estructura jurídica: títulos, capítulos, secciones, artículos y apartados."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from lexforge.internal.domain.article_headings import (
    _clean_article_title,
    _correct_article_sequence,
    _looks_like_restarted_article,
    _looks_title_like,
    _looks_word_article,
    _match_article,
)
from lexforge.internal.domain.headings import (
    _is_any_legal_heading,
    _is_article_title_candidate,
    _looks_municipality,
    _structural_title_suffix,
    _title_continues,
)
from lexforge.internal.domain.line_classification import (
    _is_bare_list_marker,
    _is_list_start,
    _list_depth,
)
from lexforge.internal.domain.models import (
    _COUNTED_ROLES,
    HEADING_ROLES,
    ArticleContext,
    ArticleLookup,
    ArticleMatch,
    HeadingMatch,
    LegalDoc,
    Para,
)
from lexforge.internal.domain.patterns import (
    _ANNEX_RE,
    _ANNOUNCE_RE,
    _ARTICLE_BROKEN_RE,
    _ARTICLE_RE,
    _CAPITOL_RE,
    _DISP_GROUP_RE,
    _DISP_ONE_RE,
    _DOC_TITLE_RE,
    _INLINE_HEADING_SPLIT,
    _KICKER_RE,
    _LIST_ITEM_RE,
    _PREAMBLE_RE,
    _SECCIO_RE,
    _TITOL_RE,
)
from lexforge.internal.domain.text import _upper_ratio, collapse_whitespace


def _split_inline_headings(text: str) -> list[str]:
    parts = _INLINE_HEADING_SPLIT.split(text)
    return [p for p in (collapse_whitespace(x) for x in parts) if p]


def _detect_numbered_articles(
    items: Sequence[tuple[Para, str]],
) -> dict[int, tuple[int, str]]:
    """Detecta ordenanzas cuyos artículos son solo un número: ``1. Texto``.

    Solo se acepta cuando el documento no tiene ningún encabezado de artículo
    y los números forman la serie completa 1..N (N >= 5) sin huecos ni
    repeticiones. Es el caso de la Ordenança de Fires Artesanals, que declara
    expresamente "consta de 16 articles" pero nunca escribe la palabra.
    """
    for _, text in items:
        stripped = text.strip()
        if (
            _ARTICLE_RE.match(stripped)
            or _ARTICLE_BROKEN_RE.match(stripped)
            or _looks_word_article(stripped)
        ):
            return {}
    series: dict[int, tuple[int, str]] = {}
    expected = 1
    for index, (_, text) in enumerate(items):
        stripped = text.strip()
        if not stripped:
            continue
        numbered = re.match(r"^(?P<num>\d{1,3})[.)]\s+(?P<rest>\S.*)$", stripped)
        if not numbered:
            continue
        num = int(numbered.group("num"))
        if num != expected:
            return {}
        series[index] = (num, numbered.group("rest").strip())
        expected += 1
    return series if len(series) >= 5 else {}


def _match_heading(
    text: str, prev_role: str, next_text: str
) -> HeadingMatch | None:
    if _KICKER_RE.match(text):
        return HeadingMatch("kicker", 2)
    if _PREAMBLE_RE.match(text):
        return HeadingMatch("preambulo", 2)
    if _TITOL_RE.match(text):
        return HeadingMatch("titulo", 2)
    if _CAPITOL_RE.match(text):
        return HeadingMatch("capitulo", 3)
    if _SECCIO_RE.match(text):
        return HeadingMatch("seccion", 3)
    if _DISP_GROUP_RE.match(text):
        return HeadingMatch("disposiciones", 2)
    if _DISP_ONE_RE.match(text):
        return HeadingMatch("disposicion", 3)
    if _ANNEX_RE.match(text):
        return HeadingMatch("anexo", 2, clears_article=True)
    if _ANNOUNCE_RE.match(text):
        return HeadingMatch("announcement", 3)
    if prev_role == "kicker" and _looks_municipality(text):
        return HeadingMatch("municipality", 2)
    if (
        _looks_municipality(text)
        and next_text
        and _ANNOUNCE_RE.match(next_text)
    ):
        return HeadingMatch("municipality", 2)
    return None


def _match_document_title(
    text: str, title_seen: bool
) -> HeadingMatch | None:
    is_title = (
        _DOC_TITLE_RE.match(text)
        and _upper_ratio(text) >= 0.60
        and len(text) >= 10
    )
    if not is_title:
        return None
    if title_seen:
        return HeadingMatch("document", 2)
    return HeadingMatch("title", 1, text.rstrip("."))


def _lookup_article(context: ArticleContext) -> ArticleLookup | None:
    if context.index in context.numbered_articles:
        num, rest = context.numbered_articles[context.index]
        title_like = _looks_title_like(rest)
        return ArticleLookup(
            ArticleMatch(
                num,
                "",
                rest if title_like else "",
                "" if title_like else rest,
            )
        )
    restarted = _restarted_article_text(context)
    if restarted:
        # El párrafo completo sigue siendo el primer apartado del artículo.
        return ArticleLookup(
            ArticleMatch((context.last_article or 0) + 1, "", "", ""),
            context.text,
        )
    article = _match_article(context.text, context.last_article)
    return ArticleLookup(article) if article is not None else None


def _restarted_article_text(context: ArticleContext) -> str | None:
    if context.index == 0:
        return ""
    previous = context.items[context.index - 1][0]
    gap = (
        context.paragraph.bbox[1] - previous.bbox[3]
        if context.paragraph is not previous
        else -1.0
    )
    return _looks_like_restarted_article(
        context.text,
        context.last_article,
        context.article_numbers,
        context.last_list_kind,
        gap,
        context.body_size,
    )


def _article_label(article: ArticleMatch, lang: str) -> str:
    word = "Artículo" if lang == "es" else "Article"
    label = f"{word} {article.num}{article.sub}"
    if article.suf:
        label += f" {article.suf}"
    return label + "."


def _article_title_and_advance(
    article: ArticleMatch,
    items: Sequence[tuple[Para, str]],
    index: int,
    from_numbered: bool,
) -> tuple[str, int]:
    title = article.title
    advance = 1
    if (
        not from_numbered
        and not title
        and not article.body
        and index + 1 < len(items)
        and _is_article_title_candidate(items[index + 1][0], items[index + 1][1])
    ):
        title = items[index + 1][1].strip()
        advance = 2
    while title and advance < 4 and index + advance < len(items):
        next_text = items[index + advance][1].strip()
        if not _title_continues(title, next_text):
            break
        title = f"{title.rstrip()} {next_text}".strip()
        advance += 1
    return _clean_article_title(title), advance


def _is_duplicate_block(doc: LegalDoc, candidate: Para, role: str) -> bool:
    return bool(
        doc.blocks
        and doc.blocks[-1].text == candidate.text
        and doc.blocks[-1].role == role
    )


def _append_block(doc: LegalDoc, candidate: Para, role: str) -> None:
    doc.blocks.append(candidate)
    if role in _COUNTED_ROLES:
        doc.counts[role] = doc.counts.get(role, 0) + 1


def _append_article_body(doc: LegalDoc, para: Para, meta: dict[str, Any]) -> None:
    body_text = meta.get("article_body", "")
    if not body_text:
        return
    doc.blocks.append(
        replace(
            para,
            text=collapse_whitespace(body_text),
            role="body",
            level=0,
            heading="",
            title="",
            kind="body",
            meta={},
            indent=0,
        )
    )


def parse_structure(
    paragraphs: Sequence[Para],
    title: str,
    lang: str = "ca",
    body_size: float = 10.0,
) -> LegalDoc:
    """L4: convierte párrafos en estructura jurídica explícita."""
    doc = LegalDoc(title=title or "Document")

    items: list[tuple[Para, str]] = []
    for para in paragraphs:
        for chunk in _split_inline_headings(para.text):
            items.append((para, chunk))

    numbered_articles = _detect_numbered_articles(items)
    article_numbers: set[int] = set()

    i = 0
    last_article: int | None = None
    prev_role = ""
    title_seen = False
    last_list_depth = 0
    last_list_kind = ""
    last_visual_indent = -1
    list_active = False
    while i < len(items):
        para, text = items[i]
        if para.kind == "table":
            # El bloque ya es Markdown: no se trocea ni se escapa.
            doc.blocks.append(
                replace(para, role="table", kind="table", level=0, heading="", title="")
            )
            prev_role = "table"
            i += 1
            continue
        if re.fullmatch(r"[-–—.,;:*_·•]+", text.strip()):
            i += 1
            continue
        if prev_role == "articulo":
            text = re.sub(r"^[-–—]\s+", "", text)
        probe = text.lstrip("([{«\"'“” ")
        if probe and probe != text and _is_any_legal_heading(probe):
            text = probe
        if len(text) == 1 and text.isalpha():
            i += 1
            continue
        role = "body"
        level = 0
        heading = text
        article_title = ""
        label = ""
        meta = dict(para.meta or {})
        kind = para.kind
        advance = 1
        indent = 0
        marker_kind = ""
        inferred_item = ""

        next_text = items[i + 1][1] if i + 1 < len(items) else ""
        heading_match = _match_document_title(text, title_seen)
        if heading_match is None:
            heading_match = _match_heading(text, prev_role, next_text)
        if heading_match is not None:
            role, level = heading_match.role, heading_match.level
            if heading_match.heading:
                heading = heading_match.heading
            if heading_match.clears_article:
                last_article = None
            if role == "title":
                title_seen = True
                if not doc.title or doc.title == "Document":
                    doc.title = heading
        else:
            lookup = _lookup_article(
                ArticleContext(
                    text=text,
                    paragraph=para,
                    index=i,
                    items=items,
                    numbered_articles=numbered_articles,
                    article_numbers=article_numbers,
                    last_article=last_article,
                    last_list_kind=last_list_kind,
                    body_size=body_size,
                )
            )
            if lookup is not None:
                article = _correct_article_sequence(lookup.article, last_article, text)
                role, level = "articulo", 4
                last_article = article.num
                article_numbers = set()
                inferred_item = lookup.inferred_item
                from_numbered = i in numbered_articles or bool(inferred_item)
                label = _article_label(article, lang)
                article_title, advance = _article_title_and_advance(
                    article, items, i, from_numbered
                )
                heading = label if not article_title else f"{label} {article_title}"
                meta["label"] = label
                meta["article_body"] = article.body
            elif _ARTICLE_RE.match(text):
                role = "body"  # referencia con decimal: no es encabezado
            elif _is_list_start(text) or _is_bare_list_marker(text):
                role = "item" if re.match(r"^[A-Za-z][.)]", text) else "apartat"
                kind = "list"
                indent, marker_kind = _list_depth(text, last_list_depth, last_list_kind)
                marker = _LIST_ITEM_RE.match(text)
                if marker and marker_kind == "numeric" and indent == 1:
                    digits = re.match(r"\d+", marker.group("marker"))
                    if digits:
                        article_numbers.add(int(digits.group(0)))
            elif para.kind == "heading":
                role = "subtitle"

        suffix, advance = _structural_title_suffix(text, role, items, i, advance)
        if suffix:
            text = f"{text.rstrip()} {suffix}"
            heading = text

        if role in HEADING_ROLES:
            kind = "heading"
            list_active = False
            last_list_depth = 0
            last_list_kind = ""
            indent = 0
        elif role in ("item", "apartat"):
            kind = "list"
            last_list_depth = indent
            last_list_kind = marker_kind or "bullet"
            last_visual_indent = para.visual_indent
            list_active = True
        else:
            kind = "body"
            if list_active and prev_role not in HEADING_ROLES:
                # La continuación se alinea con la sangría medida del ítem, no
                # con la profundidad deducida del marcador.
                indent = last_visual_indent if last_visual_indent >= 0 else last_list_depth
            else:
                indent = 0

        candidate = replace(
            para,
            text=heading if role == "articulo" else text,
            role=role,
            level=level,
            heading=heading,
            title=article_title,
            kind=kind,
            meta=meta,
            indent=indent,
        )

        if _is_duplicate_block(doc, candidate, role):
            prev_role = role
            i += advance
            continue

        _append_block(doc, candidate, role)
        if role == "articulo":
            _append_article_body(doc, para, meta)
        if role == "articulo" and inferred_item:
            # El párrafo que delató el artículo perdido sigue siendo su
            # primer apartado, con su numeración original.
            doc.blocks.append(
                replace(
                    para,
                    text=inferred_item,
                    role="apartat",
                    level=0,
                    heading="",
                    title="",
                    kind="list",
                    meta={},
                    indent=1,
                )
            )
            last_list_depth = 1
            last_list_kind = "numeric"
            list_active = True
            marker = _LIST_ITEM_RE.match(inferred_item)
            if marker:
                digits = re.match(r"\d+", marker.group("marker"))
                if digits:
                    article_numbers.add(int(digits.group(0)))

        prev_role = role
        i += advance

    return doc