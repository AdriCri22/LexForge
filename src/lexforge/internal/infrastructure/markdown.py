"""Adaptador de salida: render de un ``LegalDoc`` a Markdown.

Presentador del conversor: traduce la estructura jurídica al artefacto que
consume el usuario, con escapado y estilos configurables.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from lexforge.internal.domain.models import HEADING_ROLES, LegalDoc, Para
from lexforge.internal.domain.text import collapse_whitespace


def _escape_body(text: str) -> str:
    t = collapse_whitespace(text)
    if re.match(r"^(?:#{1,6}\s|>\s|[-+*]\s)", t) or re.fullmatch(r"[-*_]{3,}", t):
        t = "\\" + t
    return t


def _escape_heading(text: str) -> str:
    return collapse_whitespace(text).lstrip("#").strip()


def _effective_indent(para: Para) -> int:
    """Nivel de sangría para el render: el medido manda sobre el deducido."""
    return para.visual_indent if para.visual_indent >= 0 else para.indent


def _render_indent(para: Para) -> str:
    depth = max(0, _effective_indent(para))
    if para.visual_indent < 0 and (
        para.role in ("item", "apartat") or para.kind == "list"
    ):
        depth = max(1, depth)
    return "   " * min(4, depth)


def _render_plain_block(para: Para, text: str, prefix: str) -> list[str]:
    if para.role == "articulo":
        label = para.meta.get("label") or text.split(" ")[0]
        block = [_escape_body(label)]
        if para.title:
            block.append(_escape_body(para.title))
        return block
    if para.role in HEADING_ROLES and para.level:
        return [_escape_body(text)]
    return [prefix + _escape_body(para.text)]


def _render_heading_block(para: Para, text: str, prefix: str) -> str:
    if para.role in HEADING_ROLES and para.level:
        return "#" * min(6, para.level) + " " + _escape_heading(text)
    if para.role in ("subtitle",) or (para.kind == "heading" and not para.level):
        return prefix + "**" + _escape_body(para.text).strip("*") + "**"
    return prefix + _escape_body(para.text)


def _collapse_blank_lines(lines: Sequence[str]) -> list[str]:
    result: list[str] = []
    for line in lines:
        if line or (result and result[-1]):
            result.append(line)
    while result and not result[-1]:
        del result[-1]
    return result


def render_markdown(
    doc: LegalDoc,
    style: str = "headings",
    page_markers: bool = False,
) -> str:
    lines: list[str] = []
    title = _escape_heading(doc.title or "Document")
    lines.append(f"# {title}" if style == "headings" else title)
    lines.append("")
    last_page: int | None = None
    last_role = ""

    for para in doc.blocks:
        if para.role == "title":
            continue
        if page_markers and para.page != last_page:
            lines.append(f"<!-- pdf page {para.page + 1} -->")
            last_page = para.page

        text = (para.heading or para.text).strip()
        if not text:
            continue

        if (
            lines and lines[-1] == ""
            and para.role in ("item", "apartat")
            and (last_role in ("item", "apartat") or _effective_indent(para) > 1)
        ):
            del lines[-1]

        if para.role == "table":
            lines.append(para.text)
            lines.append("")
            last_role = "table"
            continue

        prefix = _render_indent(para)

        if style == "plain":
            lines.extend(_render_plain_block(para, text, prefix))
            lines.append("")
            last_role = para.role
            continue

        lines.append(_render_heading_block(para, text, prefix))
        lines.append("")
        last_role = para.role

    return "\n".join(_collapse_blank_lines(lines)) + "\n"


class MarkdownRenderer:
    """Implementa el puerto ``Renderer`` con el estilo configurado."""

    def __init__(self, style: str = "headings", page_markers: bool = False) -> None:
        self._style: str = style
        self._page_markers: bool = page_markers

    def render(self, document: LegalDoc) -> str:
        return render_markdown(document, self._style, self._page_markers)