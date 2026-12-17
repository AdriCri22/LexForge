"""Informe tipado de una conversión.

Sustituye al diccionario de claves mágicas: los consumidores leen atributos y
la serialización se hace con ``dataclasses.asdict`` desde el adaptador.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversionReport:
    """Métricas y avisos de las capas que han intervenido en la conversión."""

    source: str = ""
    output: str = ""
    pages: int = 0
    hyphen_joins: int = 0
    removed_header_lines: int = 0
    removed_footer_lines: int = 0
    removed_stamp_lines: int = 0
    removed_margin_lines: int = 0
    removed_index_pages: int = 0
    removed_tail_index: bool = False
    trimmed_to_target: bool = False
    target_match: float = 0.0
    target_start: int = -1
    target_end: int = 0
    language: str = ""
    language_confidence: float = 0.0
    title: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    output_chars: int = 0
    warnings: list[str] = field(default_factory=list)
