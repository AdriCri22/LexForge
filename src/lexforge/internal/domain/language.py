"""Detección de idioma (español o catalán) a partir de pistas ortográficas.

Es una regla de dominio pura: no importa librerías externas ni muta estado
global, así que la conversión es determinista y testeable en aislamiento.
"""

from __future__ import annotations

import re
from collections import Counter

from lexforge.internal.domain.text import fold_accents

SAMPLE_CHARS = 12000

_CA_MARKERS = {
    "els", "les", "dels", "amb", "aquesta", "aquest", "aquests", "aquestes",
    "però", "perquè", "també", "doncs", "per tal", "caldrà", "ordenança",
}

_ES_MARKERS = {
    "los", "las", "del", "con", "esta", "este", "estos", "estas", "para",
    "por", "también", "pero", "según", "deberá", "ordenanza",
}


def detect_language(text: str) -> tuple[str, float]:
    """Detecta ca/es con confianza a partir de pistas ortográficas."""
    sample = (text or "")[:SAMPLE_CHARS]
    catalan_clues = (
        sample.count("ç") + sample.count("l·l") + sample.count("à")
        + sample.count("è") + sample.count("ò")
    )
    spanish_clues = sample.count("ñ") + sample.count("¿") + sample.count("¡")
    if catalan_clues and not spanish_clues:
        return "ca", min(0.99, 0.60 + catalan_clues / 100.0)
    if spanish_clues and not catalan_clues:
        return "es", min(0.99, 0.60 + spanish_clues / 100.0)
    tokens = re.findall(r"[a-zà-ÿ]+", fold_accents(sample.lower()))
    counts = Counter(tokens)
    ca = sum(counts.get(word) or 0 for word in _CA_MARKERS)
    es = sum(counts.get(word) or 0 for word in _ES_MARKERS)
    total = ca + es
    if total == 0:
        return "es", 0.0
    if es > ca:
        return "es", es / float(total)
    return "ca", ca / float(total)