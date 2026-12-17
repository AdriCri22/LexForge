"""Operaciones puras sobre cadenas: plegado de acentos, mayúsculas y espacios."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def fold_accents(text: str) -> str:
    """Elimina diacríticos y el punto medio catalán (para comparar, no para mostrar)."""
    text = unicodedata.normalize("NFD", text or "")
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("·", "")


def _upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / float(len(letters))


def _clean_token(text: str) -> str:
    text = text.replace("¢", "").replace("¤", "").replace("#", "")
    return text.replace("£–", "—").replace("£-", "-").replace("£", "")


_ZIPF_CACHE_SIZE = 4096


@lru_cache(maxsize=_ZIPF_CACHE_SIZE)
def _zipf(word: str, lang: str) -> float:
    """Frecuencia Zipf de una palabra; 0.0 si ``wordfreq`` no está disponible."""
    try:
        from wordfreq import zipf_frequency
        return float(zipf_frequency(word, lang))
    except Exception:
        return 0.0


def _zipf_max(word: str) -> float:
    """Frecuencia de la palabra en el idioma más probable (español o catalán)."""
    lowered = word.lower()
    return max(_zipf(lowered, "es"), _zipf(lowered, "ca"))
