"""Reconocimiento de encabezados de artículo: número, título y continuaciones."""

from __future__ import annotations

import re
from dataclasses import replace

from lexforge.internal.domain.models import ArticleMatch
from lexforge.internal.domain.patterns import (
    _ARTICLE_BROKEN_RE,
    _ARTICLE_RE,
    _ORDINAL_FOLDED,
    _ORDINAL_TENS,
    _ORDINAL_UNITS,
    _WORD_ARTICLE_RE,
)
from lexforge.internal.domain.text import _upper_ratio, fold_accents

_MAX_ARTICLE_TITLE_WORDS = 8


_OCR_DIGIT_CONFUSIONS = {
    ("0", "9"), ("9", "0"),
    ("0", "8"), ("8", "0"),
    ("1", "7"), ("7", "1"),
    ("5", "6"), ("6", "5"),
    ("3", "8"), ("8", "3"),
}


def _word_article_number(text: str) -> tuple[int, str] | None:
    """Reconoce 'Artículo tercero.' y devuelve (3, resto). None si no aplica."""
    match = _WORD_ARTICLE_RE.match(text)
    if not match:
        return None
    chunk = match.group("chunk")
    tokens = re.findall(r"[A-Za-zÀ-ÿ·-]+", chunk)
    if not tokens or tokens[0][:1].isdigit():
        return None
    for size in (3, 2, 1):
        if len(tokens) < size:
            continue
        key = fold_accents(" ".join(tokens[:size]).lower())
        number = _ORDINAL_FOLDED.get(key)
        if number is None and size == 2:
            tens = _ORDINAL_TENS.get(fold_accents(tokens[0].lower()))
            unit = _ORDINAL_UNITS.get(fold_accents(tokens[1].lower()))
            if tens is not None and unit is not None:
                number = tens + unit
        if number is None:
            continue
        position = chunk.find(tokens[size - 1]) + len(tokens[size - 1])
        rest = chunk[position:].lstrip(" .:-–—")
        return number, rest
    return None


def _looks_word_article(text: str) -> bool:
    return _word_article_number(text) is not None


def _is_article_heading_shape(text: str) -> bool:
    """Artículo con mayúscula inicial ("Artículo 5."); descarta referencias
    en minúscula dentro de una frase ("... en el artículo 5.")."""
    stripped = text.lstrip("([{«\"'“” ")
    if not stripped or not stripped[0].isupper():
        return False
    return bool(
        _ARTICLE_RE.match(stripped)
        or _ARTICLE_BROKEN_RE.match(stripped)
        or _looks_word_article(stripped)
    )


def _correct_article_sequence(
    article: ArticleMatch, last_article: int | None, raw_text: str
) -> ArticleMatch:
    """Corrige cifras de artículo que el OCR confunde con el ordinal.

    En series ordinales ("ARTICLE 9è,", "ARTICLE 10è,") el OCR puede leer
    "98" y "19". Solo se corrige un salto ascendente en un encabezado sin
    título y cuando la cifra difiere de la esperada por una confusión típica
    de dígitos (0↔9, 0↔8) o por un dígito sobrante al final.
    """
    if last_article is None or article.num == last_article + 1:
        return article
    if article.sub or article.suf:
        return article
    if article.title or len(raw_text.strip()) > 22:
        return article
    if article.body and not re.fullmatch(r"[.,;:\-–—]*", article.body or ""):
        return article
    expected = last_article + 1
    observed, wanted = str(article.num), str(expected)
    pair: tuple[str, str] | None = None
    fixable = False
    if len(observed) == len(wanted) + 1 and observed[:-1] == wanted:
        fixable = True
    elif len(observed) == len(wanted):
        differences = [(a, b) for a, b in zip(observed, wanted) if a != b]
        if len(differences) == 1 and article.num - expected >= 8:
            # Solo saltos grandes ("19" por "10"); un 66 tras 65 es una
            # numeración real, no una confusión.
            pair = differences[0]
            fixable = pair in _OCR_DIGIT_CONFUSIONS
    if not fixable:
        return article
    return replace(article, num=expected)


def _clean_article_title(title: str) -> str:
    title = title.strip()
    if not title:
        return ""
    if title.isupper() or _upper_ratio(title) >= 0.80:
        return title.rstrip(".")
    return title


def _looks_title_like(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if _upper_ratio(text) >= 0.60:
        return True
    if len(text) > 40 and re.search(r"\b(?:que|qual|quals|què)\b", text.lower()):
        return False  # cláusula, no título
    words = text.split()
    return (
        len(text) <= 60
        and len(words) <= 8
        and text[0].isupper()
        and not text.endswith((":", ";"))
    )


def _match_article(text: str, last_article: int | None) -> ArticleMatch | None:
    stripped = text.lstrip("([{«\"'“” ")
    if stripped[:1].islower():
        return None  # "... en el artículo 5.": referencia, no encabezado
    broken = _ARTICLE_BROKEN_RE.match(stripped)
    if broken and last_article is not None:
        rest = re.sub(r"^[-–—]\s*", "", (broken.group("rest") or "").strip())
        if rest and rest[:1].isupper() and _looks_title_like(rest):
            return ArticleMatch(last_article + 1, "", rest, "")
        return ArticleMatch(last_article + 1, "", "", rest)  # "Art. /.- El texto..."
    # Encabezado sin cifra legible: "ARTICLE Ze." (7è), "ARTICLE $7è." (67è).
    # La serie es secuencial, así que el número es el siguiente.
    odd = re.match(
        r"^\s*art(?:icle|ículo)?\s*[.,:]?\s+(?!\d)(?P<token>[^\s]{1,4})\s*[.,;:]?\s*$",
        stripped,
        re.IGNORECASE,
    )
    if odd and last_article is not None:
        return ArticleMatch(last_article + 1, "", "", "")
    match = _ARTICLE_RE.match(text)
    if not match:
        word_match = _word_article_number(text)
        if word_match is None:
            return None
        num, rest = word_match
        rest = rest.strip()
        # "Artículo tercero de la Ley...": referencia, no título.
        if rest and not _looks_title_like(rest) and not rest[:1].isupper():
            return None
        title = rest if rest else ""
        return ArticleMatch(num, "", title, "")
    num = int(match.group("num"))
    sub = (match.group("sub") or "").strip()
    suffix = (match.group("suf") or "").strip()
    if last_article is not None and num > last_article + 20 and num > 99:
        # "Article 490" tras el 48 suele ser un 49 mal reconocido.
        corrected = None
        for candidate in (num // 10, num % 100, num // 100):
            if last_article < candidate <= last_article + 5:
                corrected = candidate
                break
        if corrected is None:
            return None
        num = corrected
    rest = (match.group("rest") or "").strip()
    rest = re.sub(r"^[-–—]\s*", "", rest)
    # Ordinal catalán/castellano tras la cifra: "ARTICLE 6è.", "Art. 4t", "Artículo 5º".
    ordinal_suffix = re.match(
        r"^(?:r|n|t|è|é|e|€|º|ª)(?=[.,;:]|\s|$)\s*[.,;:]?\s*(.*)$",
        rest,
    )
    if ordinal_suffix:
        rest = ordinal_suffix.group(1).strip()
    if re.match(r"^(?:Pr\.?|Par\.?|P[áà]rraf|Apartat|Apartado)\b", rest, re.IGNORECASE):
        return None  # "Art. 17 Pr. 2 i 3...": referencia, no encabezado
    if rest[:1].isdigit():
        # "Art. 82. 1.El pas...": encabezado con el cuerpo en la misma línea.
        inline = re.match(r"^\d{1,3}(?:\.\d{1,3})*[.)]?\s*(?P<after>.*)$", rest)
        after = (inline.group("after") or "") if inline else ""
        if (
            after[:1].isupper()
            and not re.match(r"^(?:del|de\s+la|de\s+el|bis|ter|quater)\b", after, re.IGNORECASE)
        ):
            return ArticleMatch(num, suffix, "", after, sub)
        return None  # "Art. 65.1 del Reglament": referencia, no título
    if not rest:
        return ArticleMatch(num, suffix, "", "", sub)
    if _looks_title_like(rest):
        return ArticleMatch(num, suffix, rest, "", sub)
    continues = last_article is None or num >= last_article
    if continues:
        return ArticleMatch(num, suffix, "", rest, sub)
    return None


def _looks_like_restarted_article(
    text: str,
    last_article: int | None,
    article_numbers: set[int],
    last_marker_kind: str,
    gap: float,
    body_size: float,
) -> str | None:
    """Detecta un artículo cuyo encabezado no reconoció el OCR.

    Si dentro de un artículo ya aparecieron los apartados 1, 2... y vuelve a
    empezar un ``1.`` tras un salto de párrafo grande, es que había un
    encabezado que se perdió (pasa en Neteja, art. 56: el original lo lleva
    impreso y subrayado). Se exige que el marcador anterior sea numérico y que
    el salto sea claramente mayor que el interlineado, para no confundir las
    listas anidadas de un mismo artículo.
    """
    if last_article is None or last_marker_kind != "numeric":
        return None
    if not article_numbers or 1 not in article_numbers or max(article_numbers) < 2:
        return None
    if gap < body_size * 1.5:
        return None
    match = re.match(r"^\s*1\s*[.)]?\s*[-–—]?\s+(?P<rest>\S.*)$", text.strip())
    if not match:
        return None
    rest = match.group("rest").strip()
    if not rest[:1].isupper():
        return None
    return rest


def _starts_like_article(text: str) -> bool:
    """¿El texto empieza por la palabra "Artículo/Article/Art."?"""
    return bool(re.match(r"^\s*art(?:icle|ículo)?\b", text, re.IGNORECASE))