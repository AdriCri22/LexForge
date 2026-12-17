"""Título del documento, recorte de índices finales y selección del anuncio."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

from lexforge.internal.domain.headings import _looks_municipality
from lexforge.internal.domain.models import Para, RawPage
from lexforge.internal.domain.patterns import _DOC_TITLE_RE
from lexforge.internal.domain.text import (
    _upper_ratio,
    collapse_whitespace,
    fold_accents,
)


def document_body_size(pages: Sequence[RawPage]) -> float:
    counter: Counter[float] = Counter()
    for page in pages:
        for line in page.lines():
            if line.size > 0:
                counter[round(line.size * 2) / 2.0] += max(1, len(line.text))
    if not counter:
        return 10.0
    return float(counter.most_common(1)[0][0])


def _clean_meta_title(value: Any) -> str:
    if not value:
        return ""
    title = collapse_whitespace(str(value))
    title = re.sub(r"(?i)^microsoft\s+word\s*[-–]\s*", "", title)
    title = re.sub(r"(?i)\.(?:pdf|docx?|rtf)$", "", title)
    title = title.strip(" \"'“”«»")
    if len(title) < 4:
        return ""
    if title.lower() in {"untitled", "document", "documento", "sin titulo", "sense titol"}:
        return ""
    if re.fullmatch(r"[\d\W_]+", title):
        return ""
    return title


def choose_title(metadata_title: Any, stem: str, paragraphs: Sequence[Para]) -> str:
    meta = _clean_meta_title(metadata_title)
    if meta:
        return meta
    stem_tokens = set(re.findall(r"[a-zà-ÿ]{3,}", fold_accents((stem or "").lower())))
    stem_norm = " ".join(re.findall(r"[a-z0-9]+", fold_accents((stem or "").lower())))
    candidates: list[tuple[float, int, str, float]] = []
    for position, para in enumerate(paragraphs[:80]):
        text = para.text.strip()
        if (
            _DOC_TITLE_RE.match(text)
            and _upper_ratio(text) >= 0.55
            and len(text) >= 18
        ):
            tokens = set(re.findall(r"[a-zà-ÿ]{3,}", fold_accents(text.lower())))
            overlap = len(stem_tokens & tokens)
            text_norm = " ".join(re.findall(r"[a-z0-9]+", fold_accents(text.lower())))
            similarity = SequenceMatcher(None, stem_norm, text_norm).ratio()
            candidates.append(
                (overlap + similarity * 3.0, -position, text.rstrip("."), similarity)
            )
    if candidates:
        candidates.sort(reverse=True)
        _, _, text, similarity = candidates[0]
        if similarity >= 0.80 and stem:
            # El nombre del fichero corrige erratas del OCR en el título.
            return stem.upper() if _upper_ratio(text) >= 0.70 else stem
        return text
    return stem or "Document"


def trim_tail_index(paragraphs: Sequence[Para]) -> tuple[list[Para], bool]:
    """Elimina un índice analítico/onomástico situado al final del documento."""
    pattern = re.compile(
        r"^\s*(ÍNDICE ANALÍTICO|ÍNDICE ONOMÁSTICO|ÍNDICE DE MATERIAS|"
        r"ÍNDICE ALFABÉTICO|ANALYTICAL INDEX)\b",
        re.IGNORECASE,
    )
    if not paragraphs:
        return list(paragraphs), False
    start = int(len(paragraphs) * 0.30)
    for index in range(start, len(paragraphs)):
        text = paragraphs[index].text.strip()
        if len(text) <= 90 and pattern.match(text):
            return list(paragraphs[:index]), True
    return list(paragraphs), False


_ANNOUNCE_STOP_RE = re.compile(
    r"^(?:ANUNCI|ANUNCIO|EDICTE|EDICTO|NOTIFICACI[OÓ]|NOTIFICACI[OÓ]N|"
    r"CONVOCAT[OÒ]RIA|CONVOCATORIA|SUBHASTA|SUBASTA|"
    r"ESTAT\s+DE\s+DESPESES|ESTAT\s+D'INGRESSOS|PLANTILLA\s+DE\s+PERSONAL|"
    r"PRESSUPOST(?:OS)?|RESUM)\b[.:]?$",
    re.IGNORECASE,
)


_STEM_STOPWORDS = {
    "de", "del", "dels", "la", "les", "el", "els", "lo", "los", "las",
    "i", "y", "per", "amb", "con", "sobre", "d", "l", "a", "en",
}


def _significant_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", fold_accents((text or "").lower()))
    return {t for t in tokens if len(t) >= 4 and t not in _STEM_STOPWORDS}


def select_target_announcement(
    paragraphs: Sequence[Para], stem: str
) -> tuple[list[Para], dict[str, Any]]:
    """Recorta anuncios ajenos en publicaciones con varios documentos.

    Si el nombre del fichero identifica con claridad un documento dentro de la
    página (por ejemplo, un anuncio del BOPB), se descarta todo lo anterior a
    su inicio y se corta al llegar al siguiente anuncio o cuadro presupuestario.
    """
    meta: dict[str, Any] = {"trimmed_to_target": False}
    wanted = _significant_tokens(stem)
    if len(wanted) < 2 or not paragraphs:
        return list(paragraphs), meta

    start = -1
    best_score = 0.0
    title_index = -1
    for index in range(min(len(paragraphs), 80)):
        found = _significant_tokens(paragraphs[index].text)
        score = len(wanted & found) / float(len(wanted))
        if score >= 0.6 and score > best_score:
            best_score = score
            start = index
            title_index = index
    if start < 0:
        return list(paragraphs), meta

    # Incluir la cabecera del anuncio ("Badalona / ANUNCI") que precede al título.
    for index in range(start - 1, max(-1, start - 13), -1):
        text = paragraphs[index].text.strip()
        if _ANNOUNCE_STOP_RE.match(text):
            if index > 0 and _looks_municipality(paragraphs[index - 1].text.strip()):
                start = index - 1
            else:
                start = index
            break

    end = len(paragraphs)
    # Empezar a buscar el final después del título: si no, el propio "ANUNCI"
    # inicial del documento se confunde con el anuncio siguiente.
    for index in range(max(start + 1, title_index + 1), len(paragraphs)):
        text = paragraphs[index].text.strip()
        if _ANNOUNCE_STOP_RE.match(text):
            end = index
            if index - 1 > start and _looks_municipality(paragraphs[index - 1].text.strip()):
                end = index - 1
            break
    if end - start < 3:
        end = len(paragraphs)

    meta.update(
        {
            "trimmed_to_target": start > 0 or end < len(paragraphs),
            "target_match": round(best_score, 2),
            "target_start": start,
            "target_end": end,
        }
    )
    return list(paragraphs[start:end]), meta