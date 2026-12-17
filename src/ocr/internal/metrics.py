"""Métricas de calidad del OCR frente a una transcripción de referencia.

Resultados por imagen:

* **CER**: errores de carácter (distancia de Levenshtein) entre caracteres de
  referencia.
* **WER**: lo mismo sobre palabras.
* **Tasa de error de acentos**: de los caracteres con diacrítico de la
  referencia (``à é í ò ú ï ü ç ·``), qué fracción no se lee exactamente igual.
  Es la métrica que decide si el diccionario catalán se puede retirar, porque
  ``potencia``/``potència`` cuenta casi nada en el CER y mucho aquí.
* **Tipos de error**: palabras omitidas, añadidas o sustituidas, y ediciones
  que solo cambian puntuación o guiones. No corrigen el texto; separan los
  errores de lectura de los de estructura o tipografía.

El texto se normaliza antes de comparar: tipografía (rayas, comillas), puntos
guía y espacios, y se deshace el corte de palabra por guion al final de línea.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from rapidfuzz.distance import Levenshtein

DIACRITICS = frozenset("àèéíòóúïüçÀÈÉÍÒÓÚÏÜÇ·")
_HYPHENS = ("-", "\u2010", "\u2011", "\u2013", "\u2014", "\u00ad")
_TYPOGRAPHY = str.maketrans(
    {"—": "-", "–": "-", "‐": "-", "\u00ad": "", "’": "'", "‘": "'", "“": '"', "”": '"'}
)


def fold_char(char: str) -> str:
    """Letra base de un carácter con diacrítico (``è`` → ``e``)."""
    decomposed = unicodedata.normalize("NFD", char)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower()


def _is_hyphen(char: str) -> bool:
    return char in _HYPHENS


def _is_punctuation(char: str) -> bool:
    return (
        bool(char)
        and char not in DIACRITICS
        and unicodedata.category(char).startswith("P")
    )


def _is_separator(char: str) -> bool:
    return bool(char) and (char.isspace() or _is_punctuation(char))


def join_lines(lines: Iterable[str]) -> str:
    """Une líneas físicas deshaciendo el corte de palabra por guion."""
    text = ""
    for raw in lines:
        fragment = raw.strip()
        if not fragment:
            continue
        if text.endswith(_HYPHENS) and fragment[:1].islower():
            text = text[:-1] + fragment
        else:
            text = f"{text} {fragment}".strip()
    return text


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_TYPOGRAPHY)
    text = re.sub(r"(?:\.\s*){2,}", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class TextMetrics:
    """Resultado de comparar una lectura con su referencia."""

    ref_chars: int
    ref_words: int
    char_errors: int
    word_errors: int
    accent_total: int
    accent_errors: int
    accent_only_errors: int
    spurious_accents: int
    word_omissions: int
    word_additions: int
    word_substitutions: int
    punctuation_errors: int
    hyphen_errors: int

    @property
    def cer(self) -> float:
        return self.char_errors / self.ref_chars if self.ref_chars else 0.0

    @property
    def wer(self) -> float:
        return self.word_errors / self.ref_words if self.ref_words else 0.0

    @property
    def accent_error_rate(self) -> float:
        return self.accent_errors / self.accent_total if self.accent_total else 0.0

    def as_dict(self) -> dict[str, float | int]:
        data: dict[str, float | int] = dict(asdict(self))
        data.update(
            cer=round(self.cer, 4),
            wer=round(self.wer, 4),
            accent_error_rate=round(self.accent_error_rate, 4),
        )
        return data


def _word_errors(ref_words: Sequence[str], hyp_words: Sequence[str]) -> tuple[int, int, int]:
    """``(omitidas, añadidas, sustituidas)`` según la alineación de palabras."""
    omissions = additions = substitutions = 0
    for op in Levenshtein.editops(ref_words, hyp_words):
        if op.tag == "delete":
            omissions += 1
        elif op.tag == "insert":
            additions += 1
        else:
            substitutions += 1
    return omissions, additions, substitutions


def score_text(reference: str, hypothesis: str) -> TextMetrics:
    """CER, WER, acentos y tipos de error entre dos textos ya unidos en una cadena."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_words = ref.split(" ") if ref else []
    hyp_words = hyp.split(" ") if hyp else []

    accent_total = sum(1 for char in ref if char in DIACRITICS)
    accent_errors = accent_only = spurious = 0
    punctuation_errors = hyphen_errors = 0
    for op in Levenshtein.editops(ref, hyp):
        if op.tag == "insert":
            inserted = hyp[op.dest_pos]
            spurious += inserted in DIACRITICS
            if _is_separator(inserted):
                if _is_hyphen(inserted):
                    hyphen_errors += 1
                else:
                    punctuation_errors += 1
        elif op.tag == "delete":
            deleted = ref[op.src_pos]
            if _is_separator(deleted):
                if _is_hyphen(deleted):
                    hyphen_errors += 1
                else:
                    punctuation_errors += 1
        else:
            wrong = ref[op.src_pos]
            right = hyp[op.dest_pos]
            if wrong in DIACRITICS:
                accent_errors += 1
                if fold_char(wrong) == fold_char(right):
                    accent_only += 1
            elif right in DIACRITICS:
                spurious += 1
            if _is_separator(wrong) and _is_separator(right):
                if _is_hyphen(wrong) or _is_hyphen(right):
                    hyphen_errors += 1
                else:
                    punctuation_errors += 1

    omissions, additions, substitutions = _word_errors(ref_words, hyp_words)
    return TextMetrics(
        ref_chars=len(ref),
        ref_words=len(ref_words),
        char_errors=Levenshtein.distance(ref, hyp),
        word_errors=Levenshtein.distance(ref_words, hyp_words),
        accent_total=accent_total,
        accent_errors=accent_errors,
        accent_only_errors=accent_only,
        spurious_accents=spurious,
        word_omissions=omissions,
        word_additions=additions,
        word_substitutions=substitutions,
        punctuation_errors=punctuation_errors,
        hyphen_errors=hyphen_errors,
    )


def score_lines(reference: Sequence[str], hypothesis: Sequence[str]) -> TextMetrics:
    """Como :func:`score_text`, partiendo de líneas físicas."""
    return score_text(join_lines(reference), join_lines(hypothesis))


def aggregate(items: Iterable[TextMetrics]) -> TextMetrics:
    """Media ponderada (micro): suma de errores entre suma de referencias."""
    total = list(items)
    return TextMetrics(
        ref_chars=sum(m.ref_chars for m in total),
        ref_words=sum(m.ref_words for m in total),
        char_errors=sum(m.char_errors for m in total),
        word_errors=sum(m.word_errors for m in total),
        accent_total=sum(m.accent_total for m in total),
        accent_errors=sum(m.accent_errors for m in total),
        accent_only_errors=sum(m.accent_only_errors for m in total),
        spurious_accents=sum(m.spurious_accents for m in total),
        word_omissions=sum(m.word_omissions for m in total),
        word_additions=sum(m.word_additions for m in total),
        word_substitutions=sum(m.word_substitutions for m in total),
        punctuation_errors=sum(m.punctuation_errors for m in total),
        hyphen_errors=sum(m.hyphen_errors for m in total),
    )
