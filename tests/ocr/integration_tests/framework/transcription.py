"""Comparación entre la salida del OCR y la transcripción de referencia.

El OCR devuelve líneas físicas; la transcripción guarda párrafos. Para
compararlas se pegan las líneas deshaciendo el corte por guion y se busca cada
línea esperada como secuencia contigua de palabras. Cuando una línea no
aparece, ``line_mismatches`` devuelve el tramo del OCR que más se le parece con
cada diferencia entre corchetes, para que el test señale las palabras exactas
que fallan.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class TextLine(Protocol):
    """Línea reconocida: a la comparación solo le hace falta el texto."""

    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class ReferenceLine:
    """Línea de la transcripción de referencia, con su número en el fichero."""

    number: int
    text: str = field(repr=False)


@dataclass(frozen=True)
class LineMismatch:
    """Línea esperada que no aparece y el tramo leído en su lugar.

    ``expected`` y ``found`` son extractos con la divergencia entre corchetes;
    ``∅`` marca el lado en el que no hay nada. Quedan fuera del ``repr`` porque
    el mensaje del test ya los muestra con su contexto.
    """

    line: ReferenceLine
    expected: str = field(repr=False)
    found: str = field(repr=False)


class TranscriptionComparator:
    """Lee transcripciones y busca en el OCR las líneas que no reproduce."""

    # Guiones, apóstrofos y comillas: el OCR no distingue la variante tipográfica.
    TYPOGRAPHY = str.maketrans(
        {"—": "-", "–": "-", "‐": "-", "\u00ad": "", "’": "'", "‘": "'", "“": '"', "”": '"'}
    )
    QUOTES = "\"'«»"
    # Palabras de contexto que se muestran a cada lado del tramo que diverge.
    CONTEXT = 6
    # Tope de palabras del tramo divergente: en una tabla el OCR puede colar una
    # línea entera y el mensaje dejaría de ser legible.
    MAX_MARKED = 8
    # Búsqueda de la ventana más parecida: inicios preseleccionados por palabras
    # compartidas y holgura de ancho/posición alrededor de cada uno (el OCR puede
    # partir o juntar palabras).
    CANDIDATE_STARTS = 8
    WIDTH_SLACK = 2
    # Parecido mínimo para que la ventana encontrada haga avanzar el cursor.
    MIN_WINDOW_RATIO = 0.5

    # Lectura de la transcripción -------------------------------------------

    @staticmethod
    def uncommented(path: Path) -> str:
        """Texto del fichero sin comentarios HTML, conservando los números de línea."""
        raw = path.read_text(encoding="utf-8").replace("\t", "    ")
        return re.sub(r"(?s)<!--.*?-->", lambda match: "\n" * match.group().count("\n"), raw)

    @staticmethod
    def read_expected(path: Path) -> list[ReferenceLine]:
        """Líneas de la transcripción, sin comentarios ni líneas vacías."""
        text = re.sub(r"(?s)<!--.*?-->", "", path.read_text(encoding="utf-8"))
        return [
            ReferenceLine(number, line.lstrip(" "))
            for number, line in enumerate(text.splitlines(), start=1)
            if line.strip()
        ]

    # Normalización -----------------------------------------------------------

    @classmethod
    def normalize(cls, text: str) -> str:
        text = unicodedata.normalize("NFC", text).translate(cls.TYPOGRAPHY)
        text = re.sub(r"(?:\.\s*){2,}", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def tokens(cls, text: str) -> list[str]:
        stripped = [token.strip(cls.QUOTES) for token in cls.normalize(text).split(" ")]
        return [token for token in stripped if token]

    @staticmethod
    def folded(word: str) -> str:
        decomposed = unicodedata.normalize("NFD", word.lower())
        return "".join(char for char in decomposed if char.isalnum())

    @staticmethod
    def flatten(lines: Iterable[TextLine]) -> str:
        """Une las líneas físicas deshaciendo el corte por guion."""
        text = ""
        for line in lines:
            fragment = line.text.strip()
            if not fragment:
                continue
            if text.endswith(("-", "‐", "–")) and fragment[:1].islower():
                text = text[:-1] + fragment
            else:
                text = f"{text} {fragment}".strip()
        return text

    # Búsqueda ------------------------------------------------------------------

    @staticmethod
    def contains_run(haystack: Sequence[str], needle: Sequence[str]) -> bool:
        size = len(needle)
        return any(
            list(haystack[index : index + size]) == list(needle)
            for index in range(len(haystack) - size + 1)
        )

    @classmethod
    def line_mismatches(
        cls, expected: Sequence[ReferenceLine], lines: Iterable[TextLine]
    ) -> list[LineMismatch]:
        """Líneas esperadas que no aparecen, con el tramo del OCR que más se parece.

        La transcripción y el OCR van en el mismo orden, así que las coincidencias
        exactas se buscan con un cursor: sin él, una línea cuyo final se repite (los
        ítems de una lista) se alinearía con el ítem equivocado.

        Cuando una línea no aparece, el tramo del OCR se busca en **todo** el texto
        (la ventana más parecida, prefiriendo la que sigue al cursor).
        """
        haystack = cls.tokens(cls.flatten(lines))
        mismatches: list[LineMismatch] = []
        cursor = 0
        for line in expected:
            needle = cls.tokens(line.text)
            found_at = cls._find_run(haystack, needle, cursor)
            if found_at is not None:
                cursor = found_at + len(needle)
                continue
            if cls.contains_run(haystack, needle):
                continue
            window, ratio = cls.best_window(needle, haystack, cursor)
            if ratio >= cls.MIN_WINDOW_RATIO:
                cursor = max(cursor, window[1])
            found = haystack[window[0] : window[1]] if ratio > 0 else []
            expected_text, found_text = cls._marked_pair(needle, found)
            mismatches.append(LineMismatch(line=line, expected=expected_text, found=found_text))
        return mismatches

    @staticmethod
    def _find_run(haystack: Sequence[str], needle: Sequence[str], cursor: int) -> int | None:
        """Primera aparición contigua de ``needle`` a partir de ``cursor``."""
        size = len(needle)
        for index in range(cursor, len(haystack) - size + 1):
            if list(haystack[index : index + size]) == list(needle):
                return index
        return None

    @classmethod
    def best_window(
        cls, needle: Sequence[str], haystack: Sequence[str], cursor: int = 0
    ) -> tuple[tuple[int, int], float]:
        """Tramo ``[inicio, fin)`` del OCR que más se parece a ``needle``.

        Primero se preseleccionan inicios por palabras compartidas (sin tildes ni
        puntuación, para que ``potencia`` cuente para ``potència``); después se
        afina con ``difflib`` probando anchos parecidos al de la línea. Entre dos
        ventanas casi igual de parecidas gana la que no queda antes del cursor.
        """
        size = len(needle)
        if not size or not haystack:
            return (0, 0), 0.0
        wanted = Counter(cls.folded(word) for word in needle)
        folded = [cls.folded(word) for word in haystack]
        scores = []
        for start in range(len(haystack)):
            window = Counter(folded[start : start + size])
            scores.append((sum((window & wanted).values()), start))
        candidates = [start for _, start in sorted(scores, reverse=True)[: cls.CANDIDATE_STARTS]]
        folded_needle = [cls.folded(word) for word in needle]
        best, best_key = (0, 0), (-1.0, 0)
        for start in candidates:
            for delta in range(-cls.WIDTH_SLACK, cls.WIDTH_SLACK + 1):
                for shift in range(-cls.WIDTH_SLACK, cls.WIDTH_SLACK + 1):
                    first = max(0, start + shift)
                    last = min(len(haystack), first + size + delta)
                    if last <= first:
                        continue
                    ratio = difflib.SequenceMatcher(
                        None, folded_needle, folded[first:last], autojunk=False
                    ).ratio()
                    # Desempate: preferir lo que sigue al cursor.
                    key = (round(ratio, 2), 1 if first >= cursor - size else 0)
                    if key > best_key:
                        best, best_key = (first, last), key
        return best, best_key[0]

    @classmethod
    def _marked_pair(cls, expected: Sequence[str], found: Sequence[str]) -> tuple[str, str]:
        """Las dos lecturas con **cada** tramo distinto entre corchetes.

        Los tramos iguales largos se acortan con ``…`` para que el mensaje siga
        siendo legible en párrafos de ochenta palabras.
        """
        opcodes = difflib.SequenceMatcher(
            None, list(expected), list(found), autojunk=False
        ).get_opcodes()
        left: list[str] = []
        right: list[str] = []
        for index, (tag, i1, i2, j1, j2) in enumerate(opcodes):
            if tag == "equal":
                same = list(expected[i1:i2])
                head = index > 0
                tail = index < len(opcodes) - 1
                if len(same) > 2 * cls.CONTEXT + 1:
                    kept = (
                        (same[: cls.CONTEXT] if head else [])
                        + ["…"]
                        + (same[-cls.CONTEXT :] if tail else [])
                    )
                else:
                    kept = same
                left.extend(kept)
                right.extend(kept)
                continue
            left.append(cls._bracket(expected[i1:i2]))
            right.append(cls._bracket(found[j1:j2]))
        return " ".join(left), " ".join(right)

    @classmethod
    def _bracket(cls, words: Sequence[str]) -> str:
        marked = list(words)
        if len(marked) > cls.MAX_MARKED:
            marked = [*marked[: cls.MAX_MARKED], "…"]
        return f"[{' '.join(marked) or '∅'}]"
