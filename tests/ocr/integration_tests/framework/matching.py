"""Emparejamiento de líneas de la transcripción con líneas o párrafos del OCR."""

from __future__ import annotations

import difflib
import unicodedata
from collections.abc import Sequence

from framework.transcription import TranscriptionComparator


class LineMatcher:
    """Busca, para cada línea de la transcripción, el elemento del OCR que empieza igual.

    Se comparan las primeras ``MATCH_WORDS`` palabras sin tildes, mayúsculas ni
    puntuación, con un parecido mínimo de ``MIN_MATCH_RATIO`` para tolerar
    errores de lectura. Se busca en orden a partir de la última pareja
    (``cursor``) y después desde el principio.
    """

    MATCH_WORDS = 6
    MIN_MATCH_RATIO = 0.75
    PREVIEW_WORDS = 8

    @staticmethod
    def fold(text: str) -> list[str]:
        folded = []
        for word in TranscriptionComparator.tokens(text):
            plain = "".join(
                char for char in unicodedata.normalize("NFD", word.lower()) if char.isalnum()
            )
            if plain:
                folded.append(plain)
        return folded

    @classmethod
    def preview(cls, text: str) -> str:
        words = text.split()
        return " ".join(words[: cls.PREVIEW_WORDS]) + (" …" if len(words) > cls.PREVIEW_WORDS else "")

    @staticmethod
    def _order(cursor: int, size: int) -> list[int]:
        return [*range(cursor, size), *range(cursor)]

    @classmethod
    def find_paragraph(
        cls, text: str, candidates: Sequence[str], used: set[int], cursor: int
    ) -> int | None:
        """Índice del párrafo cuyo principio se parece a las primeras palabras de ``text``.

        El principio del párrafo se recorta al número de palabras buscadas: un
        párrafo largo empieza como su primera línea.
        """
        wanted = cls.fold(text)[: cls.MATCH_WORDS]
        if not wanted:
            return None
        for index in cls._order(cursor, len(candidates)):
            if index in used:
                continue
            start = cls.fold(candidates[index])[: len(wanted)]
            if difflib.SequenceMatcher(None, wanted, start, autojunk=False).ratio() >= cls.MIN_MATCH_RATIO:
                return index
        return None

    @classmethod
    def find_line(
        cls, text: str, candidates: Sequence[str], used: set[int], cursor: int
    ) -> int | None:
        """Índice de la línea del OCR que empieza como ``text``.

        Se compara el tramo común más corto: una línea física del OCR puede tener
        menos palabras que las buscadas.
        """
        wanted = cls.fold(text)[: cls.MATCH_WORDS]
        if not wanted:
            return None
        for index in cls._order(cursor, len(candidates)):
            if index in used:
                continue
            start = cls.fold(candidates[index])[: cls.MATCH_WORDS]
            size = min(len(wanted), len(start))
            if size and difflib.SequenceMatcher(
                None, wanted[:size], start[:size], autojunk=False
            ).ratio() >= cls.MIN_MATCH_RATIO:
                return index
        return None
