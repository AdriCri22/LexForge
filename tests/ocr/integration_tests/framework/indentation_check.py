"""Sangrías del Markdown de ``OcrEngine.read`` frente a las de la transcripción de referencia."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from framework.catalog import CATALOG, ValidationCatalog
from framework.markdown import MarkdownLine
from framework.matching import LineMatcher
from framework.processing import ProcessedImage
from framework.results import CheckOutcome
from framework.transcription import TranscriptionComparator


@dataclass(frozen=True)
class ExpectedIndent:
    """Línea de la transcripción con su sangría en espacios y su nivel."""

    number: int
    text: str
    spaces: int
    level: int


class IndentationComparator:
    """Compara el nivel de sangría de cada párrafo del Markdown con el de la transcripción.

    Solo comprueba la indentación, no el texto (eso lo hace :class:`TextCheck`).

    Nivel esperado: las transcripciones no usan un número fijo de espacios por
    nivel (hay ficheros con 2, 3, 4, 5 o 6), así que los niveles se deducen por
    fichero. Se ordenan las sangrías distintas y dos que difieren como mucho
    ``SAME_LEVEL_SPACES`` espacios son el mismo nivel: 0 es la más a la izquierda,
    1 la siguiente, etc. Las líneas con ``CENTERED_SPACES`` espacios o más son
    texto centrado (cabeceras, títulos, números de página) y no se comparan.

    Nivel leído: el de la línea del Markdown (:class:`MarkdownLine`).

    Cada línea de referencia se empareja con el párrafo que empieza igual
    (:meth:`LineMatcher.find_paragraph`). Las que no tienen pareja se listan
    pero no hacen fallar.
    """

    CHECK = "sangrias"
    CENTERED_SPACES = 12
    SAME_LEVEL_SPACES = 2

    def __init__(self, catalog: ValidationCatalog = CATALOG) -> None:
        self.catalog = catalog

    def expected_indents(self, path: Path) -> list[ExpectedIndent]:
        """Líneas no centradas de la transcripción con su nivel de sangría."""
        text = TranscriptionComparator.uncommented(path)
        entries = [
            (number, line.strip(), len(line) - len(line.lstrip(" ")))
            for number, line in enumerate(text.splitlines(), start=1)
            if line.strip()
        ]
        body = [entry for entry in entries if entry[2] < self.CENTERED_SPACES]
        starts: list[int] = []
        for spaces in sorted({spaces for _, _, spaces in body}):
            if not starts or spaces - starts[-1] > self.SAME_LEVEL_SPACES:
                starts.append(spaces)
        return [
            ExpectedIndent(number, line, spaces, sum(1 for start in starts if start <= spaces) - 1)
            for number, line, spaces in body
        ]

    def report(
        self, expected: list[ExpectedIndent], found: list[MarkdownLine]
    ) -> tuple[list[str], list[str], int]:
        """Diferencias de nivel, líneas sin pareja y número de párrafos comparados."""
        differences: list[str] = []
        unmatched: list[str] = []
        compared = 0
        used: set[int] = set()
        cursor = 0
        texts = [line.text for line in found]
        for line in expected:
            index = LineMatcher.find_paragraph(line.text, texts, used, cursor)
            if index is None:
                unmatched.append(f"línea {line.number}: {LineMatcher.preview(line.text)}")
                continue
            used.add(index)
            cursor = index + 1
            compared += 1
            candidate = found[index]
            if candidate.level != line.level:
                differences.append(
                    f"línea {line.number}: esperado nivel {line.level} ({line.spaces} espacios), "
                    f"leído nivel {candidate.level} en la línea {candidate.number} del Markdown: "
                    f"{LineMatcher.preview(line.text)}"
                )
        return differences, unmatched, compared

    def check(self, processed: ProcessedImage) -> CheckOutcome:
        expected = self.expected_indents(self.catalog.transcription(processed.name))
        differences, unmatched, compared = self.report(expected, processed.lines)
        outcome = CheckOutcome(
            check=self.CHECK,
            name=processed.name,
            compared=compared,
            differences=differences,
            unmatched=unmatched,
        )
        if not outcome.passed:
            outcome.message = self.message(processed.name, differences, unmatched, compared)
        return outcome

    def message(self, name: str, differences: list[str], unmatched: list[str], compared: int) -> str:
        paths = self.catalog.paths
        lines = [
            f"Sangría distinta en {len(differences)} de {compared} párrafos comparados.",
            "",
            f"  imagen: {paths.relative(self.catalog.image(name))}",
            f"  banco:  {paths.relative(self.catalog.transcription(name))}",
            f"  leído:  {paths.relative(paths.markdowns / f'{name}.md')}",
            "",
            *differences,
        ]
        if unmatched:
            lines += ["", f"Sin pareja en el Markdown ({len(unmatched)}, no se comparan):", *unmatched]
        return "\n".join(lines)
