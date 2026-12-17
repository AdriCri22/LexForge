"""Líneas en blanco del Markdown de ``OcrEngine.read`` frente a las de la transcripción."""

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
class ExpectedLine:
    """Línea de la transcripción y si lleva un hueco (línea en blanco) delante."""

    number: int
    text: str
    gap: bool


class SpacingComparator:
    """Compara dónde hay una línea en blanco en el Markdown y en la transcripción.

    Solo comprueba los huecos, no el texto ni la sangría. El Markdown deja una
    línea en blanco donde la imagen tiene hueco entre párrafos y entre dos partes
    de la página (cabecera, columnas, pie).

    Referencia: en ``validation/05_markdowns/<id>.md`` una línea lleva hueco si
    va precedida de una línea en blanco (o solo con espacios). Que empiece un
    párrafo nuevo (sangría, viñeta) no implica hueco. Los comentarios HTML y las
    líneas centradas (``CENTERED_SPACES`` espacios o más) no cuentan.

    Cada línea se empareja con la línea del Markdown que empieza igual
    (:meth:`LineMatcher.find_line`). La primera línea del Markdown no se compara.
    Los mensajes toman el Markdown como lo leído en la imagen:

    * ``sobra hueco en la transcripción``: la transcripción deja una línea en
      blanco y el Markdown no.
    * ``falta hueco en la transcripción``: el Markdown deja una línea en blanco
      y la transcripción no.
    """

    CHECK = "huecos"
    CENTERED_SPACES = 12
    # Transcripciones que dejan una línea en blanco entre párrafos aunque la imagen
    # no tenga más separación que el interlineado. En estas páginas solo se
    # comprueba que cada hueco del Markdown esté también en la transcripción
    # (``falta hueco en la transcripción``). Se quitan de aquí al revisar la
    # transcripción para que se compare en las dos direcciones.
    LOGICAL_BLANKS = frozenset(
        {
            "05_ordenanca_espais_verds_page_1",
            "06_ordenanca_cales_canalitzacions_page_2",
            "07_ordenanca_fires_artesanals_page_1",
            "09_ordenanca_mobiliari_urba_page_1",
            "10_ordenanca_neteja_page_1",
            "12_reglament_oficials_oficis_page_2",
        }
    )

    def __init__(self, catalog: ValidationCatalog = CATALOG) -> None:
        self.catalog = catalog

    def expected_lines(self, path: Path) -> list[ExpectedLine]:
        """Líneas no centradas de la transcripción, cada una con si lleva hueco delante."""
        text = TranscriptionComparator.uncommented(path)
        result: list[ExpectedLine] = []
        blank_before = False
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                blank_before = True
                continue
            if len(line) - len(line.lstrip(" ")) < self.CENTERED_SPACES:
                result.append(ExpectedLine(number, line.strip(), blank_before))
            blank_before = False
        return result

    def report(
        self, expected: list[ExpectedLine], found: list[MarkdownLine], ignore_extra_blanks: bool = False
    ) -> tuple[list[str], list[str], int]:
        """Diferencias de hueco, líneas sin pareja y número de líneas comparadas.

        Con ``ignore_extra_blanks`` no se cuentan los ``sobra hueco en la transcripción``.
        """
        differences: list[str] = []
        unmatched: list[str] = []
        compared = 0
        used: set[int] = set()
        cursor = 0
        texts = [line.text for line in found]
        for line in expected:
            index = LineMatcher.find_line(line.text, texts, used, cursor)
            if index is None:
                unmatched.append(f"línea {line.number}: {LineMatcher.preview(line.text)}")
                continue
            used.add(index)
            cursor = index + 1
            if index == 0:
                continue
            compared += 1
            candidate = found[index]
            if line.gap and not candidate.blank_before:
                if ignore_extra_blanks:
                    continue
                kind = "sobra hueco en la transcripción"
            elif not line.gap and candidate.blank_before:
                kind = "falta hueco en la transcripción"
            else:
                continue
            differences.append(
                f"línea {line.number}: {kind}, antes de la línea {candidate.number} del Markdown: "
                f"{LineMatcher.preview(line.text)}"
            )
        return differences, unmatched, compared

    def check(self, processed: ProcessedImage) -> CheckOutcome:
        """Compara una página; en las de ``LOGICAL_BLANKS``, solo los huecos que faltan en la transcripción."""
        expected = self.expected_lines(self.catalog.transcription(processed.name))
        lenient = processed.name in self.LOGICAL_BLANKS
        differences, unmatched, compared = self.report(expected, processed.lines, ignore_extra_blanks=lenient)
        outcome = CheckOutcome(
            check=self.CHECK,
            name=processed.name,
            compared=compared,
            differences=differences,
            unmatched=unmatched,
            details={"only_missing_blanks": lenient},
        )
        if not outcome.passed:
            outcome.message = self.message(processed.name, differences, unmatched, compared)
        return outcome

    def message(self, name: str, differences: list[str], unmatched: list[str], compared: int) -> str:
        paths = self.catalog.paths
        lines = [
            f"Hueco distinto en {len(differences)} de {compared} líneas comparadas.",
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
