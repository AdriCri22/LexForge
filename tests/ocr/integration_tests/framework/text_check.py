"""Texto del Markdown de ``OcrEngine.read`` frente a la transcripción."""

from __future__ import annotations

from collections.abc import Sequence

from framework.catalog import CATALOG, ValidationCatalog
from framework.history import Comparison, FailureHistory
from framework.processing import ProcessedImage
from framework.results import CheckOutcome
from framework.transcription import LineMismatch, ReferenceLine, TranscriptionComparator


class TextCheck:
    """El OCR de la imagen reproduce cada línea de ``validation/05_markdowns/<id>.md``.

    Cada línea esperada se busca como secuencia contigua de palabras en las
    líneas del Markdown, en orden de lectura. Las que no aparecen muestran el tramo
    leído con la palabra divergente entre corchetes. Los fallos se comparan con
    los de la ejecución anterior (:class:`FailureHistory`) y se etiquetan como
    NUEVO, PERSISTE o ARREGLADO.
    """

    CHECK = "texto"
    TITLE = "Faltan {missing} de {total} líneas de la transcripción."

    def __init__(self, history: FailureHistory, catalog: ValidationCatalog = CATALOG) -> None:
        self.history = history
        self.catalog = catalog

    def history_key(self, name: str) -> str:
        return name

    def check(self, processed: ProcessedImage) -> CheckOutcome:
        expected = TranscriptionComparator.read_expected(self.catalog.transcription(processed.name))
        mismatches = TranscriptionComparator.line_mismatches(expected, processed.lines)
        comparison = self.history.compare_and_store(self.history_key(processed.name), mismatches)
        differences = [
            f"línea {m.line.number} [{self.history.label(comparison, m)}]: "
            f"esperado {m.expected} | leído {m.found}"
            for m in mismatches
        ]
        return CheckOutcome(
            check=self.CHECK,
            name=processed.name,
            compared=len(expected),
            differences=differences,
            message=self.message(processed, expected, mismatches, comparison) if mismatches else "",
            details={
                "summary": self.history.summary_line(comparison),
                "new": len(comparison.new),
                "persisting": len(comparison.persisting),
                "fixed": [fixed.line_number for fixed in comparison.fixed],
                "no_history": comparison.no_history,
            },
            require_compared=False,
        )

    def header(self, processed: ProcessedImage) -> list[str]:
        paths = self.catalog.paths
        return [
            f"  imagen: {paths.relative(self.catalog.image(processed.name))}",
            f"  banco:  {paths.relative(self.catalog.transcription(processed.name))}",
            f"  leído:  {paths.relative(paths.markdowns / f'{processed.name}.md')}",
        ]

    def message(
        self,
        processed: ProcessedImage,
        expected: list[ReferenceLine],
        mismatches: Sequence[LineMismatch],
        comparison: Comparison,
    ) -> str:
        lines = [
            self.TITLE.format(missing=len(mismatches), total=len(expected)),
            f"  {self.history.summary_line(comparison)}",
            "",
            *self.header(processed),
        ]
        for mismatch in mismatches:
            lines += [
                "",
                f"línea {mismatch.line.number} [{self.history.label(comparison, mismatch)}]:",
                f"  esperado: {mismatch.expected}",
                f"  leído:    {mismatch.found}",
            ]
        for fixed in comparison.fixed:
            lines += ["", f"línea {fixed.line_number} [ARREGLADO]:", f"  esperado: {fixed.expected}"]
        return "\n".join(lines)
