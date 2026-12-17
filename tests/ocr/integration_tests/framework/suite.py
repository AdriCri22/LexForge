"""Las piezas de la suite OCR, creadas una vez por proceso y compartidas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from framework.catalog import CATALOG, ValidationCatalog
from framework.environment import OcrEnvironment
from framework.history import FailureHistory
from framework.indentation_check import IndentationComparator
from framework.known_failures import KnownFailures
from framework.outputs import OutputWriter
from framework.paths import PATHS, SuitePaths
from framework.processing import PageProcessor
from framework.results import CheckRecorder
from framework.run_summary import RunSummary
from framework.spacing_check import SpacingComparator
from framework.text_check import TextCheck


@dataclass
class OcrSuite:
    """Procesador, escritor de salidas, comprobaciones e historial de una ejecución.

    :meth:`default` devuelve siempre la misma instancia: la usan el test y
    ``conftest.py`` (para el resumen final), y así cada imagen se lee una sola vez.
    """

    paths: SuitePaths = PATHS
    catalog: ValidationCatalog = CATALOG
    environment: type[OcrEnvironment] = OcrEnvironment
    writer: OutputWriter = field(default_factory=OutputWriter)
    recorder: CheckRecorder = field(default_factory=CheckRecorder)
    history: FailureHistory = field(default_factory=FailureHistory)
    known_failures: KnownFailures = field(default_factory=KnownFailures)
    summary: RunSummary = field(default_factory=RunSummary)
    processor: PageProcessor = field(init=False)
    text: TextCheck = field(init=False)
    indentation: IndentationComparator = field(init=False)
    spacing: SpacingComparator = field(init=False)

    def __post_init__(self) -> None:
        self.processor = PageProcessor(self.catalog, on_processed=self.writer.write_processed)
        self.text = TextCheck(self.history, self.catalog)
        self.indentation = IndentationComparator(self.catalog)
        self.spacing = SpacingComparator(self.catalog)

    def finish(self) -> None:
        """Escribe el resumen de la ejecución (``00_run/``)."""
        self.summary.write(self.processor, self.recorder)

    _default: ClassVar[OcrSuite | None] = None

    @classmethod
    def default(cls) -> OcrSuite:
        if OcrSuite._default is None:
            OcrSuite._default = cls()
        return OcrSuite._default
