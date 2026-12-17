"""Framework de la suite de integración del OCR (``test_ocr_suite.py``).

No contiene tests. La suite trata el OCR como una caja negra: solo usa la API
pública (``OcrEngine.read``, imagen → Markdown) y nunca ``ocr.internal``.
Una clase por responsabilidad:

* :class:`SuitePaths` (``paths.py``): entradas y carpetas de ``outputs/``.
* :class:`ValidationCatalog` (``catalog.py``): casos del banco y su coherencia.
* :class:`OcrEnvironment` (``environment.py``): si el OCR puede leer en esta máquina.
* :class:`PageProcessor` (``processing.py``): lee cada imagen una vez por ejecución.
* :class:`MarkdownLine` (``markdown.py``): el formato del Markdown, línea a línea.
* :class:`OutputWriter` (``outputs.py``): escribe las salidas de una imagen.
* :class:`TranscriptionComparator` (``transcription.py``): texto leído frente a la transcripción.
* :class:`LineMatcher` (``matching.py``): empareja líneas de la transcripción con el Markdown.
* :class:`FailureHistory` (``history.py``): fallos nuevos, persistentes y arreglados.
* Comprobaciones: :class:`TextCheck`, :class:`IndentationComparator`, :class:`SpacingComparator`.
* :class:`CheckRecorder` y :class:`RunSummary`: resultados en ``06_checks/`` y ``00_run/``.
* :class:`OcrSuite` (``suite.py``): reúne las piezas de una ejecución.

``tests/ocr/component_tests`` reutiliza el catálogo, las rutas del banco, la
comparación de texto y el registro de resultados.
"""

from framework.catalog import CATALOG, ValidationCatalog
from framework.environment import OcrEnvironment
from framework.history import Comparison, FailureHistory
from framework.indentation_check import ExpectedIndent, IndentationComparator
from framework.known_failures import (
    FailureDecision,
    FailureSignature,
    KnownFailures,
    KnownFailureWarning,
)
from framework.markdown import INDENT_WIDTH, MarkdownLine
from framework.matching import LineMatcher
from framework.outputs import OutputWriter
from framework.paths import PATHS, SuitePaths
from framework.processing import PageProcessor, ProcessedImage, ProcessingFailed
from framework.results import CheckOutcome, CheckRecorder
from framework.run_summary import RunSummary
from framework.spacing_check import ExpectedLine, SpacingComparator
from framework.suite import OcrSuite
from framework.text_check import TextCheck
from framework.transcription import LineMismatch, ReferenceLine, TranscriptionComparator

__all__ = [
    "CATALOG",
    "INDENT_WIDTH",
    "PATHS",
    "CheckOutcome",
    "CheckRecorder",
    "Comparison",
    "ExpectedIndent",
    "ExpectedLine",
    "FailureDecision",
    "FailureHistory",
    "FailureSignature",
    "IndentationComparator",
    "KnownFailureWarning",
    "KnownFailures",
    "LineMatcher",
    "LineMismatch",
    "MarkdownLine",
    "OcrEnvironment",
    "OcrSuite",
    "OutputWriter",
    "PageProcessor",
    "ProcessedImage",
    "ProcessingFailed",
    "ReferenceLine",
    "RunSummary",
    "SpacingComparator",
    "SuitePaths",
    "TextCheck",
    "TranscriptionComparator",
    "ValidationCatalog",
]
