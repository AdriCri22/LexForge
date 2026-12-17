"""Piezas de las pruebas de componente del OCR (``tests/ocr/component_tests``).

A diferencia de la suite de integración, que solo ve ``OcrEngine.read``, estas
piezas usan ``ocr.internal`` para mirar dentro del OCR: el detector de partes de
la página y la geometría de la lectura (líneas, párrafos, informe del motor).

* :class:`DiagnosticPaths` (``paths.py``): carpetas de ``component_tests/outputs/``.
* :class:`DiagnosticEnvironment` (``environment.py``): servidores VLM, detector de líneas y detector de partes.
* :class:`DiagnosticProcessor` (``processing.py``): partes detectadas y lectura interna.
* :class:`DiagnosticWriter` (``outputs.py``): salidas ``00_run`` a ``04_paragraphs``.
* :class:`LayoutOverlay`, :class:`ParagraphOverlay`: imágenes anotadas.
* :class:`LayoutComparator` (``layout_check.py``): partes frente a ``validation/01_layout/``.

El banco, su catálogo y el registro de resultados son los de la suite de
integración (``framework``); ``conftest.py`` la pone en la ruta de importación.
"""

from diagnostics.environment import DiagnosticEnvironment
from diagnostics.layout_check import LayoutComparator
from diagnostics.layout_overlay import LayoutOverlay
from diagnostics.outputs import DiagnosticWriter
from diagnostics.paragraph_overlay import ParagraphOverlay
from diagnostics.paths import DIAGNOSTIC_PATHS, DiagnosticPaths
from diagnostics.processing import (
    DiagnosedImage,
    DiagnosticProcessor,
    LayoutDetection,
    region_names,
)

__all__ = [
    "DIAGNOSTIC_PATHS",
    "DiagnosedImage",
    "DiagnosticEnvironment",
    "DiagnosticPaths",
    "DiagnosticProcessor",
    "DiagnosticWriter",
    "LayoutComparator",
    "LayoutDetection",
    "LayoutOverlay",
    "ParagraphOverlay",
    "region_names",
]
