"""Salidas de diagnóstico del OCR: cómo se leyó cada imagen del banco por dentro.

Lee cada imagen con ``ocr.internal.reader.read_page`` y escribe en
``component_tests/outputs/`` las partes detectadas, los recortes, las líneas con
sus cajas, los párrafos con sus huecos medidos y el informe del motor
(``DiagnosticPaths``). Sirven para entender un fallo de la suite de integración.

Vuelve a leer todo el banco (unos 25 minutos), así que es opcional: se activa
con ``LEXFORGE_OCR_DIAGNOSTICS=1``.
"""

from __future__ import annotations

import os

import pytest
from diagnostics import DiagnosticEnvironment, DiagnosticProcessor, DiagnosticWriter
from framework import CATALOG

pytestmark = pytest.mark.skipif(
    not os.environ.get("LEXFORGE_OCR_DIAGNOSTICS"),
    reason="Diagnóstico opcional: LEXFORGE_OCR_DIAGNOSTICS=1 para leer el banco y escribir las salidas",
)

WRITER = DiagnosticWriter()
PROCESSOR = DiagnosticProcessor(CATALOG, on_processed=WRITER.write_processed, on_layout=WRITER.write_layout)


@pytest.mark.parametrize("name", CATALOG.images())
def test_image_is_read_and_its_diagnostic_outputs_written(name):
    # GIVEN
    DiagnosticEnvironment.require_ocr()

    # WHEN
    processed = PROCESSOR.process(name)

    # THEN
    assert processed.readings, f"{name}: el OCR no devolvió ninguna parte"
    assert processed.write_errors == [], "\n".join(["No se pudieron escribir salidas:", *processed.write_errors])
