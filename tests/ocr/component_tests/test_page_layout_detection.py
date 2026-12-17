"""El detector de partes de la página (PP-DocLayoutV3) frente a las referencias revisadas.

Prueba un componente interno del OCR, ``ocr.internal.regions``, con el modelo
real y las páginas completas del banco: mismas partes (cabecera, columnas y
pie), en el mismo orden y con un IoU ≥ 0,8 por caja (``LayoutComparator``).
Tarda un segundo por página. Cada resultado se guarda en
``component_tests/outputs/06_checks/layout/`` y la página anotada en ``01_layout/``.
"""

from __future__ import annotations

import pytest
from diagnostics import (
    DIAGNOSTIC_PATHS,
    DiagnosticEnvironment,
    DiagnosticProcessor,
    DiagnosticWriter,
    LayoutComparator,
)
from framework import CATALOG, CheckRecorder

WRITER = DiagnosticWriter()
PROCESSOR = DiagnosticProcessor(CATALOG, on_layout=WRITER.write_layout)
COMPARATOR = LayoutComparator(CATALOG)
RECORDER = CheckRecorder(DIAGNOSTIC_PATHS)


def test_every_page_image_has_a_layout_reference():
    # GIVEN
    catalog = CATALOG

    # WHEN
    missing = catalog.pages_without_layout_reference()

    # THEN
    assert missing == []


def test_every_layout_reference_has_its_page_image():
    # GIVEN
    catalog = CATALOG

    # WHEN
    orphans = catalog.layout_references_without_page()

    # THEN
    assert orphans == []


@pytest.mark.parametrize("name", CATALOG.layout_references())
def test_layout_matches_the_reviewed_reference(name):
    # GIVEN
    DiagnosticEnvironment.require_regions()
    detection = PROCESSOR.layout(name)

    # WHEN
    outcome = RECORDER.record(COMPARATOR.check(detection))

    # THEN
    assert outcome.passed, outcome.message
