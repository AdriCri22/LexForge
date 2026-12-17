"""Suite de integración del OCR: el banco, una lectura por imagen y cada comprobación.

El OCR es una caja negra: la suite solo usa la API pública, ``OcrEngine.read``
(imagen → Markdown), como quien lo usa. Lo que mira dentro del OCR (el detector
de partes, las líneas con cajas, los huecos medidos) está en
``tests/ocr/component_tests``.

Los tests van en este orden (``conftest.py``, ``ordered_suite``):

1. **Banco de validación.** El set no está vacío, cada imagen tiene su
   transcripción y viceversa, y cada transcripción tiene texto. Si falla uno, el
   resto de la suite se salta.
2. **Procesado.** Cada imagen de ``images/`` se lee **una sola vez** con
   ``OcrEngine.read`` y su Markdown se escribe en ``outputs/05_markdowns/``.
3. **Comprobaciones**, cada una sobre el Markdown del paso 2, sin volver a leer:

   * ``texto``: el Markdown de cada imagen reproduce su transcripción.
   * ``sangrias``: nivel de sangría de cada párrafo.
   * ``huecos``: líneas en blanco entre párrafos y entre partes de la página.

Los pasos 2 y 3 son independientes entre imágenes (``continue_on_failure``):
se ejecutan todos aunque alguno falle, para ver todas las diferencias de una
vez. Con ``-k`` se puede elegir una comprobación (``-k huecos``) o una imagen
(``-k 12_reglament``); la lectura se hace la primera vez que se necesita.

Cada comprobación guarda su resultado en ``outputs/06_checks/<comprobación>/``
y al final se escribe el resumen en ``outputs/00_run/summary.md``. Los tests de
texto comparan sus fallos con los de la ejecución anterior (``failures.db``) y
los etiquetan como NUEVO, PERSISTE o ARREGLADO.

Los fallos cuya firma coincide exactamente con ``known_failures.json``
(comprobación, imagen, comparados, diferencias y sin pareja) pasan emitiendo un
warning; cualquier fallo nuevo o con firma distinta falla.

``LEXFORGE_SUITE_KEEP_GOING=1`` desactiva la parada del paso 1.
"""

from __future__ import annotations

import warnings

import pytest
from framework import (
    KnownFailureWarning,
    OcrSuite,
    ProcessedImage,
    ProcessingFailed,
)

pytestmark = pytest.mark.ordered_suite

SUITE = OcrSuite.default()
CATALOG = SUITE.catalog
IMAGES = CATALOG.images()
PAGES = CATALOG.pages_with_transcription()


def _processed(name: str) -> ProcessedImage:
    """La lectura de la imagen (del paso 2 o, con ``-k``, la primera vez que se pide)."""
    SUITE.environment.require_ocr()
    try:
        return SUITE.processor.process(name)
    except ProcessingFailed as exc:
        pytest.fail(str(exc), pytrace=False)


def _assert_passed(outcome) -> None:
    """Acepta solo fallos conocidos idénticos; el resto falla con su mensaje."""
    decision = SUITE.known_failures.decide(outcome)
    if decision.warning:
        warnings.warn(decision.warning, KnownFailureWarning, stacklevel=2)
    if decision.failure:
        pytest.fail(decision.failure, pytrace=False)


# 1. Banco de validación ------------------------------------------------------


def test_validation_set_is_not_empty():
    # GIVEN
    catalog = CATALOG

    # WHEN
    transcriptions = catalog.transcriptions()

    # THEN
    assert transcriptions


def test_every_image_has_a_transcription():
    # GIVEN
    catalog = CATALOG

    # WHEN
    orphans = catalog.images_without_transcription()

    # THEN
    assert orphans == []


def test_every_transcription_has_an_image():
    # GIVEN
    catalog = CATALOG

    # WHEN
    missing = catalog.transcriptions_without_image()

    # THEN
    assert missing == []


def test_every_validation_file_has_expected_text():
    # GIVEN
    catalog = CATALOG

    # WHEN
    empty = catalog.empty_transcriptions()

    # THEN
    assert empty == []


# 2. Procesado: una lectura por imagen ----------------------------------------


@pytest.mark.continue_on_failure
@pytest.mark.parametrize("name", IMAGES)
def test_image_is_processed_and_its_outputs_written(name):
    # GIVEN
    SUITE.environment.require_ocr()

    # WHEN
    processed = SUITE.processor.process(name)

    # THEN
    print(f"\n[Procesado] {name}: {len(processed.lines)} líneas en {processed.ocr_seconds:.1f} s")
    assert processed.markdown.strip(), f"{name}: el OCR no devolvió texto"
    assert processed.write_errors == [], "\n".join(["No se pudieron escribir salidas:", *processed.write_errors])


# 3. Comprobaciones sobre la lectura -------------------------------------------


@pytest.mark.continue_on_failure
@pytest.mark.parametrize("name", IMAGES)
def test_texto_reproduces_the_transcription(name):
    # GIVEN
    processed = _processed(name)

    # WHEN
    outcome = SUITE.recorder.record(SUITE.text.check(processed))

    # THEN
    print(f"\n[OCR] {outcome.details['summary']}")
    _assert_passed(outcome)


@pytest.mark.continue_on_failure
@pytest.mark.parametrize("name", PAGES)
def test_sangrias_match_the_transcription(name):
    # GIVEN
    processed = _processed(name)

    # WHEN
    outcome = SUITE.recorder.record(SUITE.indentation.check(processed))

    # THEN
    print(
        f"\n[Sangrías] {name}: {len(outcome.differences)} distintas de {outcome.compared}, "
        f"{len(outcome.unmatched)} sin pareja"
    )
    _assert_passed(outcome)


@pytest.mark.continue_on_failure
@pytest.mark.parametrize("name", PAGES)
def test_huecos_match_the_transcription(name):
    # GIVEN
    processed = _processed(name)

    # WHEN
    outcome = SUITE.recorder.record(SUITE.spacing.check(processed))

    # THEN
    print(
        f"\n[Huecos] {name}: {len(outcome.differences)} distintos de {outcome.compared}, "
        f"{len(outcome.unmatched)} sin pareja"
    )
    _assert_passed(outcome)
