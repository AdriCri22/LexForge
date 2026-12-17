"""Suites ordenadas de las pruebas de integración del OCR.

Un módulo marcado con ``pytest.mark.ordered_suite`` es una suite: sus tests se
ejecutan en el orden en que están escritos y, en cuanto uno falla, los que
quedan se saltan con un mensaje que dice cuál falló. Así no se gastan minutos
de OCR cuando el set de validación está incompleto, ni se acumulan fallos que
son consecuencia de uno anterior.

Los tests marcados además con ``pytest.mark.continue_on_failure`` (el OCR de
cada imagen) se ejecutan todos aunque alguno falle: su fallo no detiene la
suite, porque cada imagen es independiente. Si falla un test anterior sin esa
marca, sí se saltan.

Un test saltado por una condición del entorno (sin los servidores VLM, por ejemplo) no
detiene la suite. ``LEXFORGE_SUITE_KEEP_GOING=1`` desactiva la parada también
para los demás tests.

Al empezar cada ejecución se borra ``outputs/05_markdowns/``, donde el
framework guarda el texto que lee el OCR de cada imagen; así solo quedan las
lecturas de la última ejecución. El resto de ``outputs/`` no se vacía: con
``-k`` se actualizan solo las imágenes leídas. Tampoco se borra nada al solo
recoger tests (``--collect-only``).

Al acabar se escribe el resumen de la ejecución en ``outputs/00_run/`` y se
muestran en la terminal los fallos de texto nuevos, persistentes y arreglados
frente a la ejecución anterior.
"""

from __future__ import annotations

import os
import shutil

import pytest

_FIRST_FAILURE = pytest.StashKey[str]()
_KEEP_GOING = "LEXFORGE_SUITE_KEEP_GOING"


def _clear_output(config) -> None:
    # Los procesos de ``pytest-xdist`` no limpian: lo haría cada uno y se pisarían.
    if hasattr(config, "workerinput") or config.option.collectonly:
        return
    from framework import PATHS

    if PATHS.markdowns.is_dir():
        shutil.rmtree(PATHS.markdowns, ignore_errors=True)


def pytest_configure(config):
    _clear_output(config)
    config.addinivalue_line(
        "markers",
        "ordered_suite: los tests del módulo van en orden y se detienen en el primer fallo",
    )
    config.addinivalue_line(
        "markers",
        "continue_on_failure: su fallo no detiene la suite ordered_suite",
    )


def _in_suite(item) -> bool:
    return item.get_closest_marker("ordered_suite") is not None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        report.failed
        and _in_suite(item)
        and item.get_closest_marker("continue_on_failure") is None
        and _FIRST_FAILURE not in item.config.stash
    ):
        item.config.stash[_FIRST_FAILURE] = item.nodeid


def pytest_runtest_setup(item):
    if not _in_suite(item) or os.environ.get(_KEEP_GOING):
        return
    failed = item.config.stash.get(_FIRST_FAILURE, None)
    if failed is not None:
        pytest.skip(f"La suite se detuvo: antes falló {failed}")


def _suite():
    """La suite de esta ejecución, si algún test la ha creado."""
    from framework import OcrSuite

    return OcrSuite._default


def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput"):
        return
    suite = _suite()
    if suite is not None:
        suite.finish()


def pytest_terminal_summary(terminalreporter):
    """Resumen de fallos nuevos, persistentes y arreglados frente a la ejecución anterior."""
    suite = _suite()
    if suite is None or not suite.history.results:
        return
    RESULTS = suite.history.results
    label = suite.history.label
    terminalreporter.write_line(f"Resumen de la ejecución: {suite.paths.relative(suite.paths.run / 'summary.md')}")
    write = terminalreporter.write_line
    terminalreporter.write_sep("=", "OCR: comparación con la ejecución anterior")
    totals = {"new": 0, "persisting": 0, "fixed": 0, "no_history": 0}
    for image_id in sorted(RESULTS):
        comparison = RESULTS[image_id]
        if comparison.no_history or comparison.unavailable:
            totals["no_history"] += 1
        else:
            totals["new"] += len(comparison.new)
            totals["persisting"] += len(comparison.persisting)
            totals["fixed"] += len(comparison.fixed)
        if not (comparison.has_news or comparison.no_history):
            continue
        write(image_id)
        for mismatch in comparison.new:
            tag = label(comparison, mismatch)
            write(f"  {tag:<28} línea {mismatch.line.number}", red=tag == "NUEVO", yellow=tag != "NUEVO")
        for mismatch in comparison.persisting:
            write(f"  {label(comparison, mismatch):<28} línea {mismatch.line.number}", yellow=True)
        for fixed in comparison.fixed:
            write(f"  {'ARREGLADO':<28} línea {fixed.line_number}", green=True)
    write(
        f"Total: {totals['new']} nuevos, {totals['persisting']} persisten, "
        f"{totals['fixed']} arreglados"
        + (f" ({totals['no_history']} imágenes sin historial)" if totals["no_history"] else ""),
        bold=True,
    )
