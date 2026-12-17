"""Test de invariantes del corpus completo (opt-in).

Convierte los 15 PDFs reales y comprueba que la estructura no ha cambiado y
que no aparecen folios ni cabeceras sueltas. Tarda varios minutos, así que se
ejecuta solo con la variable de entorno:

    LEXFORGE_CORPUS=1 .venv/bin/python -m pytest tests/test_corpus_invariants.py -q

Sirve de red de seguridad para todo lo ajustado con el corpus real (columnas,
numeración de artículos y ruido de cabecera). El conversor no tiene OCR: los
PDFs escaneados sin capa de texto no se pueden convertir y este test falla en
ellos.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import pytest

from lexforge import convert_pdf

ROOT = Path(__file__).resolve().parents[1]
PDFS = ROOT / "PDFs"

# Recuento de encabezados de artículo por documento (nombre sin extensión).
EXPECTED_ARTICLES = {
    "Constitución española": 169,
    "Código Civil de Cataluña": 410,
    "Ley propiedad horizontal": 24,
    "Ordenança d'activitats sobre el règim jurídic i procediment de la intervenció municipal en l'atorgament de llicències i control d'activitats": 54,
    "Ordenança d'espais verds": 22,
    "Ordenança de cales i canalitzacions": 41,
    "Ordenança de fires artesanals": 16,
    "Ordenança de guals": 26,
    "Ordenança de mobiliari urbà": 8,
    "Ordenança de neteja": 90,
    "Ordenança municipal reguladora de la instal·lació i el funcionament dels aparells d'alarma": 10,
    "Reglament de règim intern del Servei d'Oficials d'Oficis": 12,
    "Reglament del Consell Escolar Municipal": 28,
    "Reglament general del Servei de Guàrdia Urbana": 220,
    "Reglament regulador de la concessió d’honors i distincions": 10,
}

EXPECTED_ARTICLES = {
    unicodedata.normalize("NFC", key): value
    for key, value in EXPECTED_ARTICLES.items()
}
ARTICLE_HEADING = re.compile(r"^#### (?:Artículo|Article)\s+\d", re.MULTILINE)
# Folios, números de boletín y cabecera del BOPB como línea suelta.
NOISE_LINE = re.compile(
    r"^\s*(?:[-–—]\s*\d+\s*[-–—]|n[uú]m\.\s*\d+\s*/\s*[pP][aà]g\.?\s*\d+|"
    r"butllet[ií]\s+oficial\s+de\s+la\s+prov[ií]ncia[^.]{0,20}|"
    r"administraci[oó]n\s+local)\s*$",
    re.MULTILINE | re.IGNORECASE,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("LEXFORGE_CORPUS") != "1",
    reason="corpus completo: ejecutar con LEXFORGE_CORPUS=1",
)


def _pdfs() -> list[Path]:
    return sorted(PDFS.rglob("*.pdf"))


def test_corpus_has_all_documents():
    # ARRANGE
    documents = _pdfs()

    # ACT
    count = len(documents)

    # ASSERT
    assert count == 15


def test_every_document_has_an_expected_article_count():
    # ARRANGE
    documents = _pdfs()

    # ACT
    missing = [
        pdf.stem
        for pdf in documents
        if unicodedata.normalize("NFC", pdf.stem) not in EXPECTED_ARTICLES
    ]

    # ASSERT
    assert missing == [], f"documentos sin expectativa definida: {missing}"


def test_corpus_keeps_article_counts_and_noise_free_output(tmp_path):
    # ARRANGE
    documents = _pdfs()

    # ACT
    results = {pdf: convert_pdf(pdf, tmp_path / f"{pdf.stem}.md") for pdf in documents}

    # ASSERT
    for pdf, result in results.items():
        assert result.ok, f"{pdf.name}: {result.error}"
        markdown = result.markdown
        expected = EXPECTED_ARTICLES[unicodedata.normalize("NFC", pdf.stem)]
        found = len(ARTICLE_HEADING.findall(markdown))
        assert found == expected, f"{pdf.name}: {found} artículos, se esperaban {expected}"

        leaks = NOISE_LINE.findall(markdown)
        assert not leaks, f"{pdf.name}: ruido de cabecera/folio: {leaks[:3]}"
