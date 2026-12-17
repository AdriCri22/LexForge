"""PDFs sintéticos para los tests de ``lexforge`` (se generan con PyMuPDF)."""

from __future__ import annotations

import pytest

PAGE_W = 595
PAGE_H = 842


def _insert(page, x, y, text, size=10, fontname="helv"):
    page.insert_text((x, y), text, fontsize=size, fontname=fontname)


def _header_footer(page, number):
    _insert(page, 60, 30, "BUTLLETÍ OFICIAL DE LA PROVÍNCIA", 8)
    _insert(page, 275, 815, f"— {number} —", 9)


@pytest.fixture
def native_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "ordenanca_prova.pdf"
    doc = fitz.open()

    # Página 1: índice que debe eliminarse
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    _insert(page, 60, 70, "ÍNDEX", 14)
    for i, entry in enumerate(
        ["CAPÍTOL 1. DISPOSICIONS GENERALS", "Article 1. OBJECTE",
         "Article 2. ÀMBIT", "DISPOSICIONS FINALS"],
        start=1,
    ):
        _insert(page, 60, 110 + i * 22, f"{entry} .......... {i + 1}")
    _header_footer(page, 1)

    # Página 2: cuerpo con dos columnas, guion de corte y estructura
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    _header_footer(page, 2)
    _insert(page, 60, 80, "ORDENANÇA DE PROVA SOBRE ESPAIS", 14)
    _insert(page, 60, 110, "CAPÍTOL 1. DISPOSICIONS GENERALS.", 11)
    _insert(page, 60, 135, "Article 1.", 11)
    _insert(page, 60, 152, "OBJECTE.", 11)
    _insert(page, 60, 174, "La present ordenança té per objecte regular la", 10)
    _insert(page, 60, 188, "conservació de l'adminis-", 10)
    _insert(page, 60, 202, "tració local i la protecció del medi ambient.", 10)
    _insert(page, 60, 230, "1. Les normes s'apliquen a tot el terme municipal.", 10)
    _insert(page, 60, 258, "a) Primera condició.", 10)
    _insert(page, 60, 272, "b) Segona condició.", 10)

    left = fitz.Rect(45, 320, 280, 700)
    right = fitz.Rect(315, 320, 550, 700)
    page.insert_textbox(
        left,
        "AQUEST ÉS EL TEXT DE LA COLUMNA ESQUERRA. "
        "La columna esquerra ha de llegir-se abans que la dreta.",
        fontsize=10,
        fontname="helv",
    )
    page.insert_textbox(
        right,
        "AQUEST ÉS EL TEXT DE LA COLUMNA DRETA. "
        "La columna dreta ha de llegir-se després de l'esquerra.",
        fontsize=10,
        fontname="helv",
    )

    # Página 3: disposiciones finales
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    _header_footer(page, 3)
    _insert(page, 60, 90, "DISPOSICIONS FINALS", 12)
    _insert(page, 60, 120, "Primera. Aquesta ordenança entrarà en vigor", 10)
    _insert(page, 60, 134, "l'endemà de la seva publicació.", 10)

    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def scanned_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    source = fitz.open()
    page = source.new_page(width=PAGE_W, height=PAGE_H)
    _insert(page, 60, 120, "ORDENANCA ESCANEJADA", 24)
    _insert(page, 60, 170, "Article 1", 18)
    _insert(page, 60, 210, "Text sense capa de text", 18)
    pix = page.get_pixmap(dpi=150)
    source.close()

    path = tmp_path / "escanejat.pdf"
    doc = fitz.open()
    new_page = doc.new_page(width=PAGE_W, height=PAGE_H)
    new_page.insert_image(new_page.rect, stream=pix.tobytes("png"))
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def mixed_pdf(native_pdf, scanned_pdf, tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "mixt.pdf"
    doc = fitz.open()
    doc.insert_pdf(fitz.open(native_pdf), from_page=1, to_page=1)
    doc.insert_pdf(fitz.open(scanned_pdf))
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def spanish_regression_pdf(tmp_path):
    """PDF en español con los fallos reportados: corte entre páginas,
    palabra partida sin guion y marcadores a)/b) sueltos."""
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "ley_prova_es.pdf"
    doc = fitz.open()

    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    _insert(page, 60, 70, "LEY DE PRUEBA", 14)
    _insert(page, 60, 100, "Artículo 1.", 11)
    _insert(page, 60, 117, "OBJETO.", 11)
    _insert(page, 60, 140, "1. España se constituye en un Estado social y democrático de", 10)

    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    _insert(page, 60, 70, "Derecho, que propugna la libertad.", 10)
    _insert(page, 60, 95, "2. La riqueza de las modalidades es un patrimonio de espe cial", 10)
    _insert(page, 60, 109, "respeto.", 10)
    _insert(page, 60, 140, "Artículo 2.", 11)
    _insert(page, 60, 157, "DERECHOS.", 11)
    _insert(page, 60, 180, "1. Se reconocen los derechos:", 10)
    _insert(page, 60, 205, "a)", 10)
    _insert(page, 60, 219, "A expresar libremente las ideas.", 10)
    _insert(page, 60, 240, "b)", 10)
    _insert(page, 60, 254, "A la producción científica.", 10)

    doc.save(path)
    doc.close()
    return path
