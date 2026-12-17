from __future__ import annotations

from cli import main
from lexforge import PipelineOptions, convert_pdf


def _read(path):
    return path.read_text(encoding="utf-8")


def test_end_to_end_native(native_pdf, tmp_path):
    # GIVEN
    output = tmp_path / "generated_markdowns"
    target = output / "ordenanca_prova.md"

    # WHEN
    result = convert_pdf(native_pdf, target, PipelineOptions())

    # THEN
    assert result.ok, result.error
    assert target.exists()

    md = _read(target)
    assert md.startswith("# ORDENANÇA DE PROVA SOBRE ESPAIS")
    assert "ÍNDEX" not in md
    assert "BUTLLETÍ OFICIAL" not in md
    assert "— 2 —" not in md
    assert "adminis-tració" not in md
    assert "administració" in md
    assert "### CAPÍTOL 1" in md
    assert "#### Article 1. OBJECTE" in md
    assert "## DISPOSICIONS FINALS" in md
    assert "   a) Primera condició." in md
    assert md.index("COLUMNA ESQUERRA") < md.index("COLUMNA DRETA")
    assert "\n\n\n" not in md


def test_cli_writes_generated_markdowns_folder(native_pdf, tmp_path):
    # GIVEN
    output = tmp_path / "generated_markdowns"

    # WHEN
    code = main([str(native_pdf), "-o", str(output), "--quiet"])

    # THEN
    assert code == 0
    assert (output / "ordenanca_prova.md").exists()


def test_page_markers_are_optional(native_pdf, tmp_path):
    # GIVEN
    target = tmp_path / "con_marcas.md"

    # WHEN
    result = convert_pdf(
        native_pdf,
        target,
        PipelineOptions(page_markers=True),
    )

    # THEN
    assert result.ok
    assert "<!-- pdf page" in _read(target)


def test_report_contains_layer_metrics(native_pdf, tmp_path):
    # GIVEN
    target = tmp_path / "informe.md"

    # WHEN
    result = convert_pdf(native_pdf, target, PipelineOptions())

    # THEN
    assert result.ok
    assert result.report.hyphen_joins >= 1
    assert result.report.removed_header_lines >= 1
    assert result.report.removed_index_pages == 1
    assert result.report.counts["articulo"] >= 1


def test_scanned_pdf_without_text_layer_is_reported_not_read(scanned_pdf, tmp_path):
    # GIVEN
    target = tmp_path / "escanejat.md"

    # WHEN
    result = convert_pdf(scanned_pdf, target, PipelineOptions())

    # THEN
    assert not result.ok
    assert result.error == "No se ha podido extraer texto del PDF"
    assert not target.exists()


def test_mixed_pdf_keeps_the_native_page_and_warns_about_the_scanned_one(mixed_pdf, tmp_path):
    # GIVEN
    target = tmp_path / "mixt.md"

    # WHEN
    result = convert_pdf(mixed_pdf, target, PipelineOptions())

    # THEN
    assert result.ok, result.error
    assert "ESCANEJADA" not in _read(target).upper()
    assert any("escaneada" in warning for warning in result.report.warnings)


def test_spanish_regression_keeps_markers_and_page_join(spanish_regression_pdf, tmp_path):
    # GIVEN
    target = tmp_path / "ley_prova_es.md"

    # WHEN
    result = convert_pdf(spanish_regression_pdf, target, PipelineOptions())

    # THEN
    assert result.ok, result.error
    assert result.report.language == "es"
    assert result.report.language_confidence > 0.6

    md = _read(target)
    # Idioma: etiqueta en español, nunca "Article".
    assert "Artículo 1. OBJETO" in md
    assert "Article" not in md
    # Párrafo partido entre páginas: se une sin salto.
    assert "democrático de Derecho, que propugna la libertad." in md
    # Palabra partida sin guion: se transcribe tal como está en el PDF.
    assert "espe cial" in md
    assert "especial" not in md
    # Marcadores a)/b) sueltos: contenido en la misma línea. La sangría sale de
    # la geometría del PDF, que aquí los sitúa al mismo nivel que el "1.".
    assert "   a) A expresar libremente las ideas." in md
    assert "   b) A la producción científica." in md
    assert "\n\na)\n" not in md
    # Sin línea en blanco entre ítems consecutivos.
    assert "   a) A expresar libremente las ideas.\n   b) A la producción científica." in md
