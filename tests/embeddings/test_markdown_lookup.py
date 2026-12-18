"""Pruebas de la lectura del Markdown desde outputs/markdowns con fallback."""

from __future__ import annotations

from pathlib import Path

from embeddings.base import EmbeddingPreparation


def _prepare(tmp_path: Path) -> EmbeddingPreparation:
    return EmbeddingPreparation(
        output_dir=str(tmp_path / "chunks"),
        chunk_size=100,
        overlap=10,
        markdown_dir=str(tmp_path / "markdowns"),
    )


def _texts(result: dict) -> str:
    return " ".join(chunk["text"] for chunk in result["chunks"])


class TestMarkdownLookup:
    """Orden de búsqueda del Markdown de cada PDF."""

    def test_reads_markdown_from_markdowns_dir_with_same_relative_path(self, tmp_path):
        """El Markdown se busca en outputs/markdowns con la ruta relativa al PDF."""
        # ARRANGE
        pdf = tmp_path / "PDFs" / "Capa 1" / "norma.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.touch()
        md = tmp_path / "markdowns" / "Capa 1" / "norma.md"
        md.parent.mkdir(parents=True)
        md.write_text("# Titulo\n\nTexto desde markdowns.", encoding="utf-8")
        preparation = _prepare(tmp_path)

        # ACT
        result = preparation.prepare_from_pdf(
            pdf, tmp_path / "chunks", pdf_roots=[tmp_path / "PDFs"]
        )

        # ASSERT
        assert "Texto desde markdowns." in _texts(result)
        assert (tmp_path / "chunks" / "norma_embeddings.json").exists()

    def test_falls_back_to_markdown_next_to_pdf(self, tmp_path):
        """Sin Markdown en outputs/markdowns se usa el .md junto al PDF."""
        # ARRANGE
        pdf = tmp_path / "PDFs" / "norma.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.touch()
        pdf.with_suffix(".md").write_text("Texto junto al PDF.", encoding="utf-8")
        preparation = _prepare(tmp_path)

        # ACT
        result = preparation.prepare_from_pdf(
            pdf, tmp_path / "chunks", pdf_roots=[tmp_path / "PDFs"]
        )

        # ASSERT
        assert "Texto junto al PDF." in _texts(result)

    def test_markdowns_dir_wins_over_neighbour_markdown(self, tmp_path):
        """Si existen los dos, prevalece el de outputs/markdowns."""
        # ARRANGE
        pdf = tmp_path / "PDFs" / "norma.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.touch()
        pdf.with_suffix(".md").write_text("Texto antiguo.", encoding="utf-8")
        md = tmp_path / "markdowns" / "norma.md"
        md.parent.mkdir(parents=True)
        md.write_text("Texto nuevo.", encoding="utf-8")
        preparation = _prepare(tmp_path)

        # ACT
        result = preparation.prepare_from_pdf(
            pdf, tmp_path / "chunks", pdf_roots=[tmp_path / "PDFs"]
        )

        # ASSERT
        assert "Texto nuevo." in _texts(result)
        assert "Texto antiguo." not in _texts(result)

    def test_returns_empty_chunks_without_any_markdown(self, tmp_path):
        """Sin Markdown en ninguna de las dos rutas no hay chunks."""
        # ARRANGE
        pdf = tmp_path / "PDFs" / "norma.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.touch()
        preparation = _prepare(tmp_path)

        # ACT
        result = preparation.prepare_from_pdf(
            pdf, tmp_path / "chunks", pdf_roots=[tmp_path / "PDFs"]
        )

        # ASSERT
        assert result["chunks"] == []
