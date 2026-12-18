"""Unit tests for the embeddings module."""

from __future__ import annotations

from pathlib import Path

import pytest

from embeddings.base import EmbeddingPreparation
from embeddings.interface import EmbeddingPreparationABC
from embeddings.internal.domain.entities import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    Chunk,
    ChunkingStrategy,
    EmbeddingData,
    get_default_output_dir,
)

HEADING_WORDS = 2


class TestEmbeddingPreparationABC:
    """Tests for the EmbeddingPreparationABC base class."""

    def test_init_default_values(self):
        """Test default initialization values."""
        # ARRANGE
        # ACT
        instance = EmbeddingPreparation()

        # ASSERT
        assert instance.chunk_size == 300
        assert instance.overlap == 40
        # Default output dir is now outputs/ in project root
        assert "outputs" in instance.output_dir

    def test_init_custom_values(self):
        """Test custom initialization values."""
        # ARRANGE

        # ACT
        instance = EmbeddingPreparation(output_dir="custom_output", chunk_size=256, overlap=25)

        # ASSERT
        assert instance.chunk_size == 256
        assert instance.overlap == 25
        assert instance.output_dir == "custom_output"

    def test_properties(self):
        """Test that properties return correct values."""
        # ARRANGE

        # ACT
        instance = EmbeddingPreparation()

        # ASSERT
        assert "outputs" in instance.output_dir
        assert instance.chunk_size == 300
        assert instance.overlap == 40

    def test_abstract_method_required(self):
        """Test that EmbeddingPreparationABC is abstract."""
        # ARRANGE

        # ACT
        with pytest.raises(TypeError) as exc_info:
            EmbeddingPreparationABC()

        # ASSERT
        assert isinstance(exc_info.value, TypeError)


class TestEmbeddingPreparation:
    """Tests for the EmbeddingPreparation class."""

    def test_is_subclass_of_abc(self):
        """Test that implementation is subclass of ABC."""
        # ARRANGE

        # ACT
        is_subclass = issubclass(EmbeddingPreparation, EmbeddingPreparationABC)

        # ASSERT
        assert is_subclass

    def test_chunk_text_basic(self):
        """Test basic chunking functionality."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=100, overlap=10)
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."

        # ACT
        chunks = instance.get_chunks(text)

        # ASSERT
        assert len(chunks) > 0
        assert all("text" in c for c in chunks)
        assert all("size" in c for c in chunks)
        assert all("start_paragraph" in c for c in chunks)

    def test_chunk_text_empty(self):
        """Test chunking with empty text."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=100, overlap=10)

        # ACT
        chunks = instance.get_chunks("")

        # ASSERT
        assert chunks == []

    def test_chunk_text_single_paragraph(self):
        """Test chunking with single paragraph."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=100, overlap=10)
        text = "Single paragraph text here."

        # ACT
        chunks = instance.get_chunks(text)

        # ASSERT
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Single paragraph text here."

    def test_chunk_text_multiple_paragraphs(self):
        """Test chunking with multiple paragraphs."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=50, overlap=10)
        text = "Para one.\n\nPara two.\n\nPara three."

        # ACT
        chunks = instance.get_chunks(text)

        # ASSERT
        assert len(chunks) >= 1


class TestChunkingStrategy:
    """Tests for the ChunkingStrategy domain entity."""

    def test_chunk_basic(self):
        """Test basic chunking."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=100, overlap=10)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) > 0
        assert all("text" in c for c in chunks)

    def test_chunk_empty(self):
        """Test chunking empty text."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=100, overlap=10)

        # ACT
        chunks = strategy.chunk("")

        # ASSERT
        assert chunks == []

    def test_chunk_single_word(self):
        """Test chunking single word."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=100, overlap=10)

        # ACT
        chunks = strategy.chunk("Hello")

        # ASSERT
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Hello"


class TestEmbeddingData:
    """Tests for the EmbeddingData domain entity."""

    def test_to_dict(self):
        """Test serialization to dict."""
        # ARRANGE
        chunks = [Chunk(text="Test", size=4, start_paragraph="Test")]
        data = EmbeddingData(
            source_pdf="test.pdf",
            chunks=chunks,
            chunk_size=300,
            overlap=40,
        )

        # ACT
        d = data.to_dict()

        # ASSERT
        assert d["source_pdf"] == "test.pdf"
        assert len(d["chunks"]) == 1
        assert d["chunk_size"] == 300
        assert d["overlap"] == 40

    def test_from_dict(self):
        """Test deserialization from dict."""
        # ARRANGE
        d = {
            "source_pdf": "test.pdf",
            "chunks": [{"text": "Test", "size": 4, "start_paragraph": "Test"}],
            "chunk_size": 300,
            "overlap": 40,
        }

        # ACT
        data = EmbeddingData.from_dict(d)

        # ASSERT
        assert data.source_pdf == "test.pdf"
        assert len(data.chunks) == 1
        assert data.chunks[0].text == "Test"


class TestGetDefaultOutputDir:
    """Tests for the get_default_output_dir function."""

    def test_returns_path(self):
        """Test that function returns a Path."""
        # ARRANGE

        # ACT
        path = get_default_output_dir()

        # ASSERT
        assert isinstance(path, Path)
        assert path.name == "chunks"
        assert path.parent.name == "outputs"


class TestPrepareFromPDF:
    """Tests for the prepare_from_pdf function."""

    def test_prepare_from_pdf_with_markdown(self, tmp_path, monkeypatch):
        """Test preparing from PDF with associated markdown."""
        # ARRANGE
        tmpdir_path = tmp_path
        test_md = tmpdir_path / "test.md"
        test_md.write_text("# Title\n\nContent here.")
        test_pdf = tmpdir_path / "test.pdf"
        test_pdf.touch()
        monkeypatch.chdir(tmpdir_path)
        from embeddings.base import prepare_from_pdf

        # ACT
        result = prepare_from_pdf(Path("test.pdf"), output_dir=str(tmpdir_path))

        # ASSERT
        assert "source_pdf" in result
        assert "chunks" in result
        assert "chunk_size" in result
        assert "overlap" in result

    def test_prepare_from_pdf_missing_markdown(self):
        """Test preparing from PDF without associated markdown."""
        # ARRANGE
        from embeddings.base import prepare_from_pdf

        # ACT
        result = prepare_from_pdf(Path("nonexistent.pdf"))

        # ASSERT
        assert result["chunks"] == []
        assert result["source_pdf"] == "nonexistent.pdf"


class TestPrepareFromPDFFunction:
    """Tests for the prepare_from_pdf convenience function."""

    def test_prepare_from_pdf_function(self):
        """Test the convenience function."""
        # ARRANGE
        from embeddings.base import prepare_from_pdf

        # ACT
        is_callable = callable(prepare_from_pdf)

        # ASSERT
        assert is_callable


class TestChunkingByHeadingsAndWords:
    """Secciones por encabezado, división por palabras y solapamiento por palabras."""

    def test_article_stays_whole_with_its_heading(self):
        """Un artículo corto es un único chunk que empieza por su encabezado."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=300, overlap=40)
        text = "# Artículo 1\n\nEl contrato entra en vigor.\n\nSe aplica a todos."

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Artículo 1 El contrato entra en vigor. Se aplica a todos."
        assert chunks[0]["start_paragraph"] == "Artículo 1"
        assert chunks[0]["size"] == 11

    def test_small_sections_are_never_merged(self):
        """Dos artículos cortos producen dos chunks, uno por sección."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=300, overlap=40)
        text = "# Artículo 1\n\nPrimero.\n\n# Artículo 2\n\nSegundo."

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert [chunk["text"] for chunk in chunks] == [
            "Artículo 1 Primero.",
            "Artículo 2 Segundo.",
        ]

    def test_long_section_is_split_with_word_overlap(self):
        """Una sección larga se parte en piezas acotadas que solapan por palabras."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=300, overlap=40)
        body = "\n\n".join(
            " ".join(f"w{paragraph}_{word}" for word in range(50)) for paragraph in range(20)
        )
        text = "# Artículo 7\n\n" + body

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) > 1
        assert all(chunk["size"] <= 300 for chunk in chunks)
        assert all(chunk["start_paragraph"] == "Artículo 7" for chunk in chunks)
        for previous, current in zip(chunks, chunks[1:]):
            previous_words = previous["text"].split()[HEADING_WORDS:]
            current_words = current["text"].split()[HEADING_WORDS:]
            assert current_words[:40] == previous_words[-40:]

    def test_huge_paragraph_is_split(self):
        """Un párrafo mayor que chunk_size se divide y no pierde palabras."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=300, overlap=40)
        words = [f"palabra{index}" for index in range(1000)]
        text = " ".join(words)

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) >= 4
        assert all(chunk["size"] <= 300 for chunk in chunks)
        assert {word for chunk in chunks for word in chunk["text"].split()} == set(words)
        assert chunks[0]["start_paragraph"] == " ".join(words[:12])

    def test_no_chunk_exceeds_bound_on_20000_word_document(self):
        """Un documento de 20.000 palabras nunca produce chunks fuera de la cota."""
        # ARRANGE
        strategy = ChunkingStrategy()
        articles = []
        for number in range(20):
            paragraphs = [
                " ".join(f"t{number}_{paragraph}_{word}." for word in range(100))
                for paragraph in range(10)
            ]
            articles.append(f"# Artículo {number}\n\n" + "\n\n".join(paragraphs))
        text = "\n\n".join(articles)

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert sum(chunk["size"] for chunk in chunks) >= 20000
        assert max(chunk["size"] for chunk in chunks) <= (
            DEFAULT_CHUNK_SIZE + HEADING_WORDS + DEFAULT_OVERLAP
        )
