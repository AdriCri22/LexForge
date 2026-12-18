"""Component tests for the embeddings module.

Component tests test individual modules in isolation, typically without
external dependencies or with mocked dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from embeddings.base import EmbeddingPreparation
from embeddings.interface import EmbeddingPreparationABC, EmbeddingPreparationInterface
from embeddings.internal.application.ports import EmbeddingWriter, MarkdownReader
from embeddings.internal.application.use_cases import PrepareEmbeddingsUseCase
from embeddings.internal.domain.entities import (
    Chunk,
    ChunkingStrategy,
    EmbeddingData,
)
from embeddings.internal.infrastructure.chunking import ParagraphChunkingStrategy
from embeddings.internal.infrastructure.persistence import (
    FileMarkdownReader,
    JsonEmbeddingWriter,
)


class TestEmbeddingPreparationInterface:
    """Tests for the EmbeddingPreparationInterface protocol."""

    def test_protocol_has_required_method(self):
        """Test that the protocol has the required method."""
        # ARRANGE

        # ACT
        has_methods = (
            hasattr(EmbeddingPreparationInterface, "prepare_from_pdf"),
            hasattr(EmbeddingPreparationInterface, "get_chunks"),
        )

        # ASSERT
        assert all(has_methods)


class TestEmbeddingPreparationBase:
    """Tests for the EmbeddingPreparationABC base class."""

    def test_abstract_method_required(self):
        """Test that EmbeddingPreparationABC is abstract."""
        # ARRANGE

        # ACT
        with pytest.raises(TypeError) as exc_info:
            EmbeddingPreparationABC()

        # ASSERT
        assert isinstance(exc_info.value, TypeError)


class TestEmbeddingPreparationInitialization:
    """Tests for EmbeddingPreparation initialization."""

    def test_init_with_defaults(self):
        """Test initialization with default values."""
        # ARRANGE

        # ACT
        instance = EmbeddingPreparation()

        # ASSERT
        assert instance.chunk_size == 300
        assert instance.overlap == 40
        assert "outputs" in instance.output_dir

    def test_init_with_custom_values(self):
        """Test initialization with custom values."""
        # ARRANGE

        # ACT
        instance = EmbeddingPreparation(
            output_dir="custom", chunk_size=100, overlap=10
        )

        # ASSERT
        assert instance.chunk_size == 100
        assert instance.overlap == 10
        assert instance.output_dir == "custom"


class TestChunkingStrategy:
    """Tests for the ChunkingStrategy domain entity."""

    def test_chunk_text_basic_structure(self):
        """Test that chunked text has correct structure."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=100, overlap=10)
        text = "First paragraph. Second paragraph. Third paragraph."

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "size" in chunk
            assert "start_paragraph" in chunk

    def test_chunk_text_single_paragraph_is_split(self):
        """Test that a single long paragraph is split into pieces of at most chunk_size words."""
        # ARRANGE
        strategy = ChunkingStrategy(chunk_size=10, overlap=0)
        text = "Word " * 100  # 100 words in one paragraph

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) == 10
        assert all(chunk["size"] <= 10 for chunk in chunks)


class TestPrepareEmbeddingsUseCase:
    """Tests for the PrepareEmbeddingsUseCase."""

    def test_execute_with_mocked_dependencies(self, tmp_path):
        """Test use case with mocked dependencies."""
        # ARRANGE
        mock_reader = MagicMock(spec=MarkdownReader)
        mock_reader.read.return_value = "# Title\n\nContent here."
        mock_writer = MagicMock(spec=EmbeddingWriter)
        use_case = PrepareEmbeddingsUseCase(
            markdown_reader=mock_reader,
            embedding_writer=mock_writer,
            chunking_strategy=ChunkingStrategy(chunk_size=50, overlap=5),
        )

        # ACT
        result = use_case.execute(Path("test.pdf"), tmp_path)

        # ASSERT
        assert "source_pdf" in result
        assert "chunks" in result
        assert len(result["chunks"]) > 0
        mock_reader.read.assert_called_once()
        mock_writer.write.assert_called_once()

    def test_execute_missing_markdown(self, tmp_path):
        """Test use case when markdown is missing."""
        # ARRANGE
        from embeddings.internal.domain.exceptions import MarkdownNotFoundError

        mock_reader = MagicMock(spec=MarkdownReader)
        mock_reader.read.side_effect = MarkdownNotFoundError("test.pdf")
        mock_writer = MagicMock(spec=EmbeddingWriter)
        use_case = PrepareEmbeddingsUseCase(
            markdown_reader=mock_reader,
            embedding_writer=mock_writer,
            chunking_strategy=ChunkingStrategy(),
        )

        # ACT
        result = use_case.execute(Path("test.pdf"), tmp_path)

        # ASSERT
        assert result["chunks"] == []
        assert result["source_pdf"] == "test.pdf"
        mock_writer.write.assert_not_called()


class TestFileMarkdownReader:
    """Tests for the FileMarkdownReader infrastructure."""

    def test_read_existing_file(self, tmp_path):
        """Test reading an existing markdown file."""
        # ARRANGE
        test_md = tmp_path / "test.md"
        test_md.write_text("# Test\n\nContent")
        reader = FileMarkdownReader()

        # ACT
        content = reader.read(test_md)

        # ASSERT
        assert content == "# Test\n\nContent"

    def test_read_missing_file(self):
        """Test reading a missing file raises error."""
        # ARRANGE
        from embeddings.internal.domain.exceptions import MarkdownNotFoundError

        reader = FileMarkdownReader()

        # ACT
        with pytest.raises(MarkdownNotFoundError) as exc_info:
            reader.read(Path("nonexistent.md"))

        # ASSERT
        assert isinstance(exc_info.value, MarkdownNotFoundError)


class TestJsonEmbeddingWriter:
    """Tests for the JsonEmbeddingWriter infrastructure."""

    def test_write_embedding_data(self, tmp_path):
        """Test writing embedding data to JSON."""
        # ARRANGE
        output_path = tmp_path / "output.json"
        chunks = [Chunk(text="Test", size=4, start_paragraph="Test")]
        data = EmbeddingData(
            source_pdf="test.pdf",
            chunks=chunks,
            chunk_size=300,
            overlap=40,
        )
        writer = JsonEmbeddingWriter()

        # ACT
        writer.write(data, output_path)

        # ASSERT
        assert output_path.exists()
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        assert saved["source_pdf"] == "test.pdf"
        assert len(saved["chunks"]) == 1


class TestParagraphChunkingStrategy:
    """Tests for the ParagraphChunkingStrategy infrastructure."""

    def test_chunk_returns_chunks(self):
        """Test that chunking returns Chunk objects."""
        # ARRANGE
        strategy = ParagraphChunkingStrategy(chunk_size=100, overlap=10)
        text = "Para one.\n\nPara two."

        # ACT
        chunks = strategy.chunk(text)

        # ASSERT
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)


class TestIntegrationBetweenModules:
    """Tests that verify interaction between different modules."""

    def test_import_chain(self):
        """Test that all modules can be imported together."""
        # ARRANGE
        from embeddings.base import EmbeddingPreparation
        from embeddings.interface import EmbeddingPreparationInterface  # noqa: F401
        from embeddings.internal.application.use_cases import PrepareEmbeddingsUseCase  # noqa: F401
        from embeddings.internal.domain.entities import ChunkingStrategy  # noqa: F401
        from embeddings.internal.infrastructure.persistence import FileMarkdownReader  # noqa: F401

        # ACT
        instance = EmbeddingPreparation()

        # ASSERT
        assert instance is not None
        assert hasattr(instance, "prepare_from_pdf")
        assert hasattr(instance, "get_chunks")
