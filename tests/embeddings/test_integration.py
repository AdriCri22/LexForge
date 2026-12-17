"""Integration tests for the embeddings module.

Integration tests test the module end-to-end, including interactions
between different modules and real (not mocked) dependencies where appropriate.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from embeddings.base import EmbeddingPreparation, prepare_from_pdf
from embeddings.internal.application.use_cases import PrepareEmbeddingsUseCase
from embeddings.internal.domain.entities import (
    ChunkingStrategy,
)
from embeddings.internal.infrastructure.persistence import (
    FileMarkdownReader,
    JsonEmbeddingWriter,
)


class TestEndToEndWorkflow:
    """Tests for the end-to-end workflow of preparing embeddings."""

    def test_full_prepare_workflow(self):
        """Test the complete workflow from PDF to prepared embeddings."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create a test markdown file
            test_md = tmpdir_path / "test.md"
            test_md.write_text("# Header\n\nSome content here.\n\nMore content.")

            # Create a "PDF" file (just a marker)
            test_pdf = tmpdir_path / "test.pdf"
            test_pdf.touch()

            # Change to the temp directory
            original_cwd = Path.cwd()
            try:
                import os
                os.chdir(tmpdir)

                # ACT
                result = prepare_from_pdf(Path("test.pdf"), output_dir=str(tmpdir_path), chunk_size=50, overlap=5)

                # ASSERT
                assert "source_pdf" in result
                assert "chunks" in result
                assert "chunk_size" in result
                assert "overlap" in result
                assert len(result["chunks"]) > 0
            finally:
                os.chdir(original_cwd)

    def test_full_workflow_with_class(self):
        """Test the complete workflow using the EmbeddingPreparation class."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create test files - markdown must be named <pdf_stem>.md (e.g., document.md for document.pdf)
            test_md = tmpdir_path / "document.md"
            test_md.write_text("# Document\n\nContent here.")

            test_pdf = tmpdir_path / "document.pdf"
            test_pdf.touch()

            # Create instance
            instance = EmbeddingPreparation(output_dir=str(tmpdir_path), chunk_size=50, overlap=5)

            # ACT
            result = instance.prepare_from_pdf(test_pdf, tmpdir_path)

            # ASSERT
            assert "source_pdf" in result
            assert "chunks" in result
            assert len(result["chunks"]) > 0

            # Verify output file was created
            output_file = tmpdir_path / "document_embeddings.json"
            assert output_file.exists()

            # Verify output content
            with open(output_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert "chunks" in data


class TestEmbeddingPreparationWithTempDir:
    """Tests using temporary directories for file operations."""

    def test_prepare_with_temp_dir(self):
        """Test preparation using a temporary directory."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create test files - markdown must be named <pdf_stem>.md (e.g., document.md for document.pdf)
            test_md = tmpdir_path / "document.md"
            test_md.write_text("# Document\n\nContent here.")

            test_pdf = tmpdir_path / "document.pdf"
            test_pdf.touch()

            # Create a fresh instance for this test
            instance = EmbeddingPreparation(output_dir=str(tmpdir_path))

            # ACT
            result = instance.prepare_from_pdf(test_pdf, tmpdir_path)

            # ASSERT
            assert "source_pdf" in result
            assert "chunks" in result
            assert len(result["chunks"]) > 0

            # Verify output file was created
            output_file = tmpdir_path / "document_embeddings.json"
            assert output_file.exists()

            # Verify output content
            with open(output_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert "chunks" in data


class TestInterfaceContract:
    """Tests that verify the interface contract is respected."""

    def test_protocol_contract(self):
        """Test that implementations honor the protocol contract."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            output_dir = tmpdir_path / "output"
            instance = EmbeddingPreparation(output_dir=str(output_dir), chunk_size=50, overlap=10)

            # ACT
            result = instance.prepare_from_pdf(
                Path("test.pdf"),
                output_dir
            )

            # ASSERT
            # Verify required keys
            required_keys = {"source_pdf", "chunks", "chunk_size", "overlap"}
            assert required_keys.issubset(set(result.keys()))

            # Verify types
            assert isinstance(result["chunks"], list)
            assert isinstance(result["chunk_size"], int)
            assert isinstance(result["overlap"], int)

    def test_get_chunks_contract(self):
        """Test that get_chunks returns expected structure."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=50, overlap=10)

        # ACT
        chunks = instance.get_chunks("Test paragraph.\n\nAnother paragraph.")

        # ASSERT
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "size" in chunk
            assert "start_paragraph" in chunk


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_text(self):
        """Test handling of empty text."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=50, overlap=10)

        # ACT
        chunks = instance.get_chunks("")

        # ASSERT
        assert chunks == []

    def test_single_word(self):
        """Test chunking with single word."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=50, overlap=10)

        # ACT
        chunks = instance.get_chunks("Hello")

        # ASSERT
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Hello"

    def test_exact_size_match(self):
        """Test when text size exactly matches chunk size."""
        # ARRANGE
        instance = EmbeddingPreparation(chunk_size=5, overlap=0)
        text = "A B C D E"  # 5 words

        # ACT
        chunks = instance.get_chunks(text)

        # ASSERT
        assert len(chunks) == 1
        assert chunks[0]["size"] <= 5

    def test_missing_markdown_returns_empty(self):
        """Test that missing markdown returns empty chunks."""
        # ARRANGE
        instance = EmbeddingPreparation()

        # ACT
        result = instance.prepare_from_pdf(Path("nonexistent.pdf"))

        # ASSERT
        assert result["chunks"] == []
        assert result["source_pdf"] == "nonexistent.pdf"


class TestUseCaseIntegration:
    """Tests for the use case integration."""

    def test_use_case_with_real_dependencies(self):
        """Test use case with real file dependencies."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create test files
            test_md = tmpdir_path / "test.md"
            test_md.write_text("# Test\n\nContent here.\n\nMore content.")

            test_pdf = tmpdir_path / "test.pdf"
            test_pdf.touch()

            use_case = PrepareEmbeddingsUseCase(
                markdown_reader=FileMarkdownReader(),
                embedding_writer=JsonEmbeddingWriter(),
                chunking_strategy=ChunkingStrategy(chunk_size=50, overlap=5),
            )

            # ACT
            result = use_case.execute(test_pdf, tmpdir_path)

            # ASSERT
            assert "source_pdf" in result
            assert "chunks" in result
            assert len(result["chunks"]) > 0

            # Verify output file
            output_file = tmpdir_path / "test_embeddings.json"
            assert output_file.exists()