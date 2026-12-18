"""Tests for the vectorize_embeddings command."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from cli.commands.vectorize_embeddings import VectorizeEmbeddingsCommand
from cli.utils.exit_codes import EXIT_FAILURES


def _write_embeddings(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "test_embeddings.json"
    path.write_text(json.dumps(data))
    return path


def _configure_batch(monkeypatch, result: dict | None = None) -> MagicMock:
    mock_run_batch = MagicMock(
        return_value=result
        if result is not None
        else {
            "total_files": 1,
            "successful": 1,
            "results": [{"source_pdf": "test.pdf", "total_vectors": 1}],
        }
    )
    monkeypatch.setattr(
        "cli.commands.vectorize_embeddings.Vectorization.run_batch", mock_run_batch
    )
    return mock_run_batch


class TestVectorizeEmbeddingsCommand:
    """Tests for the vectorize_embeddings command."""

    def test_run_success_with_embeddings(self, tmp_path, monkeypatch):
        """Test successful vectorization of embeddings."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [
                    {"text": "First chunk of text.", "size": 5, "start_paragraph": "First"},
                    {"text": "Second chunk of text.", "size": 5, "start_paragraph": "Second"},
                ],
                "chunk_size": 300,
                "overlap": 40,
            },
        )
        mock_run_batch = _configure_batch(
            monkeypatch,
            {
                "total_files": 1,
                "successful": 1,
                "results": [{"source_pdf": "test.pdf", "total_vectors": 2}],
            },
        )
        cmd = VectorizeEmbeddingsCommand(model_name="gemini-1.5-flash")

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == 0
        mock_run_batch.assert_called_once()

    def test_run_no_embeddings_found(self, tmp_path):
        """Test when no embeddings files are found."""
        # ARRANGE
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path / "empty_dir")])

        # ASSERT
        assert result == 1

    def test_run_with_custom_model(self, tmp_path, monkeypatch):
        """Test with custom model name."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test chunk", "size": 5, "start_paragraph": "Test"}],
                "chunk_size": 300,
                "overlap": 40,
            },
        )
        _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand(model_name="custom-model")

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == 0
        assert cmd._vectorization._model_name == "custom-model"

    def test_run_with_custom_input_output_dirs(self, tmp_path, monkeypatch):
        """Test with custom input and output directories."""
        # ARRANGE
        input_dir = tmp_path / "embeddings_in"
        input_dir.mkdir()
        (input_dir / "test_embeddings.json").write_text(
            json.dumps(
                {
                    "source_pdf": "test.pdf",
                    "chunks": [{"text": "Test", "size": 5, "start_paragraph": "Test"}],
                }
            )
        )
        output_dir = tmp_path / "vectors_out"
        mock_run_batch = _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(input_dir), "--output", str(output_dir)])

        # ASSERT
        assert result == 0
        mock_run_batch.assert_called_once()

    def test_run_with_api_key(self, tmp_path, monkeypatch):
        """Test with API key provided."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test", "size": 5, "start_paragraph": "Test"}],
            },
        )
        _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand(api_key="test-api-key")

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == 0
        assert cmd._vectorization._api_key == "test-api-key"


class TestVectorizeEmbeddingsCommandEdgeCases:
    """Edge case tests for the vectorize_embeddings command."""

    def test_run_with_empty_embeddings_file(self, tmp_path, monkeypatch):
        """Test with embeddings file that has no chunks."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {"source_pdf": "test.pdf", "chunks": [], "chunk_size": 300, "overlap": 40},
        )
        _configure_batch(
            monkeypatch,
            {
                "total_files": 1,
                "successful": 0,
                "results": [{"error": "No chunks found"}],
            },
        )
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == EXIT_FAILURES

    def test_run_with_invalid_json(self, tmp_path, monkeypatch):
        """Test with invalid JSON file."""
        # ARRANGE
        (tmp_path / "test_embeddings.json").write_text("invalid json")
        _configure_batch(
            monkeypatch,
            {
                "total_files": 1,
                "successful": 0,
                "results": [{"error": "Invalid JSON"}],
            },
        )
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == EXIT_FAILURES

    def test_run_with_model_override(self, tmp_path, monkeypatch):
        """Test model override via command line."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test", "size": 5, "start_paragraph": "Test"}],
            },
        )
        _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand(model_name="default-model")

        # ACT
        result = cmd.run([str(tmp_path), "--model", "override-model"])

        # ASSERT
        assert result == 0
        assert cmd._vectorization._model_name == "override-model"

    def test_run_with_api_key_override(self, tmp_path, monkeypatch):
        """Test API key override via command line."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test", "size": 5, "start_paragraph": "Test"}],
            },
        )
        _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path), "--api-key", "override-key"])

        # ASSERT
        assert result == 0
        assert cmd._vectorization._api_key == "override-key"


class TestVectorizeEmbeddingsCommandIntegration:
    """Integration tests for the vectorize_embeddings command."""

    def test_full_vectorize_workflow(self, tmp_path, monkeypatch):
        """Test complete workflow from embeddings to vectors."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [
                    {"text": "First chunk.", "size": 5, "start_paragraph": "First"},
                    {"text": "Second chunk.", "size": 5, "start_paragraph": "Second"},
                ],
                "chunk_size": 300,
                "overlap": 40,
            },
        )
        mock_run_batch = _configure_batch(
            monkeypatch,
            {
                "total_files": 1,
                "successful": 1,
                "results": [{"source_pdf": "test.pdf", "total_vectors": 2}],
            },
        )
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == 0
        mock_run_batch.assert_called_once()


class TestVectorizeEmbeddingsCommandEdgeCases2:
    """Additional edge case tests."""

    def test_empty_chunks_list(self, tmp_path, monkeypatch):
        """Test with empty chunks list."""
        # ARRANGE
        _write_embeddings(tmp_path, {"source_pdf": "test.pdf", "chunks": []})
        _configure_batch(
            monkeypatch,
            {
                "total_files": 1,
                "successful": 0,
                "results": [{"error": "No chunks found"}],
            },
        )
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == EXIT_FAILURES

    def test_chunks_with_empty_text(self, tmp_path, monkeypatch):
        """Test chunks with empty text are skipped."""
        # ARRANGE
        _write_embeddings(
            tmp_path,
            {
                "source_pdf": "test.pdf",
                "chunks": [
                    {"text": "Valid chunk", "size": 5, "start_paragraph": "Test"},
                    {"text": "", "size": 0, "start_paragraph": ""},
                    {"text": "   ", "size": 0, "start_paragraph": ""},
                ],
            },
        )
        _configure_batch(monkeypatch)
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == 0

    def test_run_batch_no_files(self, tmp_path):
        """Test batch run with no input files."""
        # ARRANGE
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        cmd = VectorizeEmbeddingsCommand()

        # ACT
        result = cmd.run([str(empty_dir)])

        # ASSERT
        assert result == 1

    def test_run_returns_failure_when_a_file_failed(self, tmp_path, monkeypatch):
        """Si algún archivo no se vectorizó, el comando devuelve EXIT_FAILURES."""
        # ARRANGE
        _configure_batch(
            monkeypatch,
            {
                "total_files": 2,
                "successful": 1,
                "failed": 1,
                "results": [
                    {"error": "No se vectorizaron chunk 1 de b.pdf; archivo no guardado"},
                    {"source_pdf": "a.pdf", "total_vectors": 1},
                ],
            },
        )
        cmd = VectorizeEmbeddingsCommand(model_name="gemini-1.5-flash")

        # ACT
        result = cmd.run([str(tmp_path)])

        # ASSERT
        assert result == EXIT_FAILURES
