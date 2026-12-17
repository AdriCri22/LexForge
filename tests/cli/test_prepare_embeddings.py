"""Tests for the prepare_embeddings command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from cli.commands.prepare_embeddings import PrepareEmbeddingsCommand


def _patch_discovery(monkeypatch, pdfs=None, inputs=None):
    mock_iter = MagicMock(return_value=pdfs if pdfs is not None else [Path("test.pdf")])
    mock_select = MagicMock(return_value=inputs if inputs is not None else ["test_dir"])
    monkeypatch.setattr("cli.commands.prepare_embeddings.iter_pdfs", mock_iter)
    monkeypatch.setattr("cli.commands.prepare_embeddings.select_inputs", mock_select)


class TestPrepareEmbeddingsCommand:
    """Tests for the prepare_embeddings command."""

    def test_run_success_with_pdfs(self, tmp_path, monkeypatch):
        """Test successful preparation of embeddings from PDFs."""
        # ARRANGE
        (tmp_path / "test.md").write_text("# Test\n\nContent here.")
        _patch_discovery(monkeypatch)
        cmd = PrepareEmbeddingsCommand(
            output_dir=str(tmp_path / "outputs"), chunk_size=100, overlap=10
        )

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0

    def test_run_no_inputs_found(self, tmp_path, monkeypatch):
        """Test when no inputs are found."""
        # ARRANGE
        _patch_discovery(monkeypatch, pdfs=[], inputs=["empty_dir"])
        cmd = PrepareEmbeddingsCommand(output_dir=str(tmp_path / "outputs"))

        # ACT
        result = cmd.run(["empty_dir"])

        # ASSERT
        assert result == 2

    def test_prepare_from_pdf_called_correctly(self, tmp_path, monkeypatch):
        """Test that prepare_from_pdf is called with correct arguments."""
        # ARRANGE
        _patch_discovery(monkeypatch)
        cmd = PrepareEmbeddingsCommand(
            output_dir=str(tmp_path / "outputs"), chunk_size=256, overlap=20
        )
        mock_prepare = MagicMock()
        mock_prepare.return_value = {
            "source_pdf": "test.pdf",
            "chunks": [{"text": "test", "size": 10}],
            "chunk_size": 512,
            "overlap": 50,
        }
        monkeypatch.setattr(cmd._preparation, "prepare_from_pdf", mock_prepare)

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0
        mock_prepare.assert_called_once()
        call_args = mock_prepare.call_args
        assert call_args[0][0].name == "test.pdf"
        assert call_args[0][1] is not None

    def test_run_with_custom_output_dir(self, tmp_path, monkeypatch):
        """Test with custom output directory."""
        # ARRANGE
        custom_output = tmp_path / "custom_output"
        (tmp_path / "test.md").write_text("# Test\n\nContent here.")
        _patch_discovery(monkeypatch)
        cmd = PrepareEmbeddingsCommand(output_dir=str(custom_output))

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0
        assert custom_output.exists()

    def test_run_with_custom_chunk_size_and_overlap(self, tmp_path, monkeypatch):
        """Test with custom chunk size and overlap."""
        # ARRANGE
        (tmp_path / "test.md").write_text("# Test\n\nContent here.")
        _patch_discovery(monkeypatch)
        cmd = PrepareEmbeddingsCommand(
            output_dir=str(tmp_path / "outputs"), chunk_size=256, overlap=20
        )

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0


class TestPrepareEmbeddingsCommandEdgeCases:
    """Edge case tests for the prepare_embeddings command."""

    def test_run_with_empty_directory(self, tmp_path, monkeypatch):
        """Test with completely empty directory."""
        # ARRANGE
        _patch_discovery(monkeypatch, pdfs=[], inputs=["empty_dir"])
        cmd = PrepareEmbeddingsCommand(output_dir=str(tmp_path / "outputs"))

        # ACT
        result = cmd.run(["empty_dir"])

        # ASSERT
        assert result == 2

    def test_run_with_non_pdf_files(self, tmp_path, monkeypatch):
        """Test with non-PDF files in directory."""
        # ARRANGE
        (tmp_path / "doc.txt").write_text("text file")
        (tmp_path / "image.png").write_text("fake png")
        _patch_discovery(monkeypatch, pdfs=[], inputs=["test_dir"])
        cmd = PrepareEmbeddingsCommand(output_dir=str(tmp_path / "outputs"))

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 2

    def test_chunks_with_empty_text(self, tmp_path, monkeypatch):
        """Test chunks with empty text are skipped."""
        # ARRANGE
        (tmp_path / "test.md").write_text("# Test\n\n\n\nContent.")
        _patch_discovery(monkeypatch)
        cmd = PrepareEmbeddingsCommand(
            output_dir=str(tmp_path / "outputs"), chunk_size=100, overlap=10
        )

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0


class TestPrepareEmbeddingsCommandIntegration:
    """Integration tests for the prepare_embeddings command."""

    def test_full_prepare_workflow(self, tmp_path, monkeypatch):
        """Test complete workflow from PDF to embeddings preparation."""
        # ARRANGE
        (tmp_path / "test.md").write_text("# Test\n\nContent here.")
        (tmp_path / "test.pdf").touch()
        _patch_discovery(monkeypatch, pdfs=[tmp_path / "test.pdf"])
        output_dir = tmp_path / "outputs"
        cmd = PrepareEmbeddingsCommand(
            output_dir=str(output_dir), chunk_size=100, overlap=10
        )

        # ACT
        result = cmd.run(["test_dir"])

        # ASSERT
        assert result == 0
        json_files = list(output_dir.glob("*.json"))
        assert len(json_files) > 0
