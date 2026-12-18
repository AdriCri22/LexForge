"""Integration tests for the vectorize module.

Integration tests test the module end-to-end, including interactions
between different modules and real (not mocked) dependencies where appropriate.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from vectorize.base import Vectorization
from vectorize.internal.application.ports import EmbeddingClient
from vectorize.internal.application.use_cases import (
    VectorizeChunksUseCase,
)
from vectorize.internal.infrastructure.persistence import FileVectorizationWriter

LOCAL_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class TestEndToEndWorkflow:
    """Tests for the end-to-end workflow of vectorization."""

    def test_vectorize_chunks_workflow(self):
        """Test the complete workflow of vectorizing chunks."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create instance with mocked embedding
            instance = Vectorization(model_name=LOCAL_MODEL_NAME)

            chunks = [
                {"text": "Test chunk 1", "size": 10, "start_paragraph": "Test"},
                {"text": "Test chunk 2", "size": 10, "start_paragraph": "Test"},
            ]

            # Mock the embedding API call at the client level
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2, 0.3]):
                # ACT
                result = instance.vectorize_chunks(chunks, tmpdir_path, "test.pdf")

            # ASSERT
            # Verify result structure
            assert "source_pdf" in result
            assert "model" in result
            assert "vectors" in result
            assert "total_vectors" in result
            assert result["total_vectors"] == 2
            assert len(result["vectors"]) == 2

            # Verify output file was created
            output_files = list(tmpdir_path.glob("vectors_*.json"))
            assert len(output_files) == 1

            # Verify output content
            with open(output_files[0], "r", encoding="utf-8") as f:
                data = json.load(f)
                assert data["source_pdf"] == "test.pdf"
                assert data["model"] == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                assert len(data["vectors"]) == 2

    def test_vectorize_file_workflow(self):
        """Test the complete workflow of vectorizing a file."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create input JSON file
            input_file = tmpdir_path / "test_embeddings.json"
            input_data = {
                "source_pdf": "test.pdf",
                "chunks": [
                    {"text": "Chunk 1", "size": 10, "start_paragraph": "Chunk 1"},
                    {"text": "Chunk 2", "size": 10, "start_paragraph": "Chunk 2"},
                ],
                "chunk_size": 300,
                "overlap": 40,
            }
            input_file.write_text(json.dumps(input_data))

            # Create instance with mocked embedding
            instance = Vectorization(model_name=LOCAL_MODEL_NAME)

            # Mock the embedding API call at the client level
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2, 0.3]):
                # ACT
                result = instance.vectorize_file(input_file, tmpdir_path)

            # ASSERT
            # Verify result structure
            assert "source_pdf" in result
            assert "model" in result
            assert "vectors" in result
            assert "total_vectors" in result
            assert result["total_vectors"] == 2

            # Verify output file was created
            output_files = list(tmpdir_path.glob("vectors_*.json"))
            assert len(output_files) == 1


class TestVectorizeBatchWorkflow:
    """Tests for the batch vectorization workflow."""

    def test_run_batch_workflow(self):
        """Test the complete batch vectorization workflow."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            input_dir = tmpdir_path / "input"
            output_dir = tmpdir_path / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Create multiple input JSON files
            for i in range(3):
                input_file = input_dir / f"test_{i}_embeddings.json"
                input_data = {
                    "source_pdf": f"test_{i}.pdf",
                    "chunks": [
                        {"text": f"Chunk 1 from {i}", "size": 10, "start_paragraph": "Chunk 1"},
                    ],
                    "chunk_size": 300,
                    "overlap": 40,
                }
                input_file.write_text(json.dumps(input_data))

            # Create instance with mocked embedding
            instance = Vectorization(model_name=LOCAL_MODEL_NAME)

            # Mock the embedding API call at the client level
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2, 0.3]):
                # ACT
                result = instance.run_batch(input_dir, output_dir)

            # ASSERT
            # Verify result structure
            assert "total_files" in result
            assert "successful" in result
            assert "results" in result
            assert result["total_files"] == 3
            assert result["successful"] == 3

            # Verify output files were created
            output_files = list(output_dir.glob("vectors_*.json"))
            assert len(output_files) == 3


class TestInterfaceContract:
    """Tests that verify the interface contract is respected."""

    def test_vectorize_chunks_contract(self):
        """Test that vectorize_chunks returns expected structure."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)
        chunks = [
            {"text": "Test chunk", "size": 10, "start_paragraph": "Test"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2]):
                # ACT
                result = instance.vectorize_chunks(chunks, Path(tmpdir), "test.pdf")

        # ASSERT
        # Verify required keys
        required_keys = {"source_pdf", "model", "vectors", "total_vectors"}
        assert required_keys.issubset(set(result.keys()))

        # Verify types
        assert isinstance(result["vectors"], list)
        assert isinstance(result["total_vectors"], int)
        assert isinstance(result["model"], str)

    def test_vectorize_file_contract(self):
        """Test that vectorize_file returns expected structure."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Create input file
            input_file = tmpdir_path / "test.json"
            input_data = {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test", "size": 4, "start_paragraph": "Test"}],
            }
            input_file.write_text(json.dumps(input_data))

            instance = Vectorization(model_name=LOCAL_MODEL_NAME)

            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2]):
                # ACT
                result = instance.vectorize_file(input_file, tmpdir_path)

        # ASSERT
        required_keys = {"source_pdf", "model", "vectors", "total_vectors"}
        assert required_keys.issubset(set(result.keys()))

    def test_run_batch_contract(self):
        """Test that run_batch returns expected structure."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            input_dir = tmpdir_path / "input"
            output_dir = tmpdir_path / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Create one input file
            input_file = input_dir / "test.json"
            input_data = {
                "source_pdf": "test.pdf",
                "chunks": [{"text": "Test", "size": 4, "start_paragraph": "Test"}],
            }
            input_file.write_text(json.dumps(input_data))

            instance = Vectorization(model_name=LOCAL_MODEL_NAME)

            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2]):
                # ACT
                result = instance.run_batch(input_dir, output_dir)

        # ASSERT
        required_keys = {"total_files", "successful", "results"}
        assert required_keys.issubset(set(result.keys()))
        assert isinstance(result["total_files"], int)
        assert isinstance(result["successful"], int)
        assert isinstance(result["results"], list)


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_chunks(self):
        """Test vectorizing empty chunks list."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2]):
                # ACT
                result = instance.vectorize_chunks([], Path(tmpdir), "test.pdf")

        # ASSERT
        assert result["total_vectors"] == 0
        assert result["vectors"] == []

    def test_chunks_with_empty_text(self):
        """Test vectorizing chunks with empty text."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)
        chunks = [
            {"text": "", "size": 0, "start_paragraph": ""},
            {"text": "Valid chunk", "size": 10, "start_paragraph": "Valid"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding', return_value=[0.1, 0.2]):
                # ACT
                result = instance.vectorize_chunks(chunks, Path(tmpdir), "test.pdf")

        # ASSERT
        # Should skip empty chunk
        assert result["total_vectors"] == 1

    def test_missing_input_file(self):
        """Test vectorizing missing input file."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)

        with tempfile.TemporaryDirectory() as tmpdir:
            # ACT
            result = instance.vectorize_file(Path("nonexistent.json"), Path(tmpdir))

        # ASSERT
        assert "error" in result

    def test_empty_input_directory(self):
        """Test batch vectorization with empty input directory."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            input_dir = tmpdir_path / "input"
            output_dir = tmpdir_path / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # ACT
            result = instance.run_batch(input_dir, output_dir)

        # ASSERT
        assert "error" in result
        assert result["error"] == "No input files found"


class TestUseCaseIntegration:
    """Tests for the use case integration."""

    def test_chunks_use_case_with_real_writer(self):
        """Test chunks use case with real file writer."""
        # ARRANGE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            mock_client = MagicMock(spec=EmbeddingClient)
            mock_client.get_embedding.return_value = [0.1, 0.2, 0.3]

            use_case = VectorizeChunksUseCase(
                embedding_client=mock_client,
                vectorization_writer=FileVectorizationWriter(),
            )
            chunks = [
                {"text": "Test chunk", "size": 10, "start_paragraph": "Test"},
            ]

            # ACT
            result = use_case.execute(chunks, tmpdir_path, "test.pdf")

            # ASSERT
            assert result["total_vectors"] == 1

            # Verify output file
            output_files = list(tmpdir_path.glob("vectors_*.json"))
            assert len(output_files) == 1