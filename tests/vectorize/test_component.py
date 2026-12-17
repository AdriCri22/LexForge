"""Component tests for the vectorize module.

Component tests test individual modules in isolation, typically without
external dependencies or with mocked dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from vectorize.base import Vectorization
from vectorize.interface import VectorizationABC, VectorizationInterface
from vectorize.internal.application.ports import (
    EmbeddingClient,
    EmbeddingReader,
    VectorizationWriter,
)
from vectorize.internal.application.use_cases import (
    VectorizeBatchUseCase,
    VectorizeChunksUseCase,
    VectorizeFileUseCase,
)
from vectorize.internal.domain.entities import (
    Vector,
    VectorizationData,
)
from vectorize.internal.infrastructure.persistence import (
    FileEmbeddingReader,
    FileVectorizationWriter,
)


class TestVectorizationInterface:
    """Tests for the VectorizationInterface protocol."""

    def test_protocol_has_required_methods(self):
        """Test that the protocol has the required methods."""
        # ARRANGE

        # ACT
        has_methods = (
            hasattr(VectorizationInterface, "vectorize_chunks"),
            hasattr(VectorizationInterface, "vectorize_file"),
            hasattr(VectorizationInterface, "run_batch"),
        )

        # ASSERT
        assert all(has_methods)


class TestVectorizationABC:
    """Tests for the VectorizationABC base class."""

    def test_abstract_method_required(self):
        """Test that VectorizationABC is abstract."""
        # ARRANGE

        # ACT
        with pytest.raises(TypeError) as exc_info:
            VectorizationABC()

        # ASSERT
        assert isinstance(exc_info.value, TypeError)


class TestVectorizationInitialization:
    """Tests for Vectorization initialization."""

    def test_init_with_defaults(self):
        """Test initialization with default values."""
        # ARRANGE

        # ACT
        instance = Vectorization()

        # ASSERT
        assert (
            instance.model_name
            == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        assert "outputs" in instance.output_dir

    def test_init_with_custom_values(self):
        """Test initialization with custom values."""
        # ARRANGE

        # ACT
        instance = Vectorization(
            model_name="custom-model",
            output_dir="custom_output",
            input_dir="custom_input",
        )

        # ASSERT
        assert instance.model_name == "custom-model"
        assert instance.output_dir == "custom_output"
        assert "custom_input" in instance.input_dir


class TestVectorData:
    """Tests for the Vector domain entity."""

    def test_vector_creation(self):
        """Test creating a Vector."""
        # ARRANGE

        # ACT
        vector = Vector(
            chunk_index=0,
            text="Test",
            embedding=[0.1, 0.2],
            size=4,
            source_pdf="test.pdf",
        )

        # ASSERT
        assert vector.chunk_index == 0
        assert vector.text == "Test"
        assert vector.embedding == [0.1, 0.2]


class TestVectorizeChunksUseCase:
    """Tests for the VectorizeChunksUseCase."""

    def test_execute_with_mocked_client(self, tmp_path):
        """Test use case with mocked embedding client."""
        # ARRANGE
        mock_client = MagicMock(spec=EmbeddingClient)
        mock_client.get_embedding.return_value = [0.1, 0.2, 0.3]
        mock_writer = MagicMock(spec=VectorizationWriter)
        use_case = VectorizeChunksUseCase(
            embedding_client=mock_client,
            vectorization_writer=mock_writer,
        )
        chunks = [
            {"text": "Test chunk 1", "size": 10, "start_paragraph": "Test"},
            {"text": "Test chunk 2", "size": 10, "start_paragraph": "Test"},
        ]

        # ACT
        result = use_case.execute(chunks, tmp_path, "test.pdf")

        # ASSERT
        assert "source_pdf" in result
        assert "model" in result
        assert "vectors" in result
        assert "total_vectors" in result
        assert result["total_vectors"] == 2
        assert len(result["vectors"]) == 2
        mock_client.get_embedding.assert_called()
        mock_writer.write.assert_called_once()

    def test_execute_empty_chunks(self, tmp_path):
        """Test use case with empty chunks."""
        # ARRANGE
        mock_client = MagicMock(spec=EmbeddingClient)
        mock_writer = MagicMock(spec=VectorizationWriter)
        use_case = VectorizeChunksUseCase(
            embedding_client=mock_client,
            vectorization_writer=mock_writer,
        )

        # ACT
        result = use_case.execute([], tmp_path, "test.pdf")

        # ASSERT
        assert result["total_vectors"] == 0
        assert result["vectors"] == []
        mock_client.get_embedding.assert_not_called()


class TestVectorizeFileUseCase:
    """Tests for the VectorizeFileUseCase."""

    def test_execute_with_mocked_reader(self, tmp_path):
        """Test use case with mocked reader."""
        # ARRANGE
        mock_reader = MagicMock(spec=EmbeddingReader)
        mock_reader.read.return_value = {
            "source_pdf": "test.pdf",
            "chunks": [
                {"text": "Chunk 1", "size": 10, "start_paragraph": "Chunk 1"},
                {"text": "Chunk 2", "size": 10, "start_paragraph": "Chunk 2"},
            ],
        }
        mock_client = MagicMock(spec=EmbeddingClient)
        mock_client.get_embedding.return_value = [0.1, 0.2]
        mock_writer = MagicMock(spec=VectorizationWriter)
        use_case = VectorizeFileUseCase(
            embedding_client=mock_client,
            embedding_reader=mock_reader,
            vectorization_writer=mock_writer,
        )

        # ACT
        result = use_case.execute(Path("test.json"), tmp_path)

        # ASSERT
        assert "source_pdf" in result
        assert result["total_vectors"] == 2
        mock_reader.read.assert_called_once()


class TestVectorizeBatchUseCase:
    """Tests for the VectorizeBatchUseCase."""

    def test_execute_no_files(self, tmp_path):
        """Test batch use case with no input files."""
        # ARRANGE
        use_case = VectorizeBatchUseCase(
            embedding_client=MagicMock(spec=EmbeddingClient),
            embedding_reader=FileEmbeddingReader(),
            vectorization_writer=FileVectorizationWriter(),
        )

        # ACT
        result = use_case.execute(tmp_path, tmp_path)

        # ASSERT
        assert "error" in result
        assert result["error"] == "No input files found"


class TestFileEmbeddingReader:
    """Tests for the FileEmbeddingReader infrastructure."""

    def test_read_existing_file(self, tmp_path):
        """Test reading an existing JSON file."""
        # ARRANGE
        test_json = tmp_path / "test.json"
        test_data = {"source_pdf": "test.pdf", "chunks": [{"text": "Test", "size": 4}]}
        test_json.write_text(json.dumps(test_data))
        reader = FileEmbeddingReader()

        # ACT
        data = reader.read(test_json)

        # ASSERT
        assert data == test_data

    def test_read_missing_file(self):
        """Test reading a missing file raises error."""
        # ARRANGE
        reader = FileEmbeddingReader()

        # ACT
        with pytest.raises(Exception) as exc_info:
            reader.read(Path("nonexistent.json"))

        # ASSERT
        assert "nonexistent.json" in str(exc_info.value)


class TestFileVectorizationWriter:
    """Tests for the FileVectorizationWriter infrastructure."""

    def test_write_vectorization_data(self, tmp_path):
        """Test writing vectorization data to JSON."""
        # ARRANGE
        output_path = tmp_path / "output.json"
        vectors = [
            Vector(chunk_index=0, text="Test", embedding=[0.1], size=4, source_pdf="test.pdf")
        ]
        data = VectorizationData(
            source_pdf="test.pdf",
            model="gemini-1.5-flash",
            vectors=vectors,
            total_vectors=1,
        )
        writer = FileVectorizationWriter()

        # ACT
        writer.write(data, output_path)

        # ASSERT
        assert output_path.exists()
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        assert saved["source_pdf"] == "test.pdf"
        assert saved["model"] == "gemini-1.5-flash"
        assert len(saved["vectors"]) == 1


class TestIntegrationBetweenModules:
    """Tests that verify interaction between different modules."""

    def test_import_chain(self):
        """Test that all modules can be imported together."""
        # ARRANGE
        from vectorize.base import Vectorization
        from vectorize.interface import VectorizationInterface  # noqa: F401
        from vectorize.internal.application.use_cases import VectorizeChunksUseCase  # noqa: F401
        from vectorize.internal.domain.entities import VectorizationData  # noqa: F401
        from vectorize.internal.infrastructure.embedding import (  # noqa: F401
            GoogleEmbeddingClient,
            LocalEmbeddingClient,
        )

        # ACT
        instance = Vectorization()

        # ASSERT
        assert instance is not None
        assert hasattr(instance, "vectorize_chunks")
        assert hasattr(instance, "vectorize_file")
        assert hasattr(instance, "run_batch")
