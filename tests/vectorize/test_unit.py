"""Unit tests for the vectorize module."""

from __future__ import annotations

from pathlib import Path

import pytest

from vectorize.base import Vectorization
from vectorize.interface import VectorizationABC
from vectorize.internal.domain.entities import (
    Vector,
    VectorizationData,
    get_default_output_dir,
)

LOCAL_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class TestVectorizationABC:
    """Tests for the VectorizationABC base class."""

    def test_init_default_values(self):
        """Test default initialization values."""
        # ARRANGE

        # ACT
        instance = Vectorization()

        # ASSERT
        assert instance.model_name == "google/embeddinggemma-2"
        assert "vectors" in instance.output_dir
        assert "chunks" in instance.input_dir

    def test_init_custom_values(self):
        """Test custom initialization values."""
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

    def test_properties(self):
        """Test that properties return correct values."""
        # ARRANGE

        # ACT
        instance = Vectorization()

        # ASSERT
        assert instance.model_name == "google/embeddinggemma-2"
        assert "vectors" in instance.output_dir
        assert "chunks" in instance.input_dir

    def test_abstract_method_required(self):
        """Test that VectorizationABC is abstract."""
        # ARRANGE

        # ACT
        with pytest.raises(TypeError) as exc_info:
            VectorizationABC()

        # ASSERT
        assert isinstance(exc_info.value, TypeError)


class TestVectorization:
    """Tests for the Vectorization class."""

    def test_is_subclass_of_abc(self):
        """Test that implementation is subclass of ABC."""
        # ARRANGE

        # ACT
        is_subclass = issubclass(Vectorization, VectorizationABC)

        # ASSERT
        assert is_subclass

    def test_vectorize_chunks_empty(self, tmp_path, monkeypatch):
        """Test vectorizing empty chunks list."""
        # ARRANGE
        instance = Vectorization()
        output_dir = tmp_path
        monkeypatch.setattr(
            "vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding",
            lambda self, text: [0.1, 0.2, 0.3],
        )

        # ACT
        result = instance.vectorize_chunks([], output_dir, "test.pdf")

        # ASSERT
        assert result["total_vectors"] == 0
        assert result["vectors"] == []

    def test_uses_google_client_for_gemini_models(self):
        """Test that gemini model names keep using the Google client."""
        # ARRANGE
        instance = Vectorization(model_name="gemini-1.5-flash")

        # ACT
        client = instance._create_embedding_client()

        # ASSERT
        assert type(client).__name__ == "GoogleEmbeddingClient"

    def test_vectorize_chunks_structure_without_api(self, tmp_path, monkeypatch):
        """Test that vectorize_chunks returns correct structure without API calls."""
        # ARRANGE
        instance = Vectorization(model_name=LOCAL_MODEL_NAME)
        chunks = [
            {"text": "Test chunk 1", "size": 10, "start_paragraph": "Test"},
            {"text": "Test chunk 2", "size": 10, "start_paragraph": "Test"},
        ]
        output_dir = tmp_path
        monkeypatch.setattr(
            "vectorize.internal.infrastructure.embedding.LocalEmbeddingClient.get_embedding",
            lambda self, text: [0.1, 0.2, 0.3],
        )

        # ACT
        result = instance.vectorize_chunks(chunks, output_dir, "test.pdf")

        # ASSERT
        assert "source_pdf" in result
        assert "model" in result
        assert "vectors" in result
        assert "total_vectors" in result
        assert result["total_vectors"] == 2
        assert len(result["vectors"]) == 2
        for v in result["vectors"]:
            assert "chunk_index" in v
            assert "text" in v
            assert "embedding" in v
            assert "size" in v
            assert "source_pdf" in v
            assert v["embedding"] == [0.1, 0.2, 0.3]


class TestVectorData:
    """Tests for the Vector domain entity."""

    def test_to_dict(self):
        """Test serialization to dict."""
        # ARRANGE
        vector = Vector(
            chunk_index=0,
            text="Test",
            embedding=[0.1, 0.2],
            size=4,
            source_pdf="test.pdf",
        )

        # ACT
        d = vector.to_dict()

        # ASSERT
        assert d["chunk_index"] == 0
        assert d["text"] == "Test"
        assert d["embedding"] == [0.1, 0.2]
        assert d["size"] == 4
        assert d["source_pdf"] == "test.pdf"

    def test_from_dict(self):
        """Test deserialization from dict."""
        # ARRANGE
        d = {
            "chunk_index": 0,
            "text": "Test",
            "embedding": [0.1, 0.2],
            "size": 4,
            "source_pdf": "test.pdf",
        }

        # ACT
        vector = Vector.from_dict(d)

        # ASSERT
        assert vector.chunk_index == 0
        assert vector.text == "Test"
        assert vector.embedding == [0.1, 0.2]


class TestVectorizationData:
    """Tests for the VectorizationData domain entity."""

    def test_to_dict(self):
        """Test serialization to dict."""
        # ARRANGE
        vectors = [
            Vector(chunk_index=0, text="Test", embedding=[0.1], size=4, source_pdf="test.pdf")
        ]
        data = VectorizationData(
            source_pdf="test.pdf",
            model="gemini-1.5-flash",
            vectors=vectors,
            total_vectors=1,
        )

        # ACT
        d = data.to_dict()

        # ASSERT
        assert d["source_pdf"] == "test.pdf"
        assert d["model"] == "gemini-1.5-flash"
        assert len(d["vectors"]) == 1
        assert d["total_vectors"] == 1

    def test_from_dict(self):
        """Test deserialization from dict."""
        # ARRANGE
        d = {
            "source_pdf": "test.pdf",
            "model": "gemini-1.5-flash",
            "vectors": [
                {"chunk_index": 0, "text": "Test", "embedding": [0.1], "size": 4, "source_pdf": "test.pdf"}
            ],
            "total_vectors": 1,
        }

        # ACT
        data = VectorizationData.from_dict(d)

        # ASSERT
        assert data.source_pdf == "test.pdf"
        assert data.model == "gemini-1.5-flash"
        assert len(data.vectors) == 1


class TestGetDefaultOutputDir:
    """Tests for the get_default_output_dir function."""

    def test_returns_path(self):
        """Test that function returns a Path."""
        # ARRANGE

        # ACT
        path = get_default_output_dir()

        # ASSERT
        assert isinstance(path, Path)
        assert path.name == "vectors"


class TestVectorizeFileFunction:
    """Tests for the vectorize_file convenience function."""

    def test_function_exists(self):
        """Test that the function exists and is callable."""
        # ARRANGE
        from vectorize.base import vectorize_file

        # ACT
        is_callable = callable(vectorize_file)

        # ASSERT
        assert is_callable


class TestRunBatchFunction:
    """Tests for the run_batch convenience function."""

    def test_function_exists(self):
        """Test that the function exists and is callable."""
        # ARRANGE
        from vectorize.base import run_batch

        # ACT
        is_callable = callable(run_batch)

        # ASSERT
        assert is_callable
