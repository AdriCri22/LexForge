"""Pruebas de EmbeddingGemma vía llama.cpp con una capa HTTP falsa.

No se arranca ningún servidor ni se carga ningún modelo: el transporte y el
lanzador de procesos son dobles de prueba.
"""

from __future__ import annotations

import io
import json
import math
import urllib.error
from pathlib import Path

import pytest

from vectorize.base import Vectorization
from vectorize.internal.application.use_cases import (
    VectorizeBatchUseCase,
    VectorizeChunksUseCase,
)
from vectorize.internal.domain.entities import GEMMA_MODEL_NAME, VectorizationData
from vectorize.internal.domain.exceptions import (
    EmbeddingAPIError,
    EmbeddingModelNotFoundError,
)
from vectorize.internal.infrastructure.embedding import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    LlamaEmbeddingClient,
    normalize,
)
from vectorize.internal.infrastructure.persistence import (
    FileEmbeddingReader,
    FileVectorizationWriter,
)


class FakeTransport:
    """Transporte HTTP falso: responde según una secuencia de estados de /health."""

    def __init__(self, health=(200,), reverse=False, embedding=None):
        self._health = list(health)
        self._reverse = reverse
        self._embedding = embedding
        self.health_calls = 0
        self.payloads: list[dict] = []

    def get_status(self, url, timeout):
        self.health_calls += 1
        status = self._health.pop(0) if len(self._health) > 1 else self._health[0]
        if isinstance(status, BaseException):
            raise status
        return status

    def post_json(self, url, payload, timeout):
        self.payloads.append(payload)
        items = [
            {"index": index, "embedding": self._vector(index, text)}
            for index, text in enumerate(payload["input"])
        ]
        if self._reverse:
            items.reverse()
        return {"data": items}

    def _vector(self, index, text):
        if self._embedding is not None:
            return self._embedding(index, text)
        return [float(index + 1), 2.0]


class FakeProcess:
    """Proceso falso de llama-server."""

    def __init__(self):
        self.terminated = False
        self.returncode = None

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.terminated = True


class RecordingLauncher:
    """Lanzador falso que registra los comandos recibidos."""

    def __init__(self):
        self.commands: list[list[str]] = []
        self.process = FakeProcess()

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        return self.process


def _client(tmp_path: Path, transport, launcher=None) -> LlamaEmbeddingClient:
    model = tmp_path / "embeddinggemma-2-Q8_0.gguf"
    model.touch()
    binary = tmp_path / "llama-server"
    binary.touch()
    return LlamaEmbeddingClient(
        model_path=model,
        transport=transport,
        launcher=launcher or RecordingLauncher(),
        binary_path=binary,
        sleep=lambda seconds: None,
    )


class TestDocumentsAndQueries:
    """Orden, prefijos, normalización y lotes de las peticiones."""

    def test_vectors_follow_input_order_even_if_server_reverses_them(self, tmp_path):
        """Los vectores se reordenan por el campo index de la respuesta."""
        # ARRANGE
        client = _client(tmp_path, FakeTransport(reverse=True))

        # ACT
        vectors = client.embed_documents(["a", "b", "c"])

        # ASSERT
        assert vectors[0] == pytest.approx([1 / math.sqrt(5), 2 / math.sqrt(5)])
        assert vectors[1] == pytest.approx([2 / math.sqrt(8), 2 / math.sqrt(8)])

    def test_documents_carry_the_document_prefix(self, tmp_path):
        """Los documentos se envían con el prefijo de documento."""
        # ARRANGE
        transport = FakeTransport()
        client = _client(tmp_path, transport)

        # ACT
        client.embed_documents(["texto"])

        # ASSERT
        assert transport.payloads[0]["input"] == [DOCUMENT_PREFIX + "texto"]

    def test_queries_carry_the_query_prefix(self, tmp_path):
        """Las consultas se envían con el prefijo de búsqueda."""
        # ARRANGE
        transport = FakeTransport()
        client = _client(tmp_path, transport)

        # ACT
        client.embed_query("hola")

        # ASSERT
        assert transport.payloads[0]["input"] == [QUERY_PREFIX + "hola"]

    def test_vectors_are_l2_normalised(self, tmp_path):
        """Cada vector devuelto tiene norma unitaria."""
        # ARRANGE
        transport = FakeTransport(embedding=lambda index, text: [3.0, 4.0])
        client = _client(tmp_path, transport)

        # ACT
        vector = client.get_embedding("x")

        # ASSERT
        assert vector == pytest.approx([0.6, 0.8])

    def test_normalize_keeps_zero_vectors(self):
        """Un vector nulo no se divide entre cero."""
        # ARRANGE
        zero = [0.0, 0.0]

        # ACT
        result = normalize(zero)

        # ASSERT
        assert result == [0.0, 0.0]

    def test_documents_are_sent_in_batches_of_two(self, tmp_path):
        """Nueve documentos viajan en peticiones de 2, 2, 2, 2 y 1."""
        # ARRANGE
        transport = FakeTransport()
        client = _client(tmp_path, transport)
        texts = [f"chunk {index}" for index in range(9)]

        # ACT
        vectors = client.embed_documents(texts)

        # ASSERT
        assert [len(payload["input"]) for payload in transport.payloads] == [2, 2, 2, 2, 1]
        assert len(vectors) == 9

    def test_http_error_message_includes_response_body(self, tmp_path):
        """Un error HTTP del servidor incluye el texto de la respuesta en la excepción."""
        # ARRANGE
        class RejectingTransport(FakeTransport):
            def post_json(self, url, payload, timeout):
                body = io.BytesIO(b'{"error": "input is too large for the context"}')
                raise urllib.error.HTTPError(url, 500, "Internal Server Error", {}, body)

        client = _client(tmp_path, RejectingTransport())

        # ACT
        with pytest.raises(EmbeddingAPIError) as exc_info:
            client.embed_documents(["texto"])

        # ASSERT
        assert "input is too large for the context" in str(exc_info.value)


class TestServerLifecycle:
    """Arranque y parada de llama-server."""

    def test_server_is_started_with_large_batch_and_context_flags(self, tmp_path):
        """llama-server arranca con contexto 16384 y lotes físico y lógico de 4096."""
        # ARRANGE
        launcher = RecordingLauncher()
        client = _client(tmp_path, FakeTransport(health=(ConnectionRefusedError(), 200)), launcher)

        # ACT
        client.get_embedding("x")

        # ASSERT
        command = launcher.commands[0]
        assert command[command.index("-c") + 1] == "16384"
        assert command[command.index("-b") + 1] == "4096"
        assert command[command.index("-ub") + 1] == "4096"

    def test_server_is_not_started_when_one_answers(self, tmp_path):
        """Si ya hay un servidor respondiendo, no se lanza ninguno."""
        # ARRANGE
        launcher = RecordingLauncher()
        client = _client(tmp_path, FakeTransport(health=(200,)), launcher)

        # ACT
        client.get_embedding("x")

        # ASSERT
        assert launcher.commands == []

    def test_server_is_started_when_nobody_answers(self, tmp_path):
        """Sin respuesta en la URL se arranca llama-server con los parámetros fijados."""
        # ARRANGE
        launcher = RecordingLauncher()
        transport = FakeTransport(
            health=(ConnectionRefusedError(), 503, 200)
        )
        client = _client(tmp_path, transport, launcher)

        # ACT
        client.get_embedding("x")

        # ASSERT
        command = launcher.commands[0]
        assert command[0].endswith("llama-server")
        assert "--embedding" in command
        assert command[command.index("--port") + 1] == "8082"
        assert command[command.index("-c") + 1] == "16384"
        assert "--no-warmup" in command

    def test_close_stops_the_server_it_started(self, tmp_path):
        """close() detiene el proceso arrancado por el cliente."""
        # ARRANGE
        launcher = RecordingLauncher()
        client = _client(
            tmp_path, FakeTransport(health=(ConnectionRefusedError(), 200)), launcher
        )
        client.get_embedding("x")

        # ACT
        client.close()

        # ASSERT
        assert launcher.process.terminated is True

    def test_missing_gguf_gives_clear_spanish_error(self, tmp_path, monkeypatch):
        """Sin GGUF, la creación del cliente de Gemma falla con un mensaje claro."""
        # ARRANGE
        monkeypatch.setenv("LEXFORGE_EMBEDDING_GGUF", str(tmp_path / "falta.gguf"))
        instance = Vectorization(model_name=GEMMA_MODEL_NAME)

        # ACT
        with pytest.raises(EmbeddingModelNotFoundError) as exc_info:
            instance._create_embedding_client()

        # ASSERT
        assert "ggml-org/embeddinggemma-2-GGUF" in str(exc_info.value)
        assert "tools/models" in str(exc_info.value)

    def test_gemma_model_maps_to_llama_client(self, tmp_path, monkeypatch):
        """El nombre google/embeddinggemma-2 usa el cliente llama.cpp."""
        # ARRANGE
        model = tmp_path / "gemma.gguf"
        model.touch()
        monkeypatch.setenv("LEXFORGE_EMBEDDING_GGUF", str(model))
        instance = Vectorization(model_name=GEMMA_MODEL_NAME)

        # ACT
        client = instance._create_embedding_client()

        # ASSERT
        assert isinstance(client, LlamaEmbeddingClient)


class TestPersistedMetadata:
    """Metadatos guardados junto a los vectores."""

    def test_vectors_file_records_model_runtime_and_prefixes(self, tmp_path):
        """El JSON de vectores registra modelo, runtime, prefijos y dimensiones."""
        # ARRANGE
        client = _client(tmp_path, FakeTransport())
        chunks = [{"text": "uno", "size": 1, "start_paragraph": "uno"}]
        use_case = VectorizeChunksUseCase(
            embedding_client=client,
            vectorization_writer=FileVectorizationWriter(),
            model_name=GEMMA_MODEL_NAME,
        )

        # ACT
        use_case.execute(chunks, tmp_path, "doc.pdf")

        # ASSERT
        data = json.loads((tmp_path / "vectors_doc.pdf.json").read_text(encoding="utf-8"))
        assert data["model"] == "google/embeddinggemma-2"
        assert data["runtime"] == "llama.cpp GGUF Q8_0"
        assert data["document_prefix"] == "title: none | text: "
        assert data["query_prefix"] == "task: search result | query: "
        assert data["dimensions"] == 2

    def test_vectorization_data_stays_backward_compatible(self):
        """Un JSON antiguo sin metadatos se carga y se serializa sin ellos."""
        # ARRANGE
        old = {"source_pdf": "a.pdf", "model": "m", "vectors": [], "total_vectors": 0}

        # ACT
        data = VectorizationData.from_dict(old)

        # ASSERT
        assert data.runtime is None
        assert "runtime" not in data.to_dict()

    def test_batch_closes_the_client_once_at_the_end(self, tmp_path):
        """El caso de uso por lotes cierra el cliente en un finally, una sola vez."""
        # ARRANGE
        class RecordingClient:
            closed = 0

            def get_embedding(self, text):
                return [1.0]

            def close(self):
                RecordingClient.closed += 1

        input_dir = tmp_path / "in"
        input_dir.mkdir()
        (input_dir / "a.json").write_text(
            json.dumps(
                {
                    "source_pdf": "a.pdf",
                    "chunks": [{"text": "hola", "size": 1, "start_paragraph": "hola"}],
                }
            ),
            encoding="utf-8",
        )
        use_case = VectorizeBatchUseCase(
            embedding_client=RecordingClient(),
            embedding_reader=FileEmbeddingReader(),
            vectorization_writer=FileVectorizationWriter(),
            model_name="custom",
        )

        # ACT
        use_case.execute(input_dir, tmp_path / "out")

        # ASSERT
        assert RecordingClient.closed == 1


class FlakyEmbeddingClient:
    """Cliente falso que falla al vectorizar el texto 'fail'."""

    batch_size = 1

    def embed_documents(self, texts):
        if "fail" in texts:
            raise EmbeddingAPIError("servidor caído")
        return [[1.0, 0.0] for _ in texts]


class TestPartialFailures:
    """Un chunk fallido invalida el fichero completo y el lote lo cuenta como fallido."""

    def test_file_with_a_failed_chunk_is_not_written(self, tmp_path):
        """Si un chunk falla, no se escribe el fichero de vectores y se reporta error."""
        # ARRANGE
        chunks = [
            {"text": "ok", "size": 1, "start_paragraph": "ok"},
            {"text": "fail", "size": 1, "start_paragraph": "fail"},
        ]
        use_case = VectorizeChunksUseCase(FlakyEmbeddingClient(), FileVectorizationWriter())

        # ACT
        result = use_case.execute(chunks, tmp_path / "out", "doc.pdf")

        # ASSERT
        assert "error" in result
        assert not (tmp_path / "out" / "vectors_doc.pdf.json").exists()

    def test_batch_counts_file_with_a_failed_chunk_as_failed(self, tmp_path):
        """El resumen del lote cuenta como fallido el archivo con un chunk fallido."""
        # ARRANGE
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        for name, text in (("a", "ok"), ("b", "fail")):
            (input_dir / f"{name}.json").write_text(
                json.dumps(
                    {
                        "source_pdf": f"{name}.pdf",
                        "chunks": [{"text": text, "size": 1, "start_paragraph": text}],
                    }
                ),
                encoding="utf-8",
            )
        use_case = VectorizeBatchUseCase(
            embedding_client=FlakyEmbeddingClient(),
            embedding_reader=FileEmbeddingReader(),
            vectorization_writer=FileVectorizationWriter(),
        )

        # ACT
        result = use_case.execute(input_dir, tmp_path / "out")

        # ASSERT
        assert result["total_files"] == 2
        assert result["successful"] == 1
        assert result["failed"] == 1
        assert (tmp_path / "out" / "vectors_a.pdf.json").exists()
        assert not (tmp_path / "out" / "vectors_b.pdf.json").exists()
