"""Clientes de embeddings: local (Hugging Face), Google Gemini y llama.cpp.

``LlamaEmbeddingClient`` habla con ``llama-server`` (POST /v1/embeddings) y,
si ningún servidor responde en su URL, arranca ``tools/llama/bin/llama-server``
con el GGUF de EmbeddingGemma y lo detiene al cerrar el cliente.
"""

from __future__ import annotations

import atexit
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from vectorize.internal.domain.entities import DEFAULT_MODEL_NAME
from vectorize.internal.domain.exceptions import (
    EmbeddingAPIError,
    EmbeddingModelNotFoundError,
    EmbeddingServerError,
)

# Usar el nuevo paquete google.genai (el anterior google.generativeai está deprecated)
try:
    from google import genai

    USE_NEW_PACKAGE = True
except ImportError:
    import google.generativeai as genai

    USE_NEW_PACKAGE = False


@lru_cache(maxsize=2)
def _load_local_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


LLAMA_RUNTIME = "llama.cpp GGUF Q8_0"
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "
DEFAULT_SERVER_URL = "http://127.0.0.1:8082"
DEFAULT_CONTEXT_SIZE = 16384
DEFAULT_BATCH_SIZE = 4096
EMBEDDING_REQUEST_BATCH_SIZE = 2
SERVER_START_TIMEOUT_SECONDS = 180
SERVER_POLL_INTERVAL_SECONDS = 0.5
SERVER_STOP_TIMEOUT_SECONDS = 10
REQUEST_TIMEOUT_SECONDS = 300
PROJECT_ROOT_MARKER = "pyproject.toml"


def _project_root() -> Path:
    """Raíz del proyecto (donde está pyproject.toml)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / PROJECT_ROOT_MARKER).exists():
            return parent
    return Path.cwd()


def llama_server_binary() -> Path:
    """Ruta de ``llama-server`` dentro de tools/llama/bin (.exe solo en Windows)."""
    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    return _project_root() / "tools" / "llama" / "bin" / name


class HttpTransport(Protocol):
    """Capa HTTP inyectable: permite probar el cliente sin servidor real."""

    def get_status(self, url: str, timeout: float) -> int:
        """Devuelve el código HTTP; lanza OSError si nadie responde."""
        ...

    def post_json(self, url: str, payload: dict[str, Any], timeout: float) -> Any:
        """Envía JSON y devuelve el cuerpo decodificado."""
        ...


class UrllibTransport:
    """Transporte HTTP real basado en la biblioteca estándar (urllib)."""

    def get_status(self, url: str, timeout: float) -> int:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return int(response.status)
        except urllib.error.HTTPError as exc:
            return int(exc.code)

    def post_json(self, url: str, payload: dict[str, Any], timeout: float) -> Any:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))


def normalize(vector: Sequence[float]) -> list[float]:
    """Normaliza un vector a norma L2 unitaria (sin cambios si es nulo)."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [float(value) for value in vector]
    return [float(value) / norm for value in vector]


class LlamaEmbeddingClient:
    """Embeddings de EmbeddingGemma servidos por llama.cpp (GGUF Q8_0).

    Los documentos se envían en lotes de ``batch_size`` con el prefijo de
    documento y las consultas con el prefijo de búsqueda. Cada vector se
    normaliza en L2. Usar ``close()`` (o ``with``) para detener el servidor
    si este cliente lo arrancó.
    """

    batch_size = EMBEDDING_REQUEST_BATCH_SIZE
    document_prefix = DOCUMENT_PREFIX
    query_prefix = QUERY_PREFIX

    def __init__(
        self,
        model_path: Path,
        server_url: str = DEFAULT_SERVER_URL,
        *,
        transport: HttpTransport | None = None,
        launcher: Callable[..., Any] | None = None,
        binary_path: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model_path = Path(model_path)
        self._server_url = server_url.rstrip("/")
        self._transport: HttpTransport = transport or UrllibTransport()
        self._launcher: Callable[..., Any] = launcher or subprocess.Popen
        self._binary_path = binary_path or llama_server_binary()
        self._sleep = sleep
        self._monotonic = monotonic
        self._process: Any | None = None
        self._atexit_registered = False

    def __enter__(self) -> LlamaEmbeddingClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def describe(self) -> dict[str, str]:
        """Metadatos que se guardan junto a los vectores."""
        return {
            "runtime": LLAMA_RUNTIME,
            "document_prefix": DOCUMENT_PREFIX,
            "query_prefix": QUERY_PREFIX,
        }

    def get_embedding(self, text: str) -> list[float]:
        """Embedding de un documento (port EmbeddingClient)."""
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeddings de documentos, en el mismo orden que ``texts``."""
        return self._embed([DOCUMENT_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embedding de una consulta de búsqueda."""
        return self._embed([QUERY_PREFIX + text])[0]

    def _embed(self, inputs: Sequence[str]) -> list[list[float]]:
        self._ensure_server()
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), self.batch_size):
            batch = list(inputs[start : start + self.batch_size])
            vectors.extend(self._request_batch(batch))
        return vectors

    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            body = self._transport.post_json(
                f"{self._server_url}/v1/embeddings",
                {"input": batch},
                REQUEST_TIMEOUT_SECONDS,
            )
            items = sorted(body["data"], key=lambda item: item.get("index", 0))
            vectors = [normalize(item["embedding"]) for item in items]
        except urllib.error.HTTPError as exc:
            detail = _response_text(exc)
            raise EmbeddingAPIError(
                f"Error getting llama.cpp embedding: HTTP {exc.code} {exc.reason}: {detail}",
                exc,
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise EmbeddingAPIError(f"Error getting llama.cpp embedding: {exc}", exc)
        if len(vectors) != len(batch):
            raise EmbeddingAPIError(
                f"llama-server devolvió {len(vectors)} vectores para {len(batch)} textos"
            )
        return vectors

    def _ensure_server(self) -> None:
        if self._process is None and not self._server_answers():
            self._process = self._start_server()
        self._wait_until_healthy()

    def _server_answers(self) -> bool:
        try:
            self._transport.get_status(f"{self._server_url}/health", timeout=2)
        except OSError:
            return False
        return True

    def _start_server(self) -> Any:
        if not self._binary_path.is_file():
            raise EmbeddingModelNotFoundError(
                f"No se encontró llama-server en {self._binary_path}. "
                "Descomprime los binarios de llama.cpp en tools/llama/bin."
            )
        if not self._model_path.is_file():
            raise EmbeddingModelNotFoundError(_missing_gguf_message(self._model_path))
        host, port = _host_and_port(self._server_url)
        command = [
            str(self._binary_path),
            "-m", str(self._model_path),
            "--embedding",
            "--host", host,
            "--port", str(port),
            "-c", str(DEFAULT_CONTEXT_SIZE),
            "-b", str(DEFAULT_BATCH_SIZE),
            "-ub", str(DEFAULT_BATCH_SIZE),
            "-np", "1",
            "--no-webui",
            "--no-warmup",
        ]
        try:
            process = self._launcher(
                command,
                cwd=str(self._binary_path.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise EmbeddingServerError(f"No se pudo arrancar llama-server: {exc}", exc)
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True
        return process

    def _wait_until_healthy(self) -> None:
        deadline = self._monotonic() + SERVER_START_TIMEOUT_SECONDS
        while True:
            if self._is_ready():
                return
            if self._process is not None and self._process.poll() is not None:
                raise EmbeddingServerError(
                    "llama-server terminó antes de estar listo "
                    f"(código {self._process.returncode})."
                )
            if self._monotonic() >= deadline:
                raise EmbeddingServerError(
                    "llama-server no respondió en /health tras "
                    f"{SERVER_START_TIMEOUT_SECONDS} segundos."
                )
            self._sleep(SERVER_POLL_INTERVAL_SECONDS)

    def _is_ready(self) -> bool:
        try:
            return self._transport.get_status(
                f"{self._server_url}/health", timeout=2
            ) == 200
        except OSError:
            return False

    def close(self) -> None:
        """Detiene el servidor si lo arrancó este cliente (idempotente)."""
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=SERVER_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()


def _host_and_port(server_url: str) -> tuple[str, int]:
    parts = urlsplit(server_url)
    return parts.hostname or "127.0.0.1", parts.port or 8082


def _response_text(exc: urllib.error.HTTPError) -> str:
    """Cuerpo de la respuesta HTTP de error, para incluirlo en el mensaje."""
    try:
        return exc.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _missing_gguf_message(path: Path) -> str:
    return (
        f"No se encontró el modelo GGUF de EmbeddingGemma en {path}. "
        "Descarga ggml-org/embeddinggemma-2-GGUF (embeddinggemma-2-Q8_0.gguf) "
        "dentro de tools/models, o define LEXFORGE_EMBEDDING_GGUF con su ruta."
    )


def check_gguf_available(path: Path) -> Path:
    """Valida que el GGUF exista y lo devuelve; error claro en español si falta."""
    if not Path(path).is_file():
        raise EmbeddingModelNotFoundError(_missing_gguf_message(Path(path)))
    return Path(path)


class LocalEmbeddingClient:
    """Cliente para obtener embeddings en local con sentence-transformers."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name

    def get_embedding(self, text: str) -> list[float]:
        """Obtiene el embedding local de un texto dado."""
        try:
            vector = _load_local_model(self._model_name).encode(
                text, normalize_embeddings=True
            )
            return [float(value) for value in vector]
        except Exception as exc:
            raise EmbeddingAPIError(f"Error getting local embedding: {exc}", exc)


class GoogleEmbeddingClient:
    """Cliente para obtener embeddings de Google Gemini."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key
        self._client = None

        if self._api_key:
            if USE_NEW_PACKAGE:
                self._client = genai.Client(api_key=self._api_key)
            else:
                genai.configure(api_key=self._api_key)

    def get_embedding(self, text: str) -> list[float]:
        """Obtiene el embedding de Google para un texto dado."""
        try:
            if USE_NEW_PACKAGE:
                # Nuevo paquete google.genai
                if self._client is None:
                    self._client = genai.Client()
                result = self._client.embed_content(
                    model=self._model_name,
                    content=text,
                    task_type="retrieval_document",
                )
                # El nuevo paquete retorna un objeto con .embedding
                if hasattr(result, "embedding"):
                    return list(result.embedding)
                elif isinstance(result, dict):
                    return result.get("embedding", result.get("values", []))
                else:
                    return list(result) if isinstance(result, (list, tuple)) else []
            else:
                # Paquete deprecated google.generativeai
                if self._api_key:
                    genai.configure(api_key=self._api_key)
                result = genai.embed_content(
                    model=self._model_name,
                    content=text,
                    task_type="retrieval_document",
                )
                if isinstance(result, dict):
                    return result.get("embedding", result.get("values", []))
                elif hasattr(result, "embedding"):
                    return list(result.embedding)
                elif hasattr(result, "values"):
                    return list(result.values)
                else:
                    return []
        except Exception as exc:
            raise EmbeddingAPIError(f"Error getting embedding: {exc}", exc)
