"""Clientes de embeddings: local (Hugging Face) y Google Gemini."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from vectorize.internal.domain.entities import DEFAULT_MODEL_NAME
from vectorize.internal.domain.exceptions import EmbeddingAPIError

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
