"""Cliente de embeddings para Google Gemini."""

from __future__ import annotations

from vectorize.internal.domain.entities import DEFAULT_MODEL_NAME
from vectorize.internal.domain.exceptions import EmbeddingAPIError

# Usar el nuevo paquete google.genai (el anterior google.generativeai está deprecated)
try:
    from google import genai

    USE_NEW_PACKAGE = True
except ImportError:
    import google.generativeai as genai

    USE_NEW_PACKAGE = False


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