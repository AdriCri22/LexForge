"""Clase base concreta para la vectorización de embeddings.

Implementación por defecto que orquesta los casos de uso.
Esta es la fachada pública que los usuarios del módulo deben usar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vectorize.interface import VectorizationABC
from vectorize.internal.application.use_cases import (
    VectorizeBatchUseCase,
    VectorizeChunksUseCase,
    VectorizeFileUseCase,
)
from vectorize.internal.domain.entities import (
    DEFAULT_MODEL_NAME,
    GEMMA_MODEL_NAME,
    get_default_gguf_path,
)
from vectorize.internal.infrastructure.embedding import (
    GoogleEmbeddingClient,
    LlamaEmbeddingClient,
    LocalEmbeddingClient,
    check_gguf_available,
)
from vectorize.internal.infrastructure.persistence import (
    FileEmbeddingReader,
    FileVectorizationWriter,
)


class Vectorization(VectorizationABC):
    """Vectorización de embeddings con Gemma 2 (llama.cpp), Google o local.

    Esta es la implementación principal que los usuarios deben instanciar.
    Orquesta los casos de uso internos y expone una API simple.
    """

    def vectorize_chunks(
        self,
        chunks: list[dict[str, Any]],
        output_dir: Path,
        source_pdf: str,
    ) -> dict[str, Any]:
        """Vectoriza una lista de chunks y guarda el resultado."""
        use_case = VectorizeChunksUseCase(
            embedding_client=self._create_embedding_client(),
            vectorization_writer=FileVectorizationWriter(),
            model_name=self._model_name,
        )
        return use_case.execute(chunks, output_dir, source_pdf)

    def vectorize_file(
        self,
        input_file: Path,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Vectoriza un archivo JSON de embeddings preparados."""
        resolved_output_dir = (
            output_dir if output_dir is not None else Path(self._output_dir)
        )
        use_case = VectorizeFileUseCase(
            embedding_client=self._create_embedding_client(),
            embedding_reader=FileEmbeddingReader(),
            vectorization_writer=FileVectorizationWriter(),
            model_name=self._model_name,
        )
        return use_case.execute(input_file, resolved_output_dir)

    def run_batch(
        self,
        input_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Ejecuta la vectorización en lote sobre un directorio."""
        resolved_input_dir = input_dir if input_dir is not None else self._input_dir
        resolved_output_dir = (
            output_dir if output_dir is not None else Path(self._output_dir)
        )
        use_case = VectorizeBatchUseCase(
            embedding_client=self._create_embedding_client(),
            embedding_reader=FileEmbeddingReader(),
            vectorization_writer=FileVectorizationWriter(),
            model_name=self._model_name,
        )
        return use_case.execute(resolved_input_dir, resolved_output_dir)

    def _create_embedding_client(
        self,
    ) -> GoogleEmbeddingClient | LlamaEmbeddingClient | LocalEmbeddingClient:
        if self._model_name.lower().startswith("gemini"):
            return GoogleEmbeddingClient(
                model_name=self._model_name, api_key=self._api_key
            )
        if self._model_name.lower() == GEMMA_MODEL_NAME:
            return LlamaEmbeddingClient(
                model_path=check_gguf_available(get_default_gguf_path())
            )
        return LocalEmbeddingClient(model_name=self._model_name)


def vectorize_file(
    input_file: Path,
    output_dir: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Función de conveniencia para vectorizar un archivo.

    Args:
        input_file: Archivo JSON con chunks preparados
        output_dir: Directorio donde guardar el output
        model_name: Nombre del modelo a usar
        api_key: API key de Google

    Returns:
        Diccionario con el resultado de la vectorización
    """
    instance = Vectorization(
        model_name=model_name,
        output_dir=output_dir,
        api_key=api_key,
    )
    return instance.vectorize_file(
        input_file, Path(output_dir) if output_dir else None
    )


def run_batch(
    input_dir: str | None = None,
    output_dir: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Función de conveniencia para ejecutar vectorización en lote.

    Args:
        input_dir: Directorio con archivos JSON de entrada
        output_dir: Directorio donde guardar outputs
        model_name: Nombre del modelo a usar
        api_key: API key de Google

    Returns:
        Resumen de la vectorización
    """
    instance = Vectorization(
        model_name=model_name,
        input_dir=input_dir,
        output_dir=output_dir,
        api_key=api_key,
    )
    return instance.run_batch()


__all__ = [
    "Vectorization",
    "run_batch",
    "vectorize_file",
]
