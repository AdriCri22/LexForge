"""Casos de uso para la vectorización de embeddings.

Contiene la lógica de aplicación que coordina entidades y puertos.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from vectorize.internal.application.ports import (
    EmbeddingClient,
    EmbeddingReader,
    VectorizationWriter,
)
from vectorize.internal.domain.entities import (
    DEFAULT_MODEL_NAME,
    Vector,
    VectorizationData,
)
from vectorize.internal.domain.exceptions import InputFileError, OutputError

_VECTORS_FILENAME_TEMPLATE = "vectors_{source}.json"


class VectorizeChunksUseCase:
    """Caso de uso para vectorizar una lista de chunks.

    Los clientes que exponen ``embed_documents`` reciben los chunks en lotes
    (``batch_size``); el resto recibe uno a uno con ``get_embedding``.
    """

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vectorization_writer: VectorizationWriter,
        model_name: str = DEFAULT_MODEL_NAME,
        close_client: bool = True,
    ) -> None:
        self._embedding_client = embedding_client
        self._vectorization_writer = vectorization_writer
        self._model_name = model_name
        self._close_client = close_client

    def execute(
        self,
        chunks: list[dict[str, Any]],
        output_dir: Path,
        source_pdf: str,
    ) -> dict[str, Any]:
        """Ejecuta el caso de uso.

        Args:
            chunks: Lista de chunks con {text, size, start_paragraph}
            output_dir: Directorio donde guardar el output
            source_pdf: Ruta del PDF original

        Returns:
            Diccionario con el resultado de la vectorización
        """
        try:
            vectors, failed_groups = self._collect_vectors(chunks, source_pdf)
        finally:
            if self._close_client:
                _close_client(self._embedding_client)
        if failed_groups:
            labels = ", ".join(failed_groups)
            message = f"No se vectorizaron {labels} de {source_pdf}; archivo no guardado"
            print(f"✗ Error: {message}", file=sys.stderr)
            return {"error": message, "failed_chunks": failed_groups}
        metadata = _client_metadata(self._embedding_client)
        vectorization_data = VectorizationData(
            source_pdf=source_pdf,
            model=self._model_name,
            vectors=vectors,
            total_vectors=len(vectors),
            runtime=metadata.get("runtime"),
            document_prefix=metadata.get("document_prefix"),
            query_prefix=metadata.get("query_prefix"),
            dimensions=len(vectors[0].embedding) if vectors else None,
        )
        self._save(vectorization_data, self._output_path(output_dir, source_pdf))
        return vectorization_data.to_dict()

    def _collect_vectors(
        self, chunks: list[dict[str, Any]], source_pdf: str
    ) -> tuple[list[Vector], list[str]]:
        """Vectoriza todos los chunks; devuelve vectores y etiquetas de lotes fallidos."""
        pending = [
            (index, chunk)
            for index, chunk in enumerate(chunks)
            if chunk.get("text", "").strip()
        ]
        batch_size = max(1, int(getattr(self._embedding_client, "batch_size", 1)))
        vectors: list[Vector] = []
        failed: list[str] = []
        for start in range(0, len(pending), batch_size):
            group = pending[start : start + batch_size]
            try:
                vectors.extend(self._vectorize_group(group, source_pdf))
            except Exception as exc:
                label = _chunk_label(group)
                failed.append(label)
                print(f"✗ Error vectorizando {label}: {exc}", file=sys.stderr)
        return vectors, failed

    def _vectorize_group(
        self, group: list[tuple[int, dict[str, Any]]], source_pdf: str
    ) -> list[Vector]:
        """Vectoriza un lote; lanza la excepción si el embedding falla."""
        texts = [chunk["text"] for _, chunk in group]
        embeddings = self._embed(texts)
        return [
            Vector(
                chunk_index=index,
                text=chunk["text"],
                embedding=embedding,
                size=chunk.get("size", 0),
                source_pdf=source_pdf,
            )
            for (index, chunk), embedding in zip(group, embeddings)
        ]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        embed_documents = getattr(self._embedding_client, "embed_documents", None)
        if callable(embed_documents):
            return list(embed_documents(texts))
        return [self._embedding_client.get_embedding(text) for text in texts]

    def _output_path(self, output_dir: Path, source_pdf: str) -> Path:
        safe_source = source_pdf.replace("/", "_").replace("\\", "_")
        return output_dir / _VECTORS_FILENAME_TEMPLATE.format(source=safe_source)

    def _save(self, data: VectorizationData, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._vectorization_writer.write(data, output_path)
        except OutputError as exc:
            print(f"✗ Error guardando {output_path}: {exc}", file=sys.stderr)
            return
        print(f"✓ Vectorizado: {data.total_vectors} vectores -> {output_path}")


def _chunk_label(group: list[tuple[int, dict[str, Any]]]) -> str:
    first, last = group[0][0], group[-1][0]
    if first == last:
        return f"chunk {first}"
    return f"chunks {first}-{last}"


def _close_client(embedding_client: object) -> None:
    close = getattr(embedding_client, "close", None)
    if callable(close):
        close()


def _client_metadata(embedding_client: object) -> dict[str, Any]:
    describe = getattr(embedding_client, "describe", None)
    return dict(describe()) if callable(describe) else {}


class VectorizeFileUseCase:
    """Caso de uso para vectorizar un archivo JSON de embeddings."""

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        embedding_reader: EmbeddingReader,
        vectorization_writer: VectorizationWriter,
        model_name: str = DEFAULT_MODEL_NAME,
        close_client: bool = True,
    ) -> None:
        self._embedding_client = embedding_client
        self._embedding_reader = embedding_reader
        self._vectorization_writer = vectorization_writer
        self._model_name = model_name
        self._close_client = close_client

    def execute(self, input_file: Path, output_dir: Path) -> dict[str, Any]:
        """Ejecuta el caso de uso.

        Args:
            input_file: Archivo JSON con chunks preparados
            output_dir: Directorio donde guardar el output

        Returns:
            Diccionario con el resultado de la vectorización
        """
        try:
            data = self._embedding_reader.read(input_file)
        except InputFileError as exc:
            print(f"✗ Error leyendo {input_file}: {exc}", file=sys.stderr)
            return {"error": str(exc)}

        chunks = data.get("chunks") or []
        if not chunks:
            print(f"⚠ Sin chunks en: {input_file.name}", file=sys.stderr)
            return {"error": "No chunks found"}

        source_pdf = data.get("source_pdf", str(input_file))
        chunks_use_case = VectorizeChunksUseCase(
            embedding_client=self._embedding_client,
            vectorization_writer=self._vectorization_writer,
            model_name=self._model_name,
            close_client=self._close_client,
        )
        return chunks_use_case.execute(chunks, output_dir, source_pdf)


class VectorizeBatchUseCase:
    """Caso de uso para vectorización en lote."""

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        embedding_reader: EmbeddingReader,
        vectorization_writer: VectorizationWriter,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self._embedding_client = embedding_client
        self._embedding_reader = embedding_reader
        self._vectorization_writer = vectorization_writer
        self._model_name = model_name

    def execute(self, input_dir: Path, output_dir: Path) -> dict[str, Any]:
        """Ejecuta el caso de uso en lote.

        Args:
            input_dir: Directorio con archivos JSON de entrada
            output_dir: Directorio donde guardar outputs

        Returns:
            Resumen de la vectorización
        """
        json_files = list(input_dir.glob("*.json"))
        if not json_files:
            print(f"No se encontraron archivos JSON en: {input_dir}", file=sys.stderr)
            return {"error": "No input files found"}

        print(f"🔢 Vectorizando {len(json_files)} archivos desde: {input_dir}")
        file_use_case = self._create_file_use_case()
        try:
            results = [
                file_use_case.execute(json_file, output_dir) for json_file in json_files
            ]
        finally:
            _close_client(self._embedding_client)
        successful = sum(1 for result in results if "error" not in result)
        failed = len(json_files) - successful
        print(
            f"✓ Vectorización completada: {successful}/{len(json_files)} "
            f"exitosos, {failed} fallidos. Output en: {output_dir}"
        )
        return {
            "total_files": len(json_files),
            "successful": successful,
            "failed": failed,
            "results": results,
        }

    def _create_file_use_case(self) -> VectorizeFileUseCase:
        return VectorizeFileUseCase(
            embedding_client=self._embedding_client,
            embedding_reader=self._embedding_reader,
            vectorization_writer=self._vectorization_writer,
            model_name=self._model_name,
            close_client=False,
        )
