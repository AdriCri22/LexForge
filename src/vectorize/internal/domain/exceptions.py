"""Excepciones propias del dominio de vectorización."""

from __future__ import annotations


class VectorizationError(Exception):
    """Excepción base para errores en el módulo de vectorización."""


class EmbeddingAPIError(VectorizationError):
    """Se lanza cuando hay un error en la API de embeddings."""

    def __init__(self, message: str, original_error: Exception | None = None) -> None:
        self.original_error = original_error
        super().__init__(message)


class InputFileError(VectorizationError):
    """Se lanza cuando hay un error leyendo el archivo de entrada."""

    def __init__(self, path: str, original_error: Exception) -> None:
        self.path = path
        self.original_error = original_error
        super().__init__(f"Error leyendo {path}: {original_error}")


class OutputError(VectorizationError):
    """Se lanza cuando hay un error escribiendo el output."""

    def __init__(self, path: str, original_error: Exception) -> None:
        self.path = path
        self.original_error = original_error
        super().__init__(f"Error guardando {path}: {original_error}")


class EmbeddingModelNotFoundError(VectorizationError):
    """Se lanza cuando falta el fichero del modelo o el binario del servidor."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class EmbeddingServerError(VectorizationError):
    """Se lanza cuando el servidor llama.cpp no arranca o no responde."""

    def __init__(self, message: str, original_error: Exception | None = None) -> None:
        self.original_error = original_error
        super().__init__(message)
