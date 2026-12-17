"""Excepciones propias del dominio de embeddings."""

from __future__ import annotations


class EmbeddingError(Exception):
    """Excepción base para errores en el módulo de embeddings."""



class MarkdownNotFoundError(EmbeddingError):
    """Se lanza cuando no se encuentra el archivo markdown asociado a un PDF."""

    def __init__(self, pdf_path: str) -> None:
        self.pdf_path = pdf_path
        super().__init__(f"No se encontró markdown para: {pdf_path}")



class OutputError(EmbeddingError):
    """Se lanza cuando hay un error escribiendo el output."""

    def __init__(self, path: str, original_error: Exception) -> None:
        self.path = path
        self.original_error = original_error
        super().__init__(f"Error guardando {path}: {original_error}")