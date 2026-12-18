"""Vectorize: vectorización de embeddings para búsqueda semántica.

El paquete está organizado en anillos:

    internal/ ....... implementación interna (domain, application, infrastructure)
    interface.py .... protocolo público (Protocol)
    base.py ......... fachada pública con implementación por defecto

La interfaz de línea de comandos es un adaptador aparte, en el paquete ``cli``.
"""

from __future__ import annotations

from vectorize.base import Vectorization, run_batch, vectorize_file
from vectorize.interface import VectorizationABC, VectorizationInterface
from vectorize.internal.domain.entities import (
    Vector,
    VectorizationData,
    get_default_input_dir,
    get_default_output_dir,
)
from vectorize.internal.domain.exceptions import VectorizationError

__all__ = [
    "Vector",
    "Vectorization",
    "VectorizationABC",
    "VectorizationData",
    "VectorizationError",
    "VectorizationInterface",
    "get_default_input_dir",
    "get_default_output_dir",
    "run_batch",
    "vectorize_file",
]