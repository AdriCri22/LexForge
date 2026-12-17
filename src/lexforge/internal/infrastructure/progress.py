"""Progreso por consola (solo se inyecta cuando la conversión es verbosa)."""

from __future__ import annotations

import sys

PAGE_STRIDE = 10


class StderrProgress:
    """Informa del avance por stderr sin inundar la salida."""

    def page(self, position: int, total: int) -> None:
        if (position - 1) % PAGE_STRIDE == 0 or position == total:
            print(f"  página {position}/{total}", file=sys.stderr, flush=True)


class NullProgress:
    """Caso especial: sin salida de progreso."""

    def page(self, position: int, total: int) -> None:
        _ = (position, total)