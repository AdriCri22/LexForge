"""Utilidades de descubrimiento y rutas compartidas."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

# Directorio por defecto de PDFs (igual que en acquisition.py)
DEFAULT_INPUT_DIRECTORY = "PDFs"


def select_inputs(inputs: Sequence[str]) -> list[str]:
    """Entradas pedidas o, si no hay, la carpeta de PDFs por defecto."""
    if inputs:
        return list(inputs)
    if Path(DEFAULT_INPUT_DIRECTORY).is_dir():
        return [DEFAULT_INPUT_DIRECTORY]
    return ["."]


def iter_pdfs(inputs: Sequence[str]) -> list[Path]:
    """PDFs de las entradas, sin repetir y en orden estable."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        for candidate in _candidates(Path(raw)):
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def _candidates(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(
            (
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() == ".pdf"
            ),
            key=lambda item: str(item).lower(),
        )
    if path.is_file() and path.suffix.lower() == ".pdf":
        return [path]
    return []


def directory_roots(inputs: Sequence[str]) -> list[Path]:
    """Carpetas de entrada, para replicar su estructura en la salida."""
    return [Path(item).resolve() for item in inputs if Path(item).is_dir()]


def relative_output(pdf: Path, roots: Sequence[Path]) -> Path:
    """Ruta del PDF respecto a su carpeta de entrada; si no cuelga, su nombre."""
    resolved = pdf.resolve()
    for root in roots:
        try:
            return resolved.relative_to(root)
        except ValueError:
            continue
    return Path(pdf.name)


class OutputNames:
    """Nombres de Markdown únicos durante una ejecución."""

    def __init__(self) -> None:
        self._used: set[str] = set()

    def reserve(self, target: Path) -> Path:
        """Reserva ``target`` o el primer sufijo libre (``-2``, ``-3``...)."""
        candidate = target
        suffix = 2
        while str(candidate).lower() in self._used:
            candidate = target.with_name(f"{target.stem}-{suffix}.md")
            suffix += 1
        self._used.add(str(candidate).lower())
        return candidate