"""Argumentos y parsing compartido por los comandos."""

from __future__ import annotations

import argparse
from pathlib import Path

MARKDOWNS_DIR = "outputs/markdowns"
CHUNKS_DIR = "outputs/chunks"
VECTORS_DIR = "outputs/vectors"


def _get_project_root() -> Path:
    """Obtiene la raíz del proyecto (donde está pyproject.toml)."""
    current = Path(__file__).resolve()
    # Subir hasta encontrar pyproject.toml o llegar a la raíz
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: directorio actual
    return Path.cwd()


def get_default_output_dir(relative: str = MARKDOWNS_DIR) -> Path:
    """Directorio de salida por defecto (Markdown salvo que se indique otro) en la raíz del proyecto."""
    project_root = _get_project_root()
    output_dir = project_root / Path(relative)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_arg_parser(default_output: str | None = None) -> argparse.ArgumentParser:
    """Parser base de argumentos de la CLI.

    ``default_output`` fija el valor de ``-o/--output``; por defecto es
    ``outputs/markdowns``, la salida de la conversión.
    """
    output_default = (
        default_output if default_output is not None else str(get_default_output_dir())
    )
    parser = argparse.ArgumentParser(
        description="Convierte PDF jurídicos a Markdown conservando la estructura legal."
    )
    parser.add_argument("inputs", nargs="*", help="PDFs o carpetas (por defecto PDFs/)")
    parser.add_argument("-o", "--output", default=output_default)
    parser.add_argument("--style", choices=["headings", "plain"], default="headings")
    parser.add_argument("--flat", action="store_true", help="No replicar subcarpetas")
    parser.add_argument("--page-markers", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--force", action="store_true", help="Forzar recreación (para setup)")
    parser.add_argument("--model", help="Modelo a usar (para vectorize)")
    parser.add_argument("--api-key", help="API key de Google (para vectorize)")
    return parser


def parse_args(namespace: argparse.Namespace) -> dict:
    """Convierte un namespace argparse a diccionario."""
    return {
        "inputs": namespace.inputs,
        "output": namespace.output,
        "style": namespace.style,
        "flat": namespace.flat,
        "page_markers": namespace.page_markers,
        "report": namespace.report,
        "quiet": namespace.quiet,
        "force": namespace.force,
        "model": namespace.model,
        "api_key": namespace.api_key,
    }