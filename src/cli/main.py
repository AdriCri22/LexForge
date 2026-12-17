"""Punto de entrada público de la consola.

``main`` traduce los argumentos a una petición y ejecuta el comando de
conversión. ``build_arg_parser`` se expone como fachada del paquete.
"""

from __future__ import annotations

from collections.abc import Sequence

from cli.commands.convert import ConversionCommand
from cli.utils.args import build_arg_parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ejecuta la conversión con los argumentos de línea de comandos."""
    return ConversionCommand().run(argv)


__all__ = ["build_arg_parser", "main"]