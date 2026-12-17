#!/usr/bin/env python3
"""Punto de entrada del conversor de PDF jurídicos a Markdown.

La lógica vive en ``src/lexforge``:

    src/lexforge/base.py .................. composición y clase ``Converter``
    src/lexforge/internal/domain/ ......... entidades y reglas jurídicas
    src/lexforge/internal/application/ .... caso de uso, puertos e informe
    src/lexforge/internal/infrastructure/ . PyMuPDF, Markdown y progreso

El conversor usa la capa de texto del PDF, sin OCR. El reconocimiento de
imágenes es un paquete aparte, ``src/ocr``, que no usa ni es usado por este.

La CLI es un adaptador aparte, el paquete ``cli``; este fichero solo la conecta.

Uso:
    python3 main.py
    python3 main.py "PDFs/Capa 3" -o outputs
    python3 main.py fichero.pdf --report
    python3 main.py PDFs --style plain
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cli import build_arg_parser, main  # noqa: E402

__all__ = ["build_arg_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
