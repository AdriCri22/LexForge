"""Pruebas de componente del OCR: el banco y su catálogo son los de la suite de integración.

``framework`` (catálogo, rutas del banco, comparación de texto, registro de
resultados) vive en ``tests/ocr/integration_tests``; se añade a la ruta de
importación para no duplicarlo.
"""

from __future__ import annotations

import sys
from pathlib import Path

INTEGRATION = Path(__file__).resolve().parents[1] / "integration_tests"
if str(INTEGRATION) not in sys.path:
    sys.path.insert(0, str(INTEGRATION))
