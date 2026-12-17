"""Configuración común de los tests: ``src`` en la ruta de importación.

Lo de cada paquete vive en su carpeta (``tests/lexforge/conftest.py``,
``tests/ocr/integration_tests/conftest.py``), para que ``ocr`` y ``lexforge``
se prueben sin depender el uno del otro.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
source = str(SOURCE)
if source in sys.path:
    sys.path.remove(source)
sys.path.insert(0, source)
