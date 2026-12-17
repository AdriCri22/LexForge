"""Rutas del banco de validación y de las salidas de la suite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

INTEGRATION = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SuitePaths:
    """Dónde están las entradas (imágenes y referencias) y dónde se escribe cada salida.

    El banco (``images/`` y ``validation/``) lo comparten esta suite y
    ``tests/ocr/component_tests``. Salidas, una carpeta por categoría dentro de
    ``outputs/`` (las de diagnóstico, ``01``–``04``, las escribe ``component_tests``):

    * ``00_run/``: resumen de la ejecución (``summary.md``, ``summary.json``),
      entorno (``environment.json``) y, en ``images/<id>.json``, el tiempo de
      lectura y el tamaño del Markdown de cada imagen.
    * ``05_markdowns/``: lo que devuelve ``OcrEngine.read`` para cada imagen,
      ``<id>.md``, con el formato de ``validation/05_markdowns/``.
    * ``06_checks/<comprobación>/``: resultado de cada comprobación por imagen,
      ``<id>.json`` (datos) y ``<id>.txt`` (el mensaje del test).
    """

    root: Path = INTEGRATION

    @property
    def project(self) -> Path:
        return self.root.parents[2]

    @property
    def images(self) -> Path:
        return self.root / "images"

    @property
    def validation(self) -> Path:
        return self.root / "validation"

    @property
    def reference_markdowns(self) -> Path:
        return self.validation / "05_markdowns"

    @property
    def reference_layouts(self) -> Path:
        return self.validation / "01_layout"

    @property
    def history_db(self) -> Path:
        return self.root / "failures.db"

    @property
    def known_failures(self) -> Path:
        return self.root / "known_failures.json"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def run(self) -> Path:
        return self.outputs / "00_run"

    @property
    def markdowns(self) -> Path:
        return self.outputs / "05_markdowns"

    @property
    def checks(self) -> Path:
        return self.outputs / "06_checks"

    def relative(self, path: Path) -> str:
        """Ruta relativa a la raíz del proyecto, para los mensajes."""
        try:
            return str(path.relative_to(self.project))
        except ValueError:
            return str(path)


PATHS = SuitePaths()
