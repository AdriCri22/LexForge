"""Carpetas de las salidas de diagnóstico de ``component_tests``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DiagnosticPaths:
    """Dónde se escribe cada salida, una carpeta por categoría dentro de ``outputs/``.

    Las entradas (imágenes y referencias) son las del banco de la suite de
    integración (``framework.PATHS``).

    * ``00_run/images/<id>.json``: el informe del motor de cada imagen (avisos,
      ángulo, perfil tipográfico, modelos, votos neuronales) y sus partes.
    * ``01_layout/``: partes de la página detectadas en la imagen original,
      ``<id>.png`` anotada y ``<id>.json`` (formato de ``validation/01_layout/``).
    * ``02_regions/``: lectura por partes, ``<id>.md`` con un comentario por
      parte, y los recortes que se pasaron al OCR (``<id>_<parte>.png``).
    * ``03_lines/``: líneas del OCR de cada parte con sus cajas y palabras, ``<id>.json``.
    * ``04_paragraphs/``: párrafos con sangría y líneas en blanco medidas,
      ``<id>.json`` y ``<id>.png`` (la página con cada párrafo recuadrado).
    * ``06_checks/layout/``: resultado de la comprobación de partes por página.
    """

    root: Path = COMPONENT

    @property
    def project(self) -> Path:
        return self.root.parents[2]

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def run(self) -> Path:
        return self.outputs / "00_run"

    @property
    def layout(self) -> Path:
        return self.outputs / "01_layout"

    @property
    def regions(self) -> Path:
        return self.outputs / "02_regions"

    @property
    def lines(self) -> Path:
        return self.outputs / "03_lines"

    @property
    def paragraphs(self) -> Path:
        return self.outputs / "04_paragraphs"

    @property
    def checks(self) -> Path:
        return self.outputs / "06_checks"

    def relative(self, path: Path) -> str:
        """Ruta relativa a la raíz del proyecto, para los mensajes."""
        try:
            return str(path.relative_to(self.project))
        except ValueError:
            return str(path)


DIAGNOSTIC_PATHS = DiagnosticPaths()
