"""Lectura de diagnóstico de las imágenes del banco, con la geometría interna del OCR.

:class:`DiagnosticProcessor` detecta las partes de la página en la imagen
original (PP-DocLayoutV3) y lee cada imagen con ``ocr.internal.reader.read_page``,
que además del Markdown da las partes, sus líneas con cajas, sus párrafos y el
informe del motor. Cada resultado se calcula una vez por proceso.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from framework.catalog import CATALOG, ValidationCatalog
from PIL import Image

from diagnostics.environment import DiagnosticEnvironment
from ocr.internal.models import Line
from ocr.internal.page import RegionReading
from ocr.internal.reader import read_page
from ocr.internal.regions import PageRegion, load_detector


def region_names(regions: Sequence[PageRegion]) -> list[str]:
    """``cabecera``, ``columna_1``…``columna_n`` y ``pie``, en el orden de ``regions``."""
    names, columns = [], 0
    for region in regions:
        if region.kind == "column":
            columns += 1
            names.append(f"columna_{columns}")
        else:
            names.append({"header": "cabecera", "footer": "pie"}.get(region.kind, region.kind))
    return names


@dataclass
class LayoutDetection:
    """Partes de la página detectadas en la imagen original (``ocr.internal.regions``, PP-DocLayoutV3).

    Las cajas están en píxeles de la imagen original. ``regions`` es ``None`` si
    el detector no está disponible; el motivo va en ``problem``.
    """

    name: str
    width: int
    height: int
    regions: tuple[PageRegion, ...] | None
    problem: str = ""
    seconds: float = 0.0
    # La imagen original en RGB, para dibujar las salidas sin volver a leerla.
    image: Any = field(default=None, repr=False)


@dataclass
class DiagnosedImage:
    """Lectura de diagnóstico de una imagen del banco.

    ``readings`` son las partes que lee ``read_page``: cada una con su recorte,
    sus líneas (en píxeles de la imagen original, enderezada) y sus párrafos con
    las líneas en blanco medidas. ``report`` es el informe del motor.
    """

    name: str
    is_page: bool
    width: int
    height: int
    readings: tuple[RegionReading, ...]
    layout: LayoutDetection
    markdown: str = ""
    report: dict[str, Any] = field(default_factory=dict)
    ocr_seconds: float = 0.0
    write_errors: list[str] = field(default_factory=list)

    @property
    def regions(self) -> tuple[PageRegion, ...]:
        return tuple(reading.region for reading in self.readings)

    @property
    def lines(self) -> tuple[Line, ...]:
        """Todas las líneas de la imagen, en orden de lectura."""
        return tuple(line for reading in self.readings for line in reading.lines)

    def named_readings(self) -> list[tuple[str, RegionReading]]:
        return list(zip(region_names(self.regions), self.readings))


class DiagnosticProcessor:
    """Detecta las partes y lee cada imagen una vez por proceso.

    ``on_layout`` recibe cada :class:`LayoutDetection` y ``on_processed`` cada
    :class:`DiagnosedImage` recién leída (para escribir las salidas).
    """

    def __init__(
        self,
        catalog: ValidationCatalog = CATALOG,
        on_processed: Callable[[DiagnosedImage], None] | None = None,
        on_layout: Callable[[LayoutDetection], None] | None = None,
    ) -> None:
        self.catalog = catalog
        self.on_processed = on_processed
        self.on_layout = on_layout
        self._processed: dict[str, DiagnosedImage] = {}
        self._layouts: dict[str, LayoutDetection] = {}

    def layout(self, name: str) -> LayoutDetection:
        """Partes de la página en la imagen original; no ejecuta el OCR del texto."""
        if name in self._layouts:
            return self._layouts[name]
        with Image.open(self.catalog.image(name)) as source:
            image = source.convert("RGB")
        problem = DiagnosticEnvironment.regions_problem()
        regions: tuple[PageRegion, ...] | None = None
        started = time.perf_counter()
        if not problem:
            detector, _ = load_detector()
            regions = tuple(detector.regions(image))
        detection = LayoutDetection(
            name, image.width, image.height, regions, problem, time.perf_counter() - started, image
        )
        self._layouts[name] = detection
        if self.on_layout is not None:
            self.on_layout(detection)
        return detection

    def process(self, name: str) -> DiagnosedImage:
        """Lectura de ``images/<name>.png``; la primera vez la calcula y escribe las salidas."""
        if name in self._processed:
            return self._processed[name]
        image = self.catalog.load_image(name)
        started = time.perf_counter()
        reading = read_page(image)
        processed = DiagnosedImage(
            name=name,
            is_page=self.catalog.is_page(name),
            width=image.width,
            height=image.height,
            readings=tuple(reading.regions),
            layout=self.layout(name),
            markdown=reading.markdown,
            report=reading.report,
            ocr_seconds=time.perf_counter() - started,
        )
        self._processed[name] = processed
        if self.on_processed is not None:
            self.on_processed(processed)
        return processed
