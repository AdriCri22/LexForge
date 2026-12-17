"""Partes de la página (cabecera, columnas y pie) frente a las referencias revisadas."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from framework.catalog import CATALOG, ValidationCatalog
from framework.results import CheckOutcome

from diagnostics.processing import LayoutDetection
from ocr.internal.regions import PageRegion


class LayoutComparator:
    """Compara las partes detectadas con ``validation/01_layout/<id>.json``.

    * Mismo número de regiones, en el mismo orden de lectura y del mismo tipo.
    * La caja de cada región se solapa con la de referencia con un IoU (área de la
      intersección entre área de la unión) de al menos ``MIN_IOU``.
    * La imagen tiene el tamaño que dice la referencia.

    Los ``blocks`` que guarda la referencia no se comparan: son detalle interno
    de cómo se formó cada región.
    """

    CHECK = "layout"
    MIN_IOU = 0.8

    def __init__(self, catalog: ValidationCatalog = CATALOG) -> None:
        self.catalog = catalog

    @staticmethod
    def iou(first: Sequence[float], second: Sequence[float]) -> float:
        """Intersección entre unión de dos cajas ``[x0, y0, x1, y1]``."""
        width = min(first[2], second[2]) - max(first[0], second[0])
        height = min(first[3], second[3]) - max(first[1], second[1])
        intersection = max(0.0, width) * max(0.0, height)

        def area(box: Sequence[float]) -> float:
            return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

        union = area(first) + area(second) - intersection
        return intersection / union if union else 0.0

    @staticmethod
    def _box(box: Sequence[float]) -> str:
        return "[" + ", ".join(f"{value:.0f}" for value in box) + "]"

    def reference(self, name: str) -> dict[str, Any]:
        return json.loads(self.catalog.layout_reference(name).read_text(encoding="utf-8"))

    def problems(self, expected: list[dict[str, Any]], found: Sequence[PageRegion]) -> list[str]:
        """Diferencias entre las regiones de referencia y las detectadas, una por línea."""
        problems: list[str] = []
        if len(expected) != len(found):
            problems.append(
                f"regiones: esperadas {len(expected)} "
                f"({', '.join(region['kind'] for region in expected)}), "
                f"detectadas {len(found)} ({', '.join(region.kind for region in found)})"
            )
        for index, (reference, region) in enumerate(zip(expected, found), start=1):
            overlap = self.iou(reference["bbox"], region.bbox)
            if reference["kind"] != region.kind or overlap < self.MIN_IOU:
                problems.append(
                    f"#{index}: esperado {reference['kind']} {self._box(reference['bbox'])}, "
                    f"detectado {region.kind} {self._box(region.bbox)}, IoU {overlap:.2f}"
                )
        return problems

    def check(self, detection: LayoutDetection) -> CheckOutcome:
        reference = self.reference(detection.name)
        found = detection.regions or ()
        problems = self.problems(reference["regions"], found)
        if (detection.width, detection.height) != (reference["width"], reference["height"]):
            problems.insert(
                0,
                f"tamaño: esperado {reference['width']}×{reference['height']}, "
                f"imagen {detection.width}×{detection.height}",
            )
        path = self.catalog.paths.relative(self.catalog.layout_reference(detection.name))
        message = "\n".join([f"Partes de la página distintas de {path}:", *problems]) if problems else ""
        return CheckOutcome(
            check=self.CHECK,
            name=detection.name,
            compared=max(len(reference["regions"]), len(found)),
            differences=problems,
            message=message,
            details={
                "expected": [
                    {"kind": region["kind"], "bbox": region["bbox"]} for region in reference["regions"]
                ],
                "found": [
                    {"kind": region.kind, "bbox": [round(v, 1) for v in region.bbox]} for region in found
                ],
                "iou": [
                    round(self.iou(expected["bbox"], region.bbox), 3)
                    for expected, region in zip(reference["regions"], found)
                ],
            },
        )
