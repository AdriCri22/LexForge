"""Imagen anotada y valores de las partes de la página, para revisarlas a ojo."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ocr.internal.regions import PageRegion


class LayoutOverlay:
    """Dibuja las partes de la página y las serializa con el formato de ``validation/01_layout/``.

    Un recuadro por parte, de un color por tipo y con la etiqueta
    ``#<orden> <tipo>``: ``header`` (cabecera de hoja, rojo), ``column`` (azul) y
    ``footer`` (pie o número de página, verde). El orden es el de lectura.
    """

    REGION_COLORS = {
        "header": (220, 0, 0),
        "column": (0, 110, 255),
        "footer": (0, 160, 70),
    }

    @staticmethod
    def thickness(image: Image.Image, share: float) -> int:
        """Grosor de trazo proporcional al tamaño de la imagen (mínimo 1 px)."""
        return max(1, round(min(image.size) * share))

    @staticmethod
    def pad(box: Sequence[float], pad: float) -> tuple[float, float, float, float]:
        return (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)

    @staticmethod
    def label(draw: ImageDraw.ImageDraw, position, text: str, font, color, anchor: str) -> None:
        box = draw.textbbox(position, text, font=font, anchor=anchor)
        draw.rectangle(box, fill=(255, 255, 255, 220))
        draw.text(position, text, font=font, anchor=anchor, fill=(*color, 255))

    @classmethod
    def annotate(cls, image: Image.Image, regions: Sequence[PageRegion]) -> Image.Image:
        """La imagen en color con cabecera, columnas y pie recuadrados y etiquetados."""
        base = image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        thick = cls.thickness(base, 0.004)
        big = ImageFont.load_default(size=max(14, round(min(base.size) * 0.025)))
        for region in regions:
            color = cls.REGION_COLORS.get(region.kind, (0, 0, 0))
            box = cls.pad(region.bbox, thick * 2)
            draw.rectangle(box, outline=(*color, 255), width=thick)
            cls.label(draw, (box[0], box[1]), f"#{region.order} {region.kind}", big, color, "lb")
        return Image.alpha_composite(base, overlay).convert("RGB")

    @staticmethod
    def rounded(box: Sequence[float]) -> list[float]:
        return [round(float(value), 1) for value in box]

    @classmethod
    def record(
        cls, image_name: str, width: int, height: int, regions: Sequence[PageRegion]
    ) -> dict[str, Any]:
        """Valores de las partes en un diccionario serializable a JSON.

        Coordenadas en píxeles de la imagen original: ``[x0, y0, x1, y1]``.
        """
        return {
            "image": image_name,
            "width": width,
            "height": height,
            "regions": [
                {
                    "order": region.order,
                    "kind": region.kind,
                    "bbox": cls.rounded(region.bbox),
                    "blocks": [
                        {
                            "label": block.label,
                            "score": round(block.score, 3),
                            "bbox": cls.rounded(block.bbox),
                            "model_order": block.order,
                        }
                        for block in region.blocks
                    ],
                }
                for region in regions
            ],
        }
