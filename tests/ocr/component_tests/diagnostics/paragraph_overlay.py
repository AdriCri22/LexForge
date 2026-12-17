"""Imagen de la página con los párrafos del OCR, su sangría y sus huecos."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from ocr.internal.page import RegionReading


class ParagraphOverlay:
    """Dibuja cada párrafo de ``RegionReading.paragraphs`` sobre la página enderezada.

    * Un recuadro por párrafo, con un color por nivel de sangría.
    * A la izquierda, ``N<nivel>`` y, si el párrafo lleva líneas en blanco
      delante, ``+<n>`` en rojo.
    * A la derecha de cada línea, la distancia con el renglón anterior en
      interlineados normales (``1.00`` es el interlineado normal); en rojo si
      es un hueco.

    Las cajas de las líneas están en píxeles de la página enderezada, así que se
    dibujan sobre la página enderezada con el mismo ángulo que usa el OCR.
    """

    LEVEL_COLORS = [
        (0, 110, 255),
        (230, 120, 0),
        (150, 0, 200),
        (0, 160, 70),
        (200, 0, 120),
    ]
    GAP_COLOR = (220, 0, 0)
    MEASURE_COLOR = (90, 90, 90)

    @staticmethod
    def straighten(image: Image.Image) -> Image.Image:
        """La página enderezada como la endereza el OCR (``ocr.internal.preprocess.deskew``)."""
        try:
            from ocr.internal.preprocess import deskew

            straight, _ = deskew(image.convert("L"))
            return straight
        except Exception:  # noqa: BLE001 - sin OpenCV se dibuja sobre la original
            return image

    @classmethod
    def annotate(cls, image: Image.Image, readings: Sequence[RegionReading]) -> Image.Image:
        base = cls.straighten(image).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        thick = max(1, round(min(base.size) * 0.0015))
        font = ImageFont.load_default(size=max(10, round(min(base.size) * 0.011)))
        for reading in readings:
            for paragraph in reading.paragraphs:
                cls._paragraph(draw, paragraph, thick, font)
        return Image.alpha_composite(base, overlay).convert("RGB")

    @classmethod
    def _paragraph(cls, draw: ImageDraw.ImageDraw, paragraph, thick: int, font) -> None:
        if not paragraph.lines:
            return
        color = cls.LEVEL_COLORS[paragraph.indent % len(cls.LEVEL_COLORS)]
        x0, y0, x1, y1 = paragraph.bbox
        draw.rectangle((x0 - thick, y0 - thick, x1 + thick, y1 + thick), outline=(*color, 230), width=thick)
        tag = f"N{paragraph.indent}"
        blanks = getattr(paragraph, "blank_lines", 0)
        cls._text(draw, (x0 - 4 * thick, y0), tag, font, color, "ra")
        if blanks:
            step = getattr(font, "size", 10) + 2
            cls._text(draw, (x0 - 4 * thick, y0 + step), f"+{blanks}", font, cls.GAP_COLOR, "ra")
        gaps = getattr(paragraph, "gaps", [])
        row_blanks = getattr(paragraph, "row_blanks", [])
        for index, line in enumerate(paragraph.lines):
            ratio = gaps[index] if index < len(gaps) else 0.0
            if not ratio:
                continue
            gap = index < len(row_blanks) and row_blanks[index] > 0
            cls._text(
                draw,
                (x1 + 4 * thick, line.bbox[1]),
                f"{ratio:.2f}",
                font,
                cls.GAP_COLOR if gap else cls.MEASURE_COLOR,
                "la",
            )

    @staticmethod
    def _text(draw: ImageDraw.ImageDraw, position, text: str, font, color, anchor: str) -> None:
        box = draw.textbbox(position, text, font=font, anchor=anchor)
        draw.rectangle(box, fill=(255, 255, 255, 210))
        draw.text(position, text, font=font, anchor=anchor, fill=(*color, 255))
