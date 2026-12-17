"""Lectura de una página (``ocr.internal.reader.read_page``) con el lector simulado.

El servidor de Surya es externo y se simula; enderezado, partes de la página
(PP-DocLayoutV3 si está instalado), párrafos y Markdown son los del producto.
Comprueba que la lectura sigue encajando con ``ocr.internal.page``.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ocr.internal.models import OcrError
from ocr.internal.reader import Readers, read_page


class _Server:
    """Simula el lector de Surya: devuelve un texto fijo o falla como un servidor caído."""

    def __init__(self, text: str = "", down: bool = False) -> None:
        self.text, self.down = text, down

    def read(self, image) -> str:
        if self.down:
            raise OcrError("El servidor VLM http://127.0.0.1:8081/v1/chat/completions no responde.")
        return self.text


class _DarkBands:
    """Detector de prueba: una caja por cada franja horizontal oscura del recorte."""

    def detect(self, image):
        dark = (np.asarray(image.convert("L")) < 128).any(axis=1)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], dark.astype(int), [0]))))
        return [(40.0, float(top), float(image.width - 40), float(bottom), 0.9)
                for top, bottom in zip(edges[::2], edges[1::2])]


def _page() -> Image.Image:
    image = Image.new("L", (1200, 900), 255)
    draw = ImageDraw.Draw(image)
    for top in (100, 160, 220, 340, 400):
        draw.rectangle((100, top, 1100, top + 24), fill=0)
    return image


def test_a_page_keeps_the_primary_text_and_reports_its_source():
    # GIVEN
    primary = _Server("Article 1. La via pública és de tothom\nArticle 2. El gual")

    # WHEN
    page = read_page(_page(), Readers(primary, _DarkBands()))

    # THEN
    text = " ".join(page.markdown.split())
    assert "Article 1. La via pública és de tothom" in text and text.endswith("Article 2. El gual")
    assert page.report["vlm_sources"] and set(page.report["vlm_sources"]) == {"primary"}


def test_a_page_is_not_read_when_the_primary_server_is_down():
    # GIVEN
    primary = _Server(down=True)

    # WHEN
    try:
        read_page(_page(), Readers(primary, _DarkBands()))
        raised = None
    except OcrError as error:
        raised = error

    # THEN
    assert raised is not None and "no responde" in str(raised)
