"""Detector de partes de la página: carga perezosa del modelo y dispositivo."""
from __future__ import annotations

import pytest
from PIL import Image

from ocr.internal.cache import cached, image_key
from ocr.internal.regions import PageRegionDetector, torch_device


def _page(shade: int = 255) -> Image.Image:
    return Image.new("RGB", (60, 80), (shade, shade, shade))


def test_with_a_warm_cache_the_blocks_come_without_loading_the_model(tmp_path):
    # ARRANGE
    missing_model = str(tmp_path / "sin_modelo")
    stored = [{"label": "text", "bbox": [1.0, 2.0, 50.0, 70.0], "score": 0.9, "order": 1}]
    cached("regions", image_key(_page(), "regions", missing_model), lambda: stored)
    detector = PageRegionDetector(missing_model, "cpu")

    # ACT
    blocks = detector.blocks(_page())

    # ASSERT
    assert [(b.label, b.bbox, b.order) for b in blocks] == [("text", (1.0, 2.0, 50.0, 70.0), 1)]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("cpu", "cpu"), ("cuda", "cuda"), ("cuda:1", "cuda:1"), ("gpu", "cuda"), ("gpu:1", "cuda:1")],
)
def test_device_names_of_paddle_and_torch_give_the_torch_device(requested, expected):
    # ARRANGE
    name = requested

    # ACT
    device = torch_device(name)

    # ASSERT
    assert device == expected
