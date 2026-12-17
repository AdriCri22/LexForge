"""Carga real de PP-DocLayoutV3 con ``transformers``: un modelo que no se puede cargar.

Prueba ``ocr.internal.regions`` con la biblioteca de verdad (importarla tarda casi
un minuto en CPU), por eso no es una prueba unitaria.
"""
from __future__ import annotations

import pytest
from PIL import Image

from ocr.internal.regions import LayoutModelError, PageRegionDetector


def test_a_model_that_cannot_be_loaded_is_a_layout_error_and_is_not_retried(tmp_path, monkeypatch):
    # GIVEN
    monkeypatch.setenv("LEXFORGE_CACHE_DIR", str(tmp_path / "cache"))
    detector = PageRegionDetector(str(tmp_path / "sin_modelo"), "cpu")
    with pytest.raises(LayoutModelError) as first:
        detector.blocks(Image.new("RGB", (60, 80), "white"))

    # WHEN
    with pytest.raises(LayoutModelError) as second:
        detector.blocks(Image.new("RGB", (60, 80), "black"))

    # THEN
    assert second.value is first.value and "PP-DocLayoutV3 no se pudo cargar" in str(second.value)
