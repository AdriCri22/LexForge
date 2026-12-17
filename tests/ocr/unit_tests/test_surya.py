"""Lector opcional Surya OCR 2.5: HTML a texto, caché y errores de disponibilidad."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from ocr.internal.models import OcrError
from ocr.internal.settings import OcrSettings
from ocr.internal.surya import SuryaReader, _prepare_input, blocks_text, is_local


class _Predictor:
    """Simula RecognitionPredictor: devuelve bloques fijos y cuenta las llamadas."""

    def __init__(self, blocks: list[dict] | None = None, fail: bool = False) -> None:
        self.blocks = blocks or []
        self.fail = fail
        self.calls = 0

    def __call__(self, images, full_page: bool = True):
        self.calls += 1
        if self.fail:
            raise RuntimeError("servidor caído")
        return [SimpleNamespace(blocks=self.blocks)]


def test_surya_only_accepts_local_servers():
    # ARRANGE
    local = "http://127.0.0.1:8080/v1"
    remote = "http://192.168.1.20:8080/v1"

    # ACT
    local_ok, loopback_ok, remote_ok = is_local(local), is_local("http://localhost:8080/v1"), is_local(remote)

    # ASSERT
    assert local_ok and loopback_ok and not remote_ok


def test_surya_returns_plain_text_and_caches_it(tmp_path, monkeypatch):
    # ARRANGE
    monkeypatch.setenv("LEXFORGE_CACHE_DIR", str(tmp_path / "cache"))
    reader = SuryaReader(OcrSettings())
    predictor = _Predictor(
        [
            {
                "reading_order": 1,
                "html": "<p>La via pública</p>",
                "skipped": False,
                "error": False,
            },
            {
                "reading_order": 0,
                "html": "<h2>Artículo 1</h2>",
                "skipped": False,
                "error": False,
            },
        ]
    )
    reader._predictor = predictor

    # ACT
    first = reader.read(Image.new("L", (40, 20), 255))

    # ASSERT
    assert first == "Artículo 1\nLa via pública"
    assert reader.read(Image.new("L", (40, 20), 255)) == first and predictor.calls == 1


def test_blocks_text_converts_ordinals_lists_and_skips_empty_blocks():
    # ARRANGE
    blocks = [
        {"reading_order": 0, "html": "<h2>Artículo 148</h2>", "skipped": False, "error": False},
        {
            "reading_order": 1,
            "html": "<ol><li>1.<sup>a</sup> Organización</li><li>2.<sup>a</sup> Territorio</li></ol>",
            "skipped": False,
            "error": False,
        },
        {"reading_order": 2, "html": "<p>ignorado</p>", "skipped": True, "error": False},
    ]

    # ACT
    text = blocks_text(blocks)

    # ASSERT
    assert text == "Artículo 148\n1.ª Organización\n2.ª Territorio"


def test_a_wide_header_is_padded_to_a_page_like_ratio():
    # ARRANGE
    header = Image.new("RGB", (2800, 122), "white")

    # ACT
    padded, tags = _prepare_input(header)

    # ASSERT
    assert padded.size == (2800, 700) and tags == ["pad"]


def test_a_tiny_footer_is_upscaled_to_a_readable_size():
    # ARRANGE
    footer = Image.new("RGB", (290, 115), "white")

    # ACT
    scaled, tags = _prepare_input(footer)

    # ASSERT
    assert scaled.size == (1200, 476) and tags == ["xl"]


def test_surya_read_blocks_maps_polygons_back_to_the_original_image(tmp_path, monkeypatch):
    # ARRANGE
    monkeypatch.setenv("LEXFORGE_CACHE_DIR", str(tmp_path / "cache"))
    reader = SuryaReader(OcrSettings())
    predictor = _Predictor(
        [
            {
                "reading_order": 0,
                "html": "<p>Capçalera</p>",
                "skipped": False,
                "error": False,
                "polygon": [[50, 60], [250, 60], [250, 80], [50, 80]],
            }
        ]
    )
    reader._predictor = predictor
    header = Image.new("L", (800, 100), 255)

    # ACT
    blocks = reader.read_blocks(header)

    # ASSERT
    assert blocks == [{"order": 0, "bbox": [50.0, 10.0, 250.0, 30.0], "lines": ["Capçalera"]}]
    assert reader.read_blocks(header) == blocks and predictor.calls == 1


def test_surya_wraps_a_prediction_failure_as_ocr_error(tmp_path, monkeypatch):
    # ARRANGE
    monkeypatch.setenv("LEXFORGE_CACHE_DIR", str(tmp_path / "cache"))
    reader = SuryaReader(OcrSettings())
    reader._predictor = _Predictor(fail=True)

    # ACT
    with pytest.raises(OcrError) as error:
        reader.read(Image.new("L", (40, 20), 255))

    # ASSERT
    assert "Surya OCR 2.5 no pudo leer" in str(error.value)
