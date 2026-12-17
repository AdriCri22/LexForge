"""Caché persistente en disco de las salidas de los modelos."""
from __future__ import annotations

from PIL import Image

from ocr.internal.cache import ENV_DIR, ENV_DISABLE, cached, directory, image_key


class _Model:
    """Cuenta cuántas veces se ejecuta el cálculo que la caché debería ahorrar."""

    def __init__(self, value) -> None:
        self.value, self.calls = value, 0

    def __call__(self):
        self.calls += 1
        return self.value


def _page(shade: int = 255) -> Image.Image:
    return Image.new("L", (40, 20), shade)


def test_the_same_image_and_model_is_computed_only_once():
    # ARRANGE
    model, key = _Model([[1.0, 2.0, 3.0, 4.0, 0.9]]), image_key(_page(), "lines", "PP-OCRv6_small_det")
    cached("lines", key, model)

    # ACT
    value = cached("lines", key, model)

    # ASSERT
    assert value == [[1.0, 2.0, 3.0, 4.0, 0.9]] and model.calls == 1


def test_another_model_prompt_or_image_gives_another_key():
    # ARRANGE
    base = image_key(_page(), "vlm", "surya-ocr-2.5", "full_page")

    # ACT
    others = {
        image_key(_page(), "vlm", "otro-modelo", "full_page"),
        image_key(_page(), "vlm", "surya-ocr-2.5", ""),
        image_key(_page(254), "vlm", "surya-ocr-2.5", "full_page"),
    }

    # ASSERT
    assert base not in others and len(others) == 3


def test_the_cache_can_be_disabled(monkeypatch):
    # ARRANGE
    monkeypatch.setenv(ENV_DISABLE, "1")
    model, key = _Model("Article 1."), image_key(_page(), "vlm", "m")
    cached("vlm", key, model)

    # ACT
    cached("vlm", key, model)

    # ASSERT
    assert model.calls == 2 and not directory().exists()


def test_a_damaged_entry_is_computed_again():
    # ARRANGE
    model, key = _Model("Article 1."), image_key(_page(), "vlm", "m")
    cached("vlm", key, model)
    next(directory().rglob("*.json")).write_text("{no es json", encoding="utf-8")

    # ACT
    value = cached("vlm", key, model)

    # ASSERT
    assert value == "Article 1." and model.calls == 2


def test_a_cache_that_cannot_be_written_does_not_stop_the_reading(tmp_path, monkeypatch):
    # ARRANGE
    blocker = tmp_path / "un_fichero"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv(ENV_DIR, str(blocker))
    model = _Model("Article 1.")

    # ACT
    value = cached("vlm", image_key(_page(), "vlm", "m"), model)

    # ASSERT
    assert value == "Article 1." and model.calls == 1
