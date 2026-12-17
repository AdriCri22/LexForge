"""Configuración del OCR leída del entorno."""
from __future__ import annotations

import pytest

from ocr.internal.reader import Readers
from ocr.internal.settings import OcrSettings
from ocr.internal.surya import SuryaReader

VARIABLES = (
    "LEXFORGE_SURYA_URL",
    "LEXFORGE_SURYA_LLAMA",
    "LEXFORGE_SURYA_MODEL",
    "LEXFORGE_SURYA_MMPROJ",
    "LEXFORGE_DEVICE",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_without_variables_surya_starts_locally_and_uses_automatic_device(clean_env):
    # ARRANGE
    expected = OcrSettings()

    # ACT
    settings = OcrSettings.from_env()

    # ASSERT
    assert settings == expected
    assert settings.surya_url == "" and settings.device == "auto"


def test_the_variables_override_surya_paths_and_device(clean_env):
    # ARRANGE
    clean_env.setenv("LEXFORGE_SURYA_URL", "http://127.0.0.1:8090/v1")
    clean_env.setenv("LEXFORGE_SURYA_LLAMA", "C:/llama/llama-server.exe")
    clean_env.setenv("LEXFORGE_SURYA_MODEL", "C:/modelos/surya.gguf")
    clean_env.setenv("LEXFORGE_SURYA_MMPROJ", "C:/modelos/mmproj.gguf")
    clean_env.setenv("LEXFORGE_DEVICE", " CUDA:1 ")

    # ACT
    settings = OcrSettings.from_env()

    # ASSERT
    assert settings.surya_url == "http://127.0.0.1:8090/v1"
    assert settings.surya_llama == "C:/llama/llama-server.exe"
    assert settings.surya_model == "C:/modelos/surya.gguf"
    assert settings.surya_mmproj == "C:/modelos/mmproj.gguf"
    assert settings.device == "cuda:1"


def test_the_default_pipeline_uses_surya_as_its_only_reader(clean_env):
    # ARRANGE
    settings = OcrSettings.from_env()

    # ACT
    readers = Readers.from_settings(settings)

    # ASSERT
    assert isinstance(readers.primary, SuryaReader)
