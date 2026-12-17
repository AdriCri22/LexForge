"""Cada test unitario del OCR tiene su propia caché en disco, vacía: ni lee ni escribe la del usuario."""
from __future__ import annotations

import pytest

from ocr.internal.cache import ENV_DIR, ENV_DISABLE


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.delenv(ENV_DISABLE, raising=False)
    return tmp_path / "cache"
