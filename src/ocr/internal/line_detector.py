"""Detector de líneas de texto PP-OCRv6 (PaddleOCR): solo cajas, sin reconocimiento.

``PP-OCRv6_small_det`` es el que mejor estructura dio en el banco de validación
(las mismas sangrías y huecos que las líneas de Tesseract, a las que sustituye)
en 0,14 s por página en GPU y 2,6 s en CPU. Se instala con ``requirements.txt``;
el modelo se descarga la primera vez y después se lee de la caché local.
"""
from __future__ import annotations

import importlib.util
from typing import Any

from ocr.internal.cache import cached, image_key
from ocr.internal.models import OcrError

MODEL = "PP-OCRv6_small_det"


def paddle_available() -> bool:
    return importlib.util.find_spec("paddleocr") is not None and importlib.util.find_spec("paddle") is not None


class LineDetector:
    """Cajas ``[x0, y0, x1, y1, puntuación]`` de las líneas de texto de una imagen."""

    def __init__(self, model: str = MODEL, device: str = "auto") -> None:
        self.model = model
        self.device = device
        self._detector: Any = None

    def detect(self, image) -> list[list[float]]:
        """Cajas de ``image``; se guardan en la caché por imagen y modelo, así que con
        la caché caliente el modelo ni siquiera se carga."""
        return cached("lines", image_key(image, "lines", self.model), lambda: self._detect(image))

    def _detect(self, image) -> list[list[float]]:
        import numpy as np

        result = self._load().predict(np.asarray(image.convert("RGB")))[0]
        polygons = np.asarray(result["dt_polys"], dtype=float).reshape(-1, 4, 2)
        return [
            [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()), float(score)]
            for p, score in zip(polygons, result["dt_scores"])
        ]

    def _load(self):
        if self._detector is not None:
            return self._detector
        if not paddle_available():
            raise OcrError("Falta PaddleOCR o PaddlePaddle para detectar las líneas (requirements.txt).")
        if self.device != "cpu" and importlib.util.find_spec("torch") is not None:
            # shortcut: PyTorch (PP-DocLayoutV3) y Paddle comparten proceso y DLL de CUDA con el mismo
            # nombre; si Paddle carga las suyas antes, PyTorch falla (WinError 127). Se puede quitar si
            # el detector de partes deja PyTorch o pasa a otro proceso.
            import torch  # noqa: F401
        from paddleocr import TextDetection

        device = _resolve_device(self.device)
        # En CPU, oneDNN falla con estos modelos en Windows (ConvertPirAttribute2RuntimeAttribute).
        extra = {} if device.startswith("gpu") else {"enable_mkldnn": False}
        try:
            self._detector = TextDetection(model_name=self.model, device=device, **extra)
        except Exception as exc:
            raise OcrError(f"No se pudo cargar el detector {self.model} ({exc}).") from exc
        return self._detector


def _resolve_device(requested: str) -> str:
    """``auto``: la primera GPU si Paddle se compiló con CUDA y la ve; si no, la CPU.

    ``cuda`` y ``cuda:N`` (los nombres de ``LEXFORGE_DEVICE``) son ``gpu:0`` y ``gpu:N`` en Paddle.
    """
    if requested == "cuda":
        return "gpu:0"
    if requested.startswith("cuda:"):
        return "gpu:" + requested.partition(":")[2]
    if requested != "auto":
        return requested
    import paddle

    if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        return "gpu:0"
    return "cpu"
