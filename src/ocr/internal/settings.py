"""Configuración del OCR, leída del entorno: ``OcrEngine`` no tiene opciones.

El pipeline usa Surya OCR 2.5 como lector único: ``SuryaReader`` arranca
``llama-server`` con los GGUF por defecto si no hay un servidor local ya
levantado. El detector de partes (PP-DocLayoutV3) y los renglones (PP-OCRv6)
siguen configurándose aparte.

=========================  ==========================================  ==============================
Variable                   Valor por defecto                           Qué es
=========================  ==========================================  ==============================
``LEXFORGE_SURYA_URL``     vacío (arranca llama-server local)          Servidor local de Surya
``LEXFORGE_SURYA_LLAMA``   ``tools/llama/bin/llama-server``            Binario de llama.cpp
``LEXFORGE_SURYA_MODEL``   ``tools/models/surya-2.5-Q8_0.gguf``        Modelo GGUF de Surya
``LEXFORGE_SURYA_MMPROJ``  ``tools/models/surya-2.5-mmproj.gguf``      Proyector multimodal
``LEXFORGE_DEVICE``        ``auto``                                    Detector: ``auto``, ``cpu``,
                                                                       ``cuda``, ``cuda:N``, ``gpu:N``
=========================  ==========================================  ==============================

El servidor de Surya debe estar en esta máquina (``surya.is_local``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ocr.internal.line_detector import MODEL as DETECTOR_MODEL


@dataclass(frozen=True)
class OcrSettings:
    """Dónde está Surya OCR 2.5 y en qué dispositivo corren los detectores."""

    surya_url: str = ""
    surya_llama: str = ""
    surya_model: str = ""
    surya_mmproj: str = ""
    detector_model: str = DETECTOR_MODEL
    device: str = "auto"

    @classmethod
    def from_env(cls) -> OcrSettings:
        env = os.environ
        return cls(
            surya_url=env.get("LEXFORGE_SURYA_URL", "").strip(),
            surya_llama=env.get("LEXFORGE_SURYA_LLAMA", "").strip(),
            surya_model=env.get("LEXFORGE_SURYA_MODEL", "").strip(),
            surya_mmproj=env.get("LEXFORGE_SURYA_MMPROJ", "").strip(),
            device=env.get("LEXFORGE_DEVICE", "auto").strip().lower() or "auto",
        )
