"""Caché persistente en disco de lo que devuelven los modelos, por hash de la imagen.

Los modelos son lo que más tarda en leer una página. Medido en el banco de
validación, por página: partes de la página (PP-DocLayoutV3, CPU) 16 s, texto de
los VLM unos 10 s de pared y renglones (PP-OCRv6, CPU) 4 s; el resto, menos de 0,5 s.
La misma imagen con el mismo modelo e instrucción da la misma salida, así que la
segunda lectura de una página no vuelve a ejecutar ningún modelo.

Solo se guarda la salida en bruto de cada modelo, no lo que el producto hace
después con ella: si cambia ese código, la caché sigue siendo válida. Cambiar de
modelo o de instrucción da otra clave; ``VERSION`` invalida todo si cambia el
formato. ``LEXFORGE_CACHE_DIR`` cambia la carpeta (por defecto
``~/.cache/lexforge``) y ``LEXFORGE_DISABLE_OCR_CACHE=1`` la desactiva, por ejemplo
para medir los modelos.

Es una ayuda: si no se puede leer o escribir, se calcula sin caché y la lectura
sigue. Las escrituras son atómicas, porque las peticiones van en paralelo.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

VERSION = 1
ENV_DIR = "LEXFORGE_CACHE_DIR"
ENV_DISABLE = "LEXFORGE_DISABLE_OCR_CACHE"

T = TypeVar("T")


def enabled() -> bool:
    return not os.environ.get(ENV_DISABLE, "").strip()


def directory() -> Path:
    base = os.environ.get(ENV_DIR, "").strip()
    return (Path(base) if base else Path.home() / ".cache" / "lexforge") / "ocr"


def image_key(image, *parts: str) -> str:
    """Clave de ``image`` (``PIL.Image``) con lo que determina la salida: modelo, instrucción…"""
    digest = hashlib.sha256(f"{VERSION}|{image.mode}|{image.width}x{image.height}|".encode())
    digest.update(image.tobytes())
    digest.update("|".join(parts).encode("utf-8"))
    return digest.hexdigest()


def cached(kind: str, key: str, compute: Callable[[], T]) -> T:
    """Lo guardado en ``kind`` para ``key``; si no hay, ``compute()``, que se guarda.

    El valor tiene que poder escribirse en JSON (las tuplas vuelven como listas).
    """
    if not enabled():
        return compute()
    path = directory() / kind / key[:2] / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["value"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    value = compute()
    _store(path, value)
    return value


def _store(path: Path, value: Any) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps({"value": value}, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    except (OSError, TypeError, ValueError):
        # Sin disco o un valor que no es JSON: la lectura no depende de la caché.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
