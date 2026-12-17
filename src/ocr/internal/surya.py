"""Lector Surya OCR 2.5 del pipeline de OCR.

Surya 2.5 es un VLM de página completa (689 M parámetros) servido aquí con
``llama-server`` de llama.cpp y los GGUF Q8_0 de ``datalab-to/surya-ocr-2.5-gguf``.
Es el lector principal del pipeline: recibe el recorte de una parte (o un trozo)
y devuelve texto plano por líneas que ``vlm_text`` limpia y organiza en párrafos.

El servidor puede estar ya levantado en ``LEXFORGE_SURYA_URL``; si no, el lector
arranca ``llama-server`` en un puerto local libre y lo cierra al terminar. Los
pesos y el binario se configuran con ``LEXFORGE_SURYA_LLAMA``,
``LEXFORGE_SURYA_MODEL`` y ``LEXFORGE_SURYA_MMPROJ``; por defecto se buscan en
``tools/llama/bin`` y ``tools/models`` del proyecto.
"""
from __future__ import annotations

import atexit
import ipaddress
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString
from PIL import Image

from ocr.internal.cache import cached, directory, image_key
from ocr.internal.models import OcrError
from ocr.internal.settings import OcrSettings

MODEL = "surya-ocr-2.5"
ALIAS = "datalab-to/surya-ocr-2.5"
CACHE_TAG = "full_page"
SERVER_TIMEOUT = 300.0
ROOT = Path(__file__).resolve().parents[3]
# Los recortes de cabecera y pie son tiras muy anchas y bajas; Surya en modo
# página completa devuelve 0 bloques con proporciones extremas (p. ej. 23:1).
# Se rellenan con blanco hasta proporción 4:1, donde sí lee el texto.
PAD_ASPECT_RATIO = 6.0
PAD_TARGET_RATIO = 4.0
# Los pies de página y rótulos diminutos (<400 px de lado mayor) también
# devuelven 0 bloques; subirlos a 1200 px de lado mayor recupera su texto.
SMALL_CROP_SIDE = 400
UPSCALE_TARGET_SIDE = 1200
# Surya escala por dentro hasta 3072x2048 (~6,3 Mpx). Con recortes gigantes
# (>2 veces ese máximo, p. ej. una página 4518x5172) el exceso de resolución
# agrava alucinaciones en bordes cortados; se limitan a 1,5 Mpx. Los recortes
# de tamaño normal no se tocan: bajarlos perjudica páginas grandes de una columna.
HUGE_CROP_PIXELS = 12_600_000
MAX_CROP_PIXELS = 1_500_000
CAP_TAG = "cap1_5m"


def is_local(url: str) -> bool:
    """¿``url`` es ``http(s)`` y apunta a esta máquina?"""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if parsed.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _node_text(node: Any) -> str:
    """Texto del nodo sin separar palabras por etiquetas inline.

    Los superíndices ``<sup>a</sup>``/``<sup>o</sup>`` de ordinales (1.ª, 2.º)
    se convierten a sus signos tipográficos y ``<br>`` a espacio.
    """
    for br in node.find_all("br"):
        br.replace_with(" ")
    for sup in node.find_all("sup"):
        text = sup.get_text("").strip()
        sup.replace_with({"a": "ª", "o": "º"}.get(text, text))
    return _clean(node.get_text(""))


def html_lines(html: str) -> list[tuple[int, str]]:
    """Líneas ``(sangría en espacios, texto)`` de un bloque HTML de Surya."""
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[tuple[int, str]] = []

    def walk(node: Any, depth: int = 0) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            name = (child.name or "").lower()
            if name in ("script", "style"):
                continue
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                text = _node_text(child)
                if text:
                    results.append((0, text))
            elif name == "li":
                nested = [
                    sub.extract() for sub in list(child.find_all(["ul", "ol"], recursive=False))
                ]
                text = _node_text(child)
                if text:
                    results.append((4 * (depth + 1), text))
                for sub in nested:
                    walk(sub, depth + 1)
            elif name == "table":
                for row in child.find_all("tr"):
                    cells = [
                        _node_text(cell)
                        for cell in row.find_all(["td", "th"], recursive=False)
                    ]
                    cells = [cell for cell in cells if cell]
                    if cells:
                        results.append((0, " ".join(cells)))
            elif name in ("ul", "ol"):
                walk(child, depth)
            elif name in ("p", "pre", "blockquote"):
                has_blocks = child.find(
                    ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "table"]
                )
                if has_blocks:
                    walk(child, depth)
                else:
                    text = _node_text(child)
                    if text:
                        results.append((4 * depth, text))
            elif name in ("div", "section", "article", "main", "body", "html"):
                if child.find(
                    ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "table"]
                ):
                    walk(child, depth)
                else:
                    text = _node_text(child)
                    if text:
                        results.append((4 * depth, text))
            else:
                if child.find(["p", "div", "li", "table", "ul", "ol", "h1", "h2", "h3"]):
                    walk(child, depth)
                else:
                    text = _node_text(child)
                    if text:
                        results.append((4 * depth, text))

    walk(soup)
    if not results:
        text = _node_text(soup)
        if text:
            results.append((0, text))
    return results


def _field(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _polygon_bbox(polygon: Any) -> list[float] | None:
    """Caja ``[x0, y0, x1, y1]`` de un polígono de Surya (o de una caja plana)."""
    if not polygon:
        return None
    try:
        if len(polygon) == 4 and all(isinstance(value, (int, float)) for value in polygon):
            x0, y0, x1, y1 = (float(value) for value in polygon)
            return [x0, y0, x1, y1]
        xs = [float(point[0]) for point in polygon]
        ys = [float(point[1]) for point in polygon]
    except (TypeError, ValueError, IndexError):
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def blocks_data(blocks: list[Any]) -> list[dict[str, Any]]:
    """Bloques de Surya en orden de lectura, con sus líneas y su caja en píxeles."""
    ordered = sorted(blocks, key=lambda block: _field(block, "reading_order", 0) or 0)
    result: list[dict[str, Any]] = []
    for block in ordered:
        if _field(block, "skipped") or _field(block, "error"):
            continue
        html = _field(block, "html") or ""
        if not str(html).strip():
            continue
        lines = [text.strip() for _, text in html_lines(str(html)) if text.strip()]
        if not lines:
            continue
        result.append(
            {
                "order": int(_field(block, "reading_order", 0) or 0),
                "bbox": _polygon_bbox(_field(block, "polygon")),
                "lines": lines,
            }
        )
    return result


def blocks_text(blocks: list[Any]) -> str:
    """Texto plano de los bloques de Surya, en orden de lectura."""
    return "\n".join(line for block in blocks_data(blocks) for line in block["lines"])


def _map_back_bbox(bbox: list[float] | None, steps: list[tuple]) -> list[float] | None:
    """Caja en píxeles de la imagen original a partir de la preparada para Surya."""
    if bbox is None:
        return None
    corners = [(bbox[0], bbox[1]), (bbox[2], bbox[3])]
    mapped = []
    for x, y in corners:
        for step in reversed(steps):
            if step[0] == "scale":
                x, y = x * step[1], y * step[2]
            elif step[0] == "offset":
                y -= step[1]
        mapped.append((x, y))
    (x0, y0), (x1, y1) = mapped
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _prepare(image: Image.Image) -> tuple[Image.Image, list[str], list[tuple]]:
    """Prepara el recorte para Surya y devuelve también cómo volver a sus píxeles."""
    rgb = image.convert("RGB")
    tags: list[str] = []
    steps: list[tuple] = []
    if rgb.width > 0 and rgb.height > 0 and rgb.width * rgb.height > HUGE_CROP_PIXELS:
        factor = math.sqrt(MAX_CROP_PIXELS / (rgb.width * rgb.height))
        width, height = rgb.width, rgb.height
        rgb = rgb.resize(
            (max(1, round(width * factor)), max(1, round(height * factor))),
            Image.Resampling.LANCZOS,
        )
        steps.append(("scale", width / rgb.width, height / rgb.height))
        tags.append(CAP_TAG)
    if rgb.height > 0 and rgb.width > PAD_ASPECT_RATIO * rgb.height:
        new_height = max(rgb.height, math.ceil(rgb.width / PAD_TARGET_RATIO))
        offset = (new_height - rgb.height) // 2
        canvas = Image.new("RGB", (rgb.width, new_height), "white")
        canvas.paste(rgb, (0, offset))
        rgb = canvas
        steps.append(("offset", offset))
        tags.append("pad")
    if rgb.width > 0 and rgb.height > 0 and max(rgb.size) < SMALL_CROP_SIDE:
        factor = UPSCALE_TARGET_SIDE / max(rgb.size)
        width, height = rgb.width, rgb.height
        rgb = rgb.resize(
            (max(1, round(width * factor)), max(1, round(height * factor))),
            Image.Resampling.LANCZOS,
        )
        steps.append(("scale", width / rgb.width, height / rgb.height))
        tags.append("xl")
    return rgb, tags, steps


def _prepare_input(image: Image.Image) -> tuple[Image.Image, list[str]]:
    """Prepara el recorte para el modo página de Surya y devuelve las marcas de caché.

    Rellena con blanco las tiras demasiado anchas y sube la resolución de los
    recortes diminutos (pies de página, rótulos). Sin esto Surya devuelve 0
    bloques en tiras de proporción extrema o muy pequeñas.
    """
    prepared, tags, _ = _prepare(image)
    return prepared, tags


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(port: int, timeout: float = SERVER_TIMEOUT) -> None:
    deadline = time.perf_counter() + timeout
    url = f"http://127.0.0.1:{port}/health"
    last_error = ""
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - se reintenta hasta el límite
            last_error = str(exc)
        time.sleep(1.0)
    raise OcrError(f"Surya OCR 2.5 no arrancó su servidor en {url}: {last_error}")


class SuryaReader:
    """Lee un recorte con Surya OCR 2.5 (servidor local llama.cpp o externo)."""

    def __init__(self, settings: OcrSettings | None = None) -> None:
        self._settings = settings or OcrSettings.from_env()
        self._predictor: Any = None
        self._manager: Any = None
        self._process: subprocess.Popen | None = None
        self._log_file: Any = None
        self._lock = threading.RLock()
        self._closed = False
        self._cleanup_registered = False

    def read(self, image) -> str:
        """Texto plano de ``image``; ``OcrError`` si Surya o el servidor fallan."""
        prepared, tags = _prepare_input(image)
        tag = CACHE_TAG + ("+" + "+".join(tags) if tags else "")
        key = image_key(image, "vlm", MODEL, tag)
        return cached("vlm", key, lambda: self._read(prepared))

    def read_blocks(self, image) -> list[dict[str, Any]]:
        """Bloques de ``image`` con sus líneas y su caja en píxeles de ``image``."""
        prepared, tags, steps = _prepare(image)
        tag = CACHE_TAG + ("+" + "+".join(tags) if tags else "")
        key = image_key(image, "vlm_blocks", MODEL, tag)
        blocks = cached("vlm_blocks", key, lambda: self._read_blocks(prepared))
        result = []
        for block in blocks:
            bbox = _map_back_bbox(block.get("bbox"), steps)
            if bbox is not None:
                bbox = [
                    max(0.0, min(float(image.width), bbox[0])),
                    max(0.0, min(float(image.height), bbox[1])),
                    max(0.0, min(float(image.width), bbox[2])),
                    max(0.0, min(float(image.height), bbox[3])),
                ]
            result.append({**block, "bbox": bbox})
        return result

    def _read(self, image) -> str:
        try:
            predictor = self._get_predictor()
            with self._lock:
                page = predictor([image], full_page=True)[0]
            return blocks_text(list(page.blocks))
        except OcrError:
            raise
        except Exception as exc:
            raise OcrError(f"Surya OCR 2.5 no pudo leer la imagen ({exc}).") from exc

    def _read_blocks(self, image) -> list[dict[str, Any]]:
        try:
            predictor = self._get_predictor()
            with self._lock:
                page = predictor([image], full_page=True)[0]
            return blocks_data(list(page.blocks))
        except OcrError:
            raise
        except Exception as exc:
            raise OcrError(f"Surya OCR 2.5 no pudo leer la imagen ({exc}).") from exc

    def _get_predictor(self):
        if self._predictor is not None:
            return self._predictor
        with self._lock:
            if self._predictor is not None:
                return self._predictor
            if self._settings.surya_url:
                url = self._settings.surya_url.strip()
                if not is_local(url):
                    raise OcrError(f"El servidor de Surya debe estar en esta máquina: {url!r}")
                os.environ["SURYA_INFERENCE_URL"] = url
            else:
                self._start_server()
            try:
                from surya import RecognitionPredictor, SuryaInferenceManager
                from surya.settings import settings as surya_settings
            except ImportError as exc:
                self._stop_server()
                raise OcrError(
                    "Surya OCR 2.5 requiere surya-ocr (pip install surya-ocr)."
                ) from exc
            try:
                if not surya_settings.SURYA_INFERENCE_URL:
                    surya_settings.SURYA_INFERENCE_URL = os.environ["SURYA_INFERENCE_URL"]
                self._manager = SuryaInferenceManager(method="llamacpp")
                self._predictor = RecognitionPredictor(self._manager)
                self._manager.start()
            except Exception as exc:
                self._stop_server()
                raise OcrError(f"Surya OCR 2.5 no se pudo inicializar ({exc}).") from exc
            return self._predictor

    def _resolve_binary(self) -> Path:
        configured = self._settings.surya_llama.strip()
        if configured:
            return Path(configured)
        name = "llama-server.exe" if os.name == "nt" else "llama-server"
        return ROOT / "tools" / "llama" / "bin" / name

    def _resolve_file(self, configured: str, default: Path, label: str) -> Path:
        path = Path(configured) if configured.strip() else default
        if not path.is_file():
            raise OcrError(
                f"Falta {label} de Surya OCR 2.5 en {path}; configura "
                f"LEXFORGE_SURYA_{label.upper()} o descarga los GGUF de "
                "datalab-to/surya-ocr-2.5-gguf."
            )
        return path

    def _start_server(self) -> None:
        binary = self._resolve_binary()
        if not binary.is_file():
            raise OcrError(
                f"No se encontró llama-server para Surya OCR 2.5 en {binary}; "
                "configura LEXFORGE_SURYA_LLAMA o levanta el servidor y define "
                "LEXFORGE_SURYA_URL."
            )
        model = self._resolve_file(
            self._settings.surya_model,
            ROOT / "tools" / "models" / "surya-2.5-Q8_0.gguf",
            "model",
        )
        mmproj = self._resolve_file(
            self._settings.surya_mmproj,
            ROOT / "tools" / "models" / "surya-2.5-mmproj.gguf",
            "mmproj",
        )
        port = _free_port()
        log_dir = directory()
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            log_dir = Path(".")
        log_path = log_dir / "surya_llama_server.log"
        self._log_file = log_path.open("a", encoding="utf-8")
        command = [
            str(binary),
            "-m",
            str(model),
            "--mmproj",
            str(mmproj),
            "-ngl",
            "99",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--parallel",
            "1",
            "--ctx-size",
            "16384",
            "--alias",
            ALIAS,
            "--jinja",
            "--special",
        ]
        try:
            self._process = subprocess.Popen(
                command, stdout=self._log_file, stderr=subprocess.STDOUT
            )
            _wait_health(port)
        except Exception as exc:
            self._stop_server()
            raise OcrError(f"Surya OCR 2.5 no pudo arrancar llama-server ({exc}).") from exc
        os.environ["SURYA_INFERENCE_URL"] = f"http://127.0.0.1:{port}/v1"
        if not self._cleanup_registered:
            atexit.register(self.close)
            self._cleanup_registered = True

    def _stop_server(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def close(self) -> None:
        """Cierra el cliente de Surya y, si lo arrancó este lector, su servidor."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._manager is not None:
                try:
                    self._manager.stop()
                except Exception:  # noqa: BLE001 - el servidor se cierra igualmente
                    pass
                self._manager = None
            self._predictor = None
            self._stop_server()
