"""Benchmark de Surya OCR 2.5 con el banco de la suite de integración.

Surya 2.5 es un VLM que necesita un servidor de inferencia. Aquí se usa el
``llama-server`` de llama.cpp con los GGUF Q8_0 de ``datalab-to/surya-ocr-2.5-gguf``
en local::

    .venv/Scripts/python.exe tests/ocr/component_tests/benchmark_surya.py
    .venv/Scripts/python.exe tests/ocr/component_tests/external_bench.py \
        --folder tests/ocr/component_tests/outputs/11_surya25 --label "Surya OCR 2.5"

Modo por defecto: OCR de página completa (``full_page=True``). Cada bloque HTML
que devuelve el modelo se pasa al contrato de LexForge: un párrafo por línea,
listas con 4 espacios por nivel, tablas con las celdas separadas por espacios y
una línea en blanco entre bloques cuando la geometría deja un hueco visible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (ROOT / "src", HERE.parent / "integration_tests", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bs4 import BeautifulSoup, NavigableString
from framework.catalog import CATALOG
from PIL import Image

DEFAULT_OUTPUT = HERE / "outputs" / "11_surya25"
LLAMA_BIN = ROOT / "tools" / "llama" / "bin" / "llama-server.exe"
MODEL_PATH = ROOT / "tools" / "models" / "surya-2.5-Q8_0.gguf"
MMPROJ_PATH = ROOT / "tools" / "models" / "surya-2.5-mmproj.gguf"

os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
# Un solo slot y 16k de contexto: cabe en la GTX 1070 de 8 GB.
os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "1")
os.environ.setdefault("SURYA_INFERENCE_CTX_SIZE", "16384")
os.environ.setdefault("SURYA_INFERENCE_TIMEOUT_SECONDS", "1800")
os.environ.setdefault("SURYA_INFERENCE_STARTUP_TIMEOUT", "600")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(port: int, timeout: float = 300.0) -> None:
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
    raise RuntimeError(f"llama-server no respondió en {url}: {last_error}")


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
                if child.find(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "table"]):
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
        text = _clean(soup.get_text(" "))
        if text:
            results.append((0, text))
    return results


def _bbox(polygon: list[list[float]]) -> tuple[float, float, float, float] | None:
    if not polygon:
        return None
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def blocks_to_markdown(blocks: list[dict[str, Any]]) -> str:
    """Convierte los bloques de Surya al Markdown del contrato de LexForge."""
    lines: list[str] = []
    previous: tuple[float, float, float, float] | None = None
    ordered = sorted(blocks, key=lambda block: block.get("reading_order", 0))
    for block in ordered:
        if block.get("skipped") or block.get("error"):
            continue
        html = block.get("html") or ""
        if not html.strip():
            continue
        block_lines = html_lines(html)
        if not block_lines:
            continue
        box = _bbox(block.get("polygon") or [])
        if previous is not None and box is not None:
            previous_height = previous[3] - previous[1]
            current_height = box[3] - box[1]
            gap = box[1] - previous[3]
            threshold = max(6.0, 0.35 * min(previous_height, current_height))
            if gap > threshold or gap < -min(previous_height, current_height):
                if lines and lines[-1] != "":
                    lines.append("")
        for indent, text in block_lines:
            lines.append(" " * min(indent, 60) + text)
        if box is not None:
            previous = box
    if not lines:
        return ""
    return "\n".join(lines).strip("\n") + "\n"


class SuryaReader:
    def __init__(self, log_path: Path) -> None:
        self.port = _free_port()
        self.log_file = log_path.open("w", encoding="utf-8")
        command = [
            str(LLAMA_BIN),
            "-m",
            str(MODEL_PATH),
            "--mmproj",
            str(MMPROJ_PATH),
            "-ngl",
            "99",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--parallel",
            "1",
            "--ctx-size",
            "16384",
            "--alias",
            "datalab-to/surya-ocr-2.5",
            "--jinja",
            "--special",
        ]
        self.process = subprocess.Popen(
            command, stdout=self.log_file, stderr=subprocess.STDOUT
        )
        os.environ["SURYA_INFERENCE_URL"] = f"http://127.0.0.1:{self.port}/v1"
        from surya import RecognitionPredictor, SuryaInferenceManager

        # El backend llama.cpp con URL externa se conecta sin usar waitpid (no
        # existe en Windows), que es lo que falla al autolanzar el servidor.
        self.manager = SuryaInferenceManager(method="llamacpp")
        self.predictor = RecognitionPredictor(self.manager)
        self.server_seconds = 0.0
        self.server_ready = False

    def start(self) -> None:
        began = time.perf_counter()
        _wait_health(self.port)
        self.server_ready = True
        self.manager.start()
        self.server_seconds = time.perf_counter() - began

    def read(self, image: Image.Image) -> list[dict[str, Any]]:
        page = self.predictor([image.convert("RGB")], full_page=True)[0]
        return [block.model_dump() for block in page.blocks]

    def stop(self) -> None:
        try:
            self.manager.stop()
        except Exception:  # noqa: BLE001 - el servidor se cierra igualmente
            pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.log_file.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="reutiliza las imágenes ya leídas")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "raw.json"
    payload: dict[str, Any] = {
        "configuration": {
            "engine": "Surya OCR 2.5 (surya-ocr 0.24.1, full_page=True)",
            "model": "surya-2.5-Q8_0.gguf",
            "backend": "llama.cpp b13368 CUDA 12.4 (GTX 1070)",
            "parallel": 1,
            "ctx_size": 16384,
        },
        "images": {},
    }
    if args.resume and raw_path.is_file():
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        payload.setdefault("images", {})
        payload["configuration"]["resumed"] = True
    images: dict[str, Any] = payload["images"]

    reader = SuryaReader(args.output / "llama_server.log")
    payload["configuration"]["llama_port"] = reader.port
    try:
        reader.start()
        payload["configuration"]["server_start_seconds"] = round(reader.server_seconds, 3)
        print(f"Servidor llama.cpp listo en {reader.server_seconds:.1f} s", flush=True)
        names = CATALOG.images()
        if args.limit:
            names = names[: args.limit]
        for index, name in enumerate(names, start=1):
            if args.resume and images.get(name, {}).get("markdown") and not images[name].get("error"):
                print(f"[{index}/{len(names)}] {name}: ya leída")
                continue
            path = CATALOG.image(name)
            with Image.open(path) as source:
                image = source.convert("RGB")
            began = time.perf_counter()
            try:
                blocks = reader.read(image)
                seconds = time.perf_counter() - began
                markdown = blocks_to_markdown(blocks)
                entry = {
                    "seconds": round(seconds, 3),
                    "markdown": markdown,
                    "error": None,
                    "blocks": [
                        {
                            "label": block.get("label"),
                            "reading_order": block.get("reading_order"),
                            "polygon": [
                                [round(float(x), 2), round(float(y), 2)]
                                for x, y in (block.get("polygon") or [])
                            ],
                            "html": block.get("html"),
                            "skipped": block.get("skipped"),
                            "error": block.get("error"),
                            "confidence": block.get("confidence"),
                        }
                        for block in blocks
                    ],
                }
            except Exception as exc:  # noqa: BLE001 - se informa y se sigue
                seconds = time.perf_counter() - began
                entry = {
                    "seconds": round(seconds, 3),
                    "markdown": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            images[name] = entry
            (args.output / f"{name}.md").write_text(entry["markdown"], encoding="utf-8")
            raw_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(
                f"[{index}/{len(names)}] {name}: {entry['seconds']:.2f} s"
                + (" ERROR" if entry["error"] else "")
                + f" ({len(entry.get('blocks', []))} bloques)",
                flush=True,
            )
    finally:
        reader.stop()

    payload["configuration"]["wall_seconds"] = round(
        sum(entry.get("seconds", 0.0) for entry in images.values()), 3
    )
    raw_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Salida en {raw_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
