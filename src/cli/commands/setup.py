"""Comando de configuración inicial del proyecto.

Crea el entorno virtual, instala dependencias, descarga modelos necesarios
y configura el proyecto para su uso.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

EXIT_SUCCESS = 0
EXIT_FAILURE = 1

VENV_DIR_NAME = ".venv"
MODEL_DOWNLOAD_TIMEOUT_SECONDS = 300
PADDLEOCR_MODEL_SCRIPT = (
    "from paddleocr import PaddleOCR; "
    "ocr = PaddleOCR(use_angle_cls=True, lang='es'); "
    "print('PaddleOCR models downloaded')"
)
EMBEDDING_MODEL_SCRIPT = (
    "from sentence_transformers import SentenceTransformer; "
    "model = SentenceTransformer("
    "'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'); "
    "print('Embedding model downloaded')"
)
INSTALLATION_CHECKS = (
    ("lexforge", "from lexforge import Converter; print('lexforge OK')"),
    ("cli", "from cli.main import main; print('cli OK')"),
    ("embeddings", "from embeddings.base import EmbeddingPreparation; print('embeddings OK')"),
    ("vectorize", "from vectorize.base import Vectorization; print('vectorize OK')"),
    ("ocr", "import paddleocr; print('ocr OK')"),
)


class SetupCommand:
    """Comando de configuración inicial del proyecto."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._project_root = project_root or self._find_project_root()
        self._venv_dir = self._project_root / VENV_DIR_NAME
        self._python = self._venv_executable("python")
        self._pip = self._venv_executable("pip")

    def _find_project_root(self) -> Path:
        """Encuentra la raiz del proyecto buscando pyproject.toml."""
        current = Path(__file__).resolve()
        for parent in current.parents:
            if (parent / "pyproject.toml").exists():
                return parent
        return Path.cwd()

    def _venv_executable(self, name: str) -> Path:
        if sys.platform == "win32":
            return self._venv_dir / "Scripts" / f"{name}.exe"
        return self._venv_dir / "bin" / name

    def _build_arg_parser(self) -> argparse.ArgumentParser:
        """Construye el parser de argumentos para el comando setup."""
        parser = argparse.ArgumentParser(
            description="Configuración inicial del proyecto LexForge."
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Forzar recreación del entorno virtual",
        )
        return parser

    def run(self, argv: list[str] | None = None) -> int:
        """Ejecuta el comando de configuracion."""
        args = vars(self._build_arg_parser().parse_args(argv))
        print(f"[SETUP] Configurando proyecto en: {self._project_root}")
        print(f"[DIR] Entorno virtual: {self._venv_dir}")

        if not self._prepare_venv(args.get("force")):
            return EXIT_SUCCESS

        steps = (
            self._create_venv,
            self._upgrade_pip,
            self._install_requirements,
            self._install_optional_dependencies,
            self._install_package,
            self._download_ocr_models,
            self._download_embedding_models,
            self._verify_installation,
        )
        for step in steps:
            if not step():
                return EXIT_FAILURE

        self._print_next_steps()
        return EXIT_SUCCESS

    def _prepare_venv(self, force: bool | None) -> bool:
        if not self._venv_dir.exists():
            return True
        print("[WARN] El entorno virtual ya existe.")
        if not force:
            print("   Usa --force para recrearlo.")
            return False
        print("   Recreando entorno virtual...")
        self._remove_venv()
        return True

    def _print_next_steps(self) -> None:
        print("\n[OK] Configuracion completada exitosamente!")
        print("\nPara usar el proyecto, activa el entorno virtual:")
        if sys.platform == "win32":
            print(f"   {self._venv_dir}\\Scripts\\activate")
        else:
            print(f"   source {self._venv_dir}/bin/activate")
        print("\nY luego puedes usar los comandos:")
        print("   python -m cli --help                                  -> outputs/markdowns/")
        print("   python -m cli.commands.prepare_embeddings --help      -> outputs/chunks/")
        print("   python -m cli.commands.vectorize_embeddings --help    -> outputs/vectors/")
        print("\nEmbeddings con Gemma 2 (por defecto) usan llama.cpp:")
        print("   tools/llama/bin/llama-server(.exe) y el GGUF tools/models/embeddinggemma-2-Q8_0.gguf")
        print("   (descarga ggml-org/embeddinggemma-2-GGUF; o define LEXFORGE_EMBEDDING_GGUF)")

    def _create_venv(self) -> bool:
        """Crea el entorno virtual."""
        print("\n[PKG] Creando entorno virtual...")
        try:
            venv.create(self._venv_dir, with_pip=True)
        except OSError as exc:
            print(f"[ERR] Error creando entorno virtual: {exc}", file=sys.stderr)
            return False
        print("[OK] Entorno virtual creado")
        return True

    def _remove_venv(self) -> bool:
        """Elimina el entorno virtual existente."""
        print("[DEL] Eliminando entorno virtual existente...")
        try:
            shutil.rmtree(self._venv_dir)
        except OSError as exc:
            print(f"[ERR] Error eliminando entorno virtual: {exc}", file=sys.stderr)
            return False
        print("[OK] Entorno virtual eliminado")
        return True

    def _run_command(self, cmd: list[str], cwd: Path | None = None) -> bool:
        """Ejecuta un comando y retorna True si fue exitoso."""
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd or self._project_root,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            print(f"[ERR] Error ejecutando: {' '.join(cmd)}", file=sys.stderr)
            if exc.stdout:
                print(f"   stdout: {exc.stdout}", file=sys.stderr)
            if exc.stderr:
                print(f"   stderr: {exc.stderr}", file=sys.stderr)
            return False
        except (OSError, ValueError) as exc:
            print(f"[ERR] Error inesperado: {exc}", file=sys.stderr)
            return False
        if result.stdout:
            print(f"   {result.stdout.strip()}")
        return True

    def _upgrade_pip(self) -> bool:
        return self._run_command([str(self._pip), "install", "--upgrade", "pip"])

    def _install_requirements(self) -> bool:
        """Instala las dependencias del proyecto."""
        print("\n[DWN] Instalando dependencias base...")
        requirements = self._project_root / "requirements.txt"
        if not requirements.exists():
            print("[WARN] No se encontro requirements.txt", file=sys.stderr)
            return False
        return self._run_command([str(self._pip), "install", "-r", str(requirements)])

    def _install_optional_dependencies(self) -> bool:
        """Instala dependencias opcionales para modelos neuronales (OCR layout)."""
        print("\n[DWN] Instalando dependencias opcionales (neural)...")
        return self._run_command([str(self._pip), "install", "-e", ".[neural]"])

    def _install_package(self) -> bool:
        """Instala el paquete en modo desarrollo."""
        print("\n[PKG] Instalando paquete en modo desarrollo...")
        return self._run_command([str(self._pip), "install", "-e", "."])

    def _download_ocr_models(self) -> bool:
        """Descarga los modelos OCR necesarios (PaddleOCR)."""
        return self._prefetch_model(
            label="modelos OCR (PaddleOCR)",
            script=PADDLEOCR_MODEL_SCRIPT,
            success_message="Modelos OCR (PaddleOCR) descargados",
        )

    def _download_embedding_models(self) -> bool:
        """Descarga modelos de embeddings locales (sentence-transformers)."""
        return self._prefetch_model(
            label="modelos de embeddings locales",
            script=EMBEDDING_MODEL_SCRIPT,
            success_message="Modelo de embeddings local descargado",
        )

    def _prefetch_model(self, label: str, script: str, success_message: str) -> bool:
        print(f"\n[BOT] Descargando {label}...")
        try:
            result = subprocess.run(
                [str(self._python), "-c", script],
                cwd=self._project_root,
                capture_output=True,
                text=True,
                timeout=MODEL_DOWNLOAD_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(
                f"[WARN] Timeout descargando {label} (se descargarán en primer uso)",
                file=sys.stderr,
            )
            return True
        except OSError as exc:
            print(
                f"[WARN] Error descargando {label}: {exc} (se descargarán en primer uso)",
                file=sys.stderr,
            )
            return True
        if result.returncode == 0:
            print(f"[OK] {success_message}")
        else:
            print(
                f"[WARN] No se pudo descargar {label}: {result.stderr}",
                file=sys.stderr,
            )
        return True

    def _verify_installation(self) -> bool:
        """Verifica que la instalacion sea correcta."""
        print("\n[CHK] Verificando instalacion...")
        all_ok = True
        for name, check_code in INSTALLATION_CHECKS:
            result = subprocess.run(
                [str(self._python), "-c", check_code],
                cwd=self._project_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                print(f"   [OK] {name}")
                continue
            print(f"   [ERR] {name}: {result.stderr.strip()}", file=sys.stderr)
            all_ok = False
        return all_ok


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada para el comando setup."""
    command = SetupCommand()
    return command.run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
