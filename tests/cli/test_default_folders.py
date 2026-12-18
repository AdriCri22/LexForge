"""Pruebas de las carpetas de salida por defecto del flujo completo."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from cli.commands.prepare_embeddings import PrepareEmbeddingsCommand
from cli.utils.args import (
    CHUNKS_DIR,
    MARKDOWNS_DIR,
    VECTORS_DIR,
    build_arg_parser,
    get_default_output_dir,
)
from embeddings.internal.domain.entities import get_default_output_dir as chunks_dir
from lexforge.base import DEFAULT_OUTPUT_DIR
from vectorize.internal.domain.entities import (
    get_default_input_dir,
    get_default_output_dir as vectors_dir,
)


def _tail(path: str | Path) -> tuple[str, ...]:
    return Path(path).parts[-2:]


class TestDefaultFolderConstants:
    """Constantes de las tres carpetas de salida."""

    def test_folder_constants_match_the_layout(self):
        """Markdown, chunks y vectores viven en outputs/ con su propia carpeta."""
        # ARRANGE
        expected = ("outputs/markdowns", "outputs/chunks", "outputs/vectors")

        # ACT
        actual = (MARKDOWNS_DIR, CHUNKS_DIR, VECTORS_DIR)

        # ASSERT
        assert actual == expected

    def test_lexforge_default_output_is_markdowns(self):
        """La conversión por defecto escribe en outputs/markdowns."""
        # ARRANGE
        expected = "outputs/markdowns"

        # ACT
        actual = DEFAULT_OUTPUT_DIR

        # ASSERT
        assert actual == expected


class TestDefaultOutputDirectories:
    """Directorios por defecto de cada comando."""

    def test_convert_default_output_is_markdowns(self):
        """El parser de conversión usa outputs/markdowns si no se indica -o."""
        # ARRANGE
        parser = build_arg_parser()

        # ACT
        args = parser.parse_args([])

        # ASSERT
        assert _tail(args.output) == ("outputs", "markdowns")

    def test_explicit_output_overrides_the_default(self):
        """Un -o explícito prevalece sobre el valor por defecto."""
        # ARRANGE
        parser = build_arg_parser()

        # ACT
        args = parser.parse_args(["-o", "elsewhere"])

        # ASSERT
        assert args.output == "elsewhere"

    def test_cli_default_dir_helper_accepts_a_relative_folder(self):
        """get_default_output_dir acepta la carpeta relativa a la raíz del proyecto."""
        # ARRANGE
        relative = CHUNKS_DIR

        # ACT
        path = get_default_output_dir(relative)

        # ASSERT
        assert _tail(path) == ("outputs", "chunks")

    def test_prepare_embeddings_default_output_is_chunks(self):
        """prepare_embeddings escribe por defecto en outputs/chunks."""
        # ARRANGE
        expected = ("outputs", "chunks")

        # ACT
        actual = _tail(chunks_dir())

        # ASSERT
        assert actual == expected

    def test_vectorize_default_input_is_chunks(self):
        """vectorize lee por defecto de outputs/chunks."""
        # ARRANGE
        expected = ("outputs", "chunks")

        # ACT
        actual = _tail(get_default_input_dir())

        # ASSERT
        assert actual == expected

    def test_vectorize_default_output_is_vectors(self):
        """vectorize escribe por defecto en outputs/vectors."""
        # ARRANGE
        expected = ("outputs", "vectors")

        # ACT
        actual = _tail(vectors_dir())

        # ASSERT
        assert actual == expected


class TestPrepareCommandPassesPdfRoots:
    """El comando prepare_embeddings indica las carpetas de PDFs de entrada."""

    def test_pdf_roots_are_the_input_directories(self, tmp_path, monkeypatch):
        """Las carpetas de entrada se pasan como raíces para la ruta relativa."""
        # ARRANGE
        pdf = tmp_path / "Capa 1" / "x.pdf"
        monkeypatch.setattr(
            "cli.commands.prepare_embeddings.iter_pdfs", MagicMock(return_value=[pdf])
        )
        cmd = PrepareEmbeddingsCommand(output_dir=str(tmp_path / "out"))
        mock_prepare = MagicMock(return_value={})
        monkeypatch.setattr(cmd._preparation, "prepare_from_pdf", mock_prepare)

        # ACT
        cmd.run([str(tmp_path)])

        # ASSERT
        assert mock_prepare.call_args.kwargs["pdf_roots"] == [tmp_path.resolve()]
