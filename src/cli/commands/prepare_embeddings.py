"""Comando para preparar markdowns para embeddings.

Lee los archivos markdown generados por la conversión y los prepara
formateándolos como chunks listos para ser vectorizados.

Utiliza la interfaz pública definida en embeddings.interface
para asegurar un contrato estable y separar la lógica de la implementación.
"""

from __future__ import annotations

import sys
from pathlib import Path

from cli.utils.args import CHUNKS_DIR, build_arg_parser, get_default_output_dir, parse_args
from cli.utils.discovery import directory_roots, iter_pdfs, select_inputs
from cli.utils.exit_codes import EXIT_NO_DOCUMENTS, EXIT_SUCCESS
from embeddings.base import EmbeddingPreparation
from embeddings.internal.domain.entities import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
)

DEFAULT_PDF_DIR = "PDFs"


class PrepareEmbeddingsCommand:
    """Comando para preparar markdowns para embeddings.

    Utiliza la interfaz EmbeddingPreparationInterface para asegurar un contrato
    público estable y separar la lógica de la implementación.
    El módulo de embeddings reside en src/embeddings/, fuera de cli.
    """

    def __init__(
        self,
        output_dir: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
    ) -> None:
        self._preparation = EmbeddingPreparation(
            output_dir=output_dir,
            chunk_size=chunk_size,
            overlap=overlap,
        )

    def run(self, argv: list[str] | None = None) -> int:
        """Ejecuta el comando de preparación de embeddings."""
        chunks_default = str(get_default_output_dir(CHUNKS_DIR))
        args = parse_args(build_arg_parser(chunks_default).parse_args(argv))
        inputs = select_inputs(args.get("inputs") or [DEFAULT_PDF_DIR])
        pdfs = iter_pdfs(inputs)
        if not pdfs:
            print("No se han encontrado PDFs.", file=sys.stderr)
            return EXIT_NO_DOCUMENTS

        output_dir_path = Path(self._preparation.output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        roots = directory_roots(inputs)
        for pdf_path in pdfs:
            self._preparation.prepare_from_pdf(
                pdf_path, output_dir_path, pdf_roots=roots
            )

        print(f"✓ Preparación completada. Output en: {self._preparation.output_dir}")
        return EXIT_SUCCESS


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada para el comando prepare_embeddings."""
    command = PrepareEmbeddingsCommand()
    return command.run(argv)


if __name__ == "__main__":
    raise SystemExit(main())