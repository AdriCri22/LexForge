"""Comando CLI para vectorizar embeddings en local o con Google Gemini.

Utiliza la interfaz pública definida en vectorize.interface
para asegurar un contrato estable y separar la lógica de la implementación.
"""

from __future__ import annotations

import sys
from pathlib import Path

from cli.utils.args import (
    VECTORS_DIR,
    build_arg_parser,
    get_default_output_dir,
    parse_args,
)
from cli.utils.exit_codes import EXIT_FAILURES, EXIT_SUCCESS
from vectorize.base import Vectorization
from vectorize.internal.domain.entities import DEFAULT_MODEL_NAME, get_default_input_dir


class VectorizeEmbeddingsCommand:
    """Comando para vectorizar embeddings en local o con Google Gemini.

    Utiliza la interfaz VectorizationInterface para asegurar un contrato
    público estable y separar la lógica de la implementación.
    El módulo de vectorización reside en src/vectorize/, fuera de cli.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        input_dir: str | None = None,
        output_dir: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._vectorization = Vectorization(
            model_name=model_name,
            input_dir=input_dir,
            output_dir=output_dir,
            api_key=api_key,
        )

    def run(self, argv: list[str] | None = None) -> int:
        """Ejecuta el comando de vectorización de embeddings."""
        vectors_default = str(get_default_output_dir(VECTORS_DIR))
        args = parse_args(build_arg_parser(vectors_default).parse_args(argv))
        inputs = args.get("inputs") or [str(get_default_input_dir())]
        input_dir = Path(inputs[0])
        output_dir = Path(args.get("output", self._vectorization.output_dir))

        if args.get("api_key"):
            self._vectorization._api_key = args["api_key"]
        if args.get("model"):
            self._vectorization._model_name = args["model"]

        result = self._vectorization.run_batch(input_dir, output_dir)
        if "error" in result:
            print(f"✗ Error: {result['error']}", file=sys.stderr)
            return EXIT_FAILURES

        total = result["total_files"]
        successful = result["successful"]
        if successful < total:
            print(
                f"✗ Vectorización con errores: {total - successful} de {total} "
                f"archivos no se generaron. Output en: {output_dir}",
                file=sys.stderr,
            )
            return EXIT_FAILURES

        print(
            f"✓ Vectorización completada: {successful}/{total} "
            f"archivos. Output en: {output_dir}"
        )
        return EXIT_SUCCESS


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada para el comando vectorize_embeddings."""
    command = VectorizeEmbeddingsCommand()
    return command.run(argv)


if __name__ == "__main__":
    raise SystemExit(main())