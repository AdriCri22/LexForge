"""Comando de conversión de PDFs a Markdown."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cli.utils.args import build_arg_parser, parse_args
from cli.utils.discovery import (
    OutputNames,
    directory_roots,
    iter_pdfs,
    relative_output,
    select_inputs,
)
from cli.utils.exit_codes import EXIT_FAILURES, EXIT_NO_DOCUMENTS, EXIT_SUCCESS
from cli.utils.ports import ConversionPresenter
from cli.utils.presenter import ConsolePresenter
from cli.utils.request import ConversionRequest
from lexforge import convert_pdf


class ConversionCommand:
    """Comando de conversión con presentación y reporte."""

    def __init__(
        self,
        presenter: ConversionPresenter | None = None,
        report: bool = False,
        quiet: bool = False,
    ) -> None:
        self._presenter = presenter or ConsolePresenter(quiet=quiet)
        self._report = report

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Ejecuta el comando de conversión."""
        parser = build_arg_parser()
        args = parse_args(parser.parse_args(argv))

        # Include the report flag from the command instance
        args_dict = dict(args)
        args_dict['report'] = self._report

        request = ConversionRequest.from_namespace(
            argparse.Namespace(**args_dict)  # type: ignore[arg-type]
        )

        inputs = select_inputs(request.inputs)
        pdfs = iter_pdfs(inputs)

        if not pdfs:
            self._presenter.no_documents()
            return EXIT_NO_DOCUMENTS

        request.output.mkdir(parents=True, exist_ok=True)
        roots = directory_roots(inputs)
        names = OutputNames()
        failures = 0

        for position, pdf in enumerate(pdfs, start=1):
            self._presenter.document_started(position, len(pdfs), pdf)
            target = names.reserve(self._output_for(pdf, request, roots))
            if not self._convert_one(pdf, target, request):
                failures += 1

        return EXIT_FAILURES if failures else EXIT_SUCCESS

    def _output_for(
        self,
        pdf: Path,
        request: ConversionRequest,
        roots: Sequence[Path],
    ) -> Path:
        relative = Path(pdf.name) if request.flat else relative_output(pdf, roots)
        return request.output / relative.with_suffix(".md")

    def _convert_one(
        self, pdf: Path, target: Path, request: ConversionRequest
    ) -> bool:
        result = convert_pdf(pdf, target, request.options)
        if not result.ok:
            self._presenter.document_failed(pdf, result.error)
            return False
        self._presenter.document_succeeded(target, result)
        if self._report:
            from cli.utils.report_writer import JsonReportWriter

            JsonReportWriter(request.output).write(target, result.report)
        return True