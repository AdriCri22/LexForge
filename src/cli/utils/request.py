"""Solicitud de conversión traducida desde la línea de comandos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from lexforge import PipelineOptions


class _Arguments(Protocol):
    """Forma de los argumentos que produce ``build_arg_parser``."""

    inputs: list[str]
    output: str
    style: str
    page_markers: bool
    flat: bool
    report: bool
    quiet: bool


@dataclass(frozen=True)
class ConversionRequest:
    """Entradas, salida y opciones de una ejecución del conversor."""

    inputs: tuple[str, ...]
    output: Path
    options: PipelineOptions
    flat: bool

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> ConversionRequest:
        """Traduce los argumentos al DTO que consume el runner."""
        args = _arguments(namespace)
        return cls(
            inputs=tuple(args.inputs),
            output=Path(args.output),
            options=_pipeline_options(args),
            flat=args.flat,
        )


def _arguments(namespace: argparse.Namespace) -> _Arguments:
    """``argparse`` no tipa sus atributos; el contrato lo fija el parser."""
    return cast(_Arguments, cast(object, namespace))


def _pipeline_options(args: _Arguments) -> PipelineOptions:
    return PipelineOptions(
        style=args.style,
        page_markers=args.page_markers,
        verbose=not args.quiet,
        flat=args.flat,
        report=args.report,
    )