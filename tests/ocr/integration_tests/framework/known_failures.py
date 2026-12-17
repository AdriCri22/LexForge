"""Fallos conocidos de la suite OCR y su pase condicional.

Un fallo de una comprobación se acepta condicionalmente solo si su firma
(coincide la comprobación, la imagen, el número de elementos comparados, las
diferencias y las líneas sin pareja) es exactamente la guardada en
``known_failures.json``. En ese caso el test pasa emitiendo un warning. Si la
firma cambia o aparece un fallo no registrado, el test falla con el detalle.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.paths import PATHS
from framework.results import CheckOutcome

_HISTORY_LABEL_RE = re.compile(
    r" \[(?:NUEVO|PERSISTE(?: \(lectura distinta\))?|SIN HISTORIAL)\](?=:)"
)
_TEXT_CHECK = "texto"


class KnownFailureWarning(UserWarning):
    """Aviso de fallo conocido aceptado condicionalmente."""


@dataclass(frozen=True)
class FailureSignature:
    """Condiciones exactas de un fallo conocido."""

    check: str
    name: str
    compared: int
    differences: tuple[str, ...]
    unmatched: tuple[str, ...]

    @classmethod
    def from_outcome(cls, outcome: CheckOutcome) -> FailureSignature:
        return cls(
            check=outcome.check,
            name=outcome.name,
            compared=outcome.compared,
            differences=tuple(
                _normalize_difference(outcome.check, difference)
                for difference in outcome.differences
            ),
            unmatched=tuple(outcome.unmatched),
        )

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FailureSignature:
        return cls(
            check=str(data["check"]),
            name=str(data["name"]),
            compared=int(data["compared"]),
            differences=tuple(str(item) for item in data["differences"]),
            unmatched=tuple(str(item) for item in data["unmatched"]),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "name": self.name,
            "compared": self.compared,
            "differences": list(self.differences),
            "unmatched": list(self.unmatched),
        }

    @property
    def key(self) -> tuple[str, str]:
        return (self.check, self.name)


def _normalize_difference(check: str, difference: str) -> str:
    """Las etiquetas del historial no son parte de la condición del fallo."""
    if check != _TEXT_CHECK:
        return difference
    return _HISTORY_LABEL_RE.sub("", difference)


@dataclass(frozen=True)
class FailureDecision:
    """Decisión sobre un resultado: pasar, pasar con aviso o fallar."""

    warning: str = ""
    failure: str = ""


class KnownFailures:
    """Carga ``known_failures.json`` y evalúa el resultado de cada comprobación."""

    def __init__(self, path: Path = PATHS.known_failures) -> None:
        self._signatures = _load_signatures(path)

    def decide(self, outcome: CheckOutcome) -> FailureDecision:
        signature = FailureSignature.from_outcome(outcome)
        expected = self._signatures.get(signature.key)
        if outcome.passed:
            if expected is None:
                return FailureDecision()
            return FailureDecision(
                warning=(
                    f"Fallo conocido ya no se reproduce: {signature.check}/{signature.name}. "
                    "Elimínalo de known_failures.json."
                )
            )
        if expected is None:
            return FailureDecision(
                failure=(
                    f"Fallo nuevo no registrado en known_failures.json: "
                    f"{signature.check}/{signature.name}.\n{_outcome_message(outcome)}"
                )
            )
        if signature == expected:
            return FailureDecision(
                warning=(
                    f"Fallo conocido idéntico (conditional pass): "
                    f"{signature.check}/{signature.name}, "
                    f"{len(signature.differences)} diferencias de {signature.compared} comparados."
                )
            )
        return FailureDecision(failure=_describe_change(outcome, expected, signature))


def _outcome_message(outcome: CheckOutcome) -> str:
    return outcome.message or f"{outcome.check} {outcome.name}: nada que comparar"


def _describe_change(
    outcome: CheckOutcome,
    expected: FailureSignature,
    actual: FailureSignature,
) -> str:
    lines = [
        f"El fallo de {actual.check}/{actual.name} cambió respecto a known_failures.json:"
    ]
    if expected.compared != actual.compared:
        lines.append(
            f"  Comparados: esperado {expected.compared}, actual {actual.compared}"
        )
    lines.extend(_difference_lines(expected, actual))
    if expected.unmatched != actual.unmatched:
        lines.extend(_unmatched_lines(expected, actual))
    lines += ["", _outcome_message(outcome)]
    return "\n".join(lines)


def _difference_lines(
    expected: FailureSignature, actual: FailureSignature
) -> list[str]:
    added = [item for item in actual.differences if item not in expected.differences]
    missing = [item for item in expected.differences if item not in actual.differences]
    if added or missing:
        lines = []
        if added:
            lines.append("  Diferencias nuevas:")
            lines.extend(f"    + {item}" for item in added)
        if missing:
            lines.append("  Diferencias que ya no aparecen:")
            lines.extend(f"    - {item}" for item in missing)
        return lines
    if expected.differences != actual.differences:
        return ["  Las mismas diferencias en distinto orden."]
    return []


def _unmatched_lines(expected: FailureSignature, actual: FailureSignature) -> list[str]:
    return [
        f"  Sin pareja: esperado {len(expected.unmatched)}, actual {len(actual.unmatched)}"
    ]


def _load_signatures(path: Path) -> dict[tuple[str, str], FailureSignature]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError(f"No se pudo leer {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON inválido en {path}: {exc}") from exc
    if not isinstance(data, list):
        raise TypeError(f"{path}: se esperaba una lista de fallos conocidos")
    signatures: dict[tuple[str, str], FailureSignature] = {}
    for item in data:
        try:
            signature = FailureSignature.from_json(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: entrada inválida {item!r}: {exc}") from exc
        if signature.key in signatures:
            raise ValueError(f"{path}: fallo duplicado {signature.key}")
        signatures[signature.key] = signature
    return signatures
