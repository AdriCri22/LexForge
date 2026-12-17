"""Resultado de cada comprobación y su registro en ``outputs/06_checks/``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from framework.paths import PATHS, SuitePaths


@dataclass
class CheckOutcome:
    """Resultado de una comprobación sobre una imagen.

    ``compared`` es cuántos elementos se compararon (regiones, líneas,
    párrafos); ``differences``, los que no coinciden; ``unmatched``, los que no
    se pudieron emparejar (se listan, pero no hacen fallar). ``message`` es el
    texto del fallo del test. ``require_compared`` hace fallar la comprobación
    si no se comparó nada.
    """

    check: str
    name: str
    compared: int = 0
    differences: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    require_compared: bool = True

    @property
    def passed(self) -> bool:
        return not self.differences and (self.compared > 0 or not self.require_compared)

    @property
    def status(self) -> str:
        return "ok" if self.passed else "falla"

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data


class CheckRecorder:
    """Guarda cada resultado en ``06_checks/<comprobación>/<id>.json`` y ``.txt``.

    También los conserva en memoria para el resumen de la ejecución.
    """

    def __init__(self, paths: SuitePaths = PATHS) -> None:
        self.paths = paths
        self.outcomes: dict[tuple[str, str], CheckOutcome] = {}

    def record(self, outcome: CheckOutcome) -> CheckOutcome:
        self.outcomes[(outcome.check, outcome.name)] = outcome
        folder = self.paths.checks / outcome.check
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{outcome.name}.json").write_text(
                json.dumps(outcome.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            text = outcome.message or f"{outcome.check} {outcome.name}: {outcome.status}"
            (folder / f"{outcome.name}.txt").write_text(text + "\n", encoding="utf-8")
        except OSError:
            pass
        return outcome

    def checks(self) -> list[str]:
        return sorted({check for check, _ in self.outcomes})

    def names(self) -> list[str]:
        return sorted({name for _, name in self.outcomes})

    def get(self, check: str, name: str) -> CheckOutcome | None:
        return self.outcomes.get((check, name))
