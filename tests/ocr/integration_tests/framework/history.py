"""Historial de fallos del OCR entre ejecuciones (SQLite).

Cada imagen guarda en ``failures.db`` las líneas de su transcripción que el OCR
no reprodujo la última vez que se ejecutó. Al ejecutarla de nuevo se comparan
los fallos de ahora con los guardados y cada línea queda en una de tres clases:

* **nuevo**: falla ahora y no fallaba.
* **persiste**: falla igual que antes. Si el texto leído es otro, se marca como
  *lectura distinta*: sigue fallando, pero por otro motivo.
* **arreglado**: fallaba y ahora se reproduce.

La identidad de un fallo es la imagen y el texto normalizado de la línea de
referencia, no su número: si se reordena o se edita otra línea del ``.md``, los
fallos no se confunden. El historial es por imagen, de modo que una ejecución
parcial (``-k``) solo actualiza las imágenes que ha leído y conserva el resto.

Una clave sin registro previo se marca como *sin historial*: sus fallos no se
pueden llamar nuevos porque no hay con qué compararlos.

La base es estado local de cada máquina (está en ``.gitignore``). Si no se puede
abrir o escribir, la comparación se omite y el test sigue como si no hubiera
historial.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from framework.paths import PATHS
from framework.transcription import LineMismatch, TranscriptionComparator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    run_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS failures (
    image_id    TEXT NOT NULL,
    line_key    TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    expected    TEXT NOT NULL,
    found       TEXT NOT NULL,
    PRIMARY KEY (image_id, line_key)
);
"""


@dataclass(frozen=True)
class StoredFailure:
    """Fallo de una ejecución anterior."""

    line_number: int
    key: str
    expected: str
    found: str


@dataclass(frozen=True)
class Comparison:
    """Fallos de una clave frente a los de la ejecución anterior."""

    image_id: str
    new: tuple[LineMismatch, ...] = ()
    persisting: tuple[LineMismatch, ...] = ()
    # Claves de ``persisting`` cuyo texto leído ya no es el de la vez anterior.
    changed: frozenset[str] = frozenset()
    fixed: tuple[StoredFailure, ...] = ()
    # Sin registro previo: nada con qué comparar.
    no_history: bool = False
    # La base no se pudo usar.
    unavailable: bool = False

    @property
    def has_news(self) -> bool:
        return bool(self.new or self.persisting or self.fixed)


class FailureHistory:
    """Guarda los fallos de cada clave y los compara con los de la ejecución anterior."""

    def __init__(self, db_path: Path = PATHS.history_db) -> None:
        self.db_path = db_path
        # Resultados de esta ejecución, para el resumen final de ``conftest.py``.
        self.results: dict[str, Comparison] = {}

    @staticmethod
    def key_of(mismatch: LineMismatch) -> str:
        return TranscriptionComparator.normalize(mismatch.line.text)

    def compare_and_store(self, image_id: str, mismatches: Sequence[LineMismatch]) -> Comparison:
        """Compara con lo guardado para ``image_id`` y guarda los fallos actuales."""
        try:
            with closing(sqlite3.connect(self.db_path, timeout=30)) as connection:
                connection.executescript(_SCHEMA)
                with connection:
                    comparison = self._compare(connection, image_id, mismatches)
                    self._store(connection, image_id, mismatches)
        except sqlite3.Error:
            comparison = Comparison(image_id, new=tuple(mismatches), unavailable=True)
        self.results[image_id] = comparison
        return comparison

    def _compare(
        self, connection: sqlite3.Connection, image_id: str, mismatches: Sequence[LineMismatch]
    ) -> Comparison:
        known = connection.execute(
            "SELECT 1 FROM images WHERE image_id = ?", (image_id,)
        ).fetchone()
        if known is None:
            return Comparison(image_id, new=tuple(mismatches), no_history=True)
        previous = {
            row[0]: StoredFailure(row[1], row[0], row[2], row[3])
            for row in connection.execute(
                "SELECT line_key, line_number, expected, found FROM failures WHERE image_id = ?",
                (image_id,),
            )
        }
        new: list[LineMismatch] = []
        persisting: list[LineMismatch] = []
        changed: set[str] = set()
        seen: set[str] = set()
        for mismatch in mismatches:
            key = self.key_of(mismatch)
            seen.add(key)
            before = previous.get(key)
            if before is None:
                new.append(mismatch)
                continue
            persisting.append(mismatch)
            if before.found != mismatch.found:
                changed.add(key)
        fixed = tuple(
            sorted((v for k, v in previous.items() if k not in seen), key=lambda f: f.line_number)
        )
        return Comparison(
            image_id,
            new=tuple(new),
            persisting=tuple(persisting),
            changed=frozenset(changed),
            fixed=fixed,
        )

    def _store(
        self, connection: sqlite3.Connection, image_id: str, mismatches: Sequence[LineMismatch]
    ) -> None:
        connection.execute("DELETE FROM failures WHERE image_id = ?", (image_id,))
        connection.executemany(
            "INSERT OR REPLACE INTO failures VALUES (?, ?, ?, ?, ?)",
            [
                (image_id, self.key_of(m), m.line.number, m.expected, m.found)
                for m in mismatches
            ],
        )
        connection.execute(
            "INSERT OR REPLACE INTO images VALUES (?, ?)",
            (image_id, datetime.now(UTC).isoformat(timespec="seconds")),
        )

    def label(self, comparison: Comparison, mismatch: LineMismatch) -> str:
        """NUEVO, PERSISTE, PERSISTE (lectura distinta) o SIN HISTORIAL."""
        if comparison.no_history or comparison.unavailable:
            return "SIN HISTORIAL"
        if mismatch in comparison.new:
            return "NUEVO"
        if self.key_of(mismatch) in comparison.changed:
            return "PERSISTE (lectura distinta)"
        return "PERSISTE"

    @staticmethod
    def summary_line(comparison: Comparison) -> str:
        """Una línea con los recuentos de la clave."""
        if comparison.unavailable:
            return f"{comparison.image_id}: sin acceso al historial ({len(comparison.new)} fallos)"
        if comparison.no_history:
            return (
                f"{comparison.image_id}: sin historial "
                f"({len(comparison.new)} fallos guardados como referencia)"
            )
        return (
            f"{comparison.image_id}: {len(comparison.new)} nuevos, "
            f"{len(comparison.persisting)} persisten, {len(comparison.fixed)} arreglados"
        )
