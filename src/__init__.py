"""Alias de compatibilidad para importar ``src.<paquete>`` como ``<paquete>``.

Cuando la raíz del repositorio está en ``sys.path`` (tests, ejecución directa),
``import src.<paquete>...`` cargaría una segunda copia de los módulos con otra
identidad de clases y enums que la copia que usa la aplicación
(``import <paquete>...``). Este finder hace que ambas rutas apunten a los
mismos objetos.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
_PREFIX = "src."


class _SrcAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        real = fullname[len(_PREFIX):]
        top = real.split(".", 1)[0]
        if not (_SRC_DIR / top / "__init__.py").exists():
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return importlib.import_module(spec.name[len(_PREFIX):])

    def exec_module(self, module):
        return None


if not any(isinstance(finder, _SrcAliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _SrcAliasFinder())
