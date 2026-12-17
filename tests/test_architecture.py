"""Fronteras de arquitectura: capas, ciclos, tamaño de módulo y punto de entrada."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import lexforge

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "cli": ROOT / "src" / "cli",
    "lexforge": ROOT / "src" / "lexforge",
    "ocr": ROOT / "src" / "ocr",
}
ENTRY_POINT = ROOT / "main.py"
ENTRY_POINT_NAME = "main"
FORBIDDEN_DOMAIN_IMPORTS = {"pymupdf", "fitz", "pytesseract", "PIL", "ocrmac"}
# Dominio puro: ni PyMuPDF, ni PIL, ni motores de OCR.
PURE_MODULES = (
    "lexforge/internal/domain/article_headings",
    "lexforge/internal/domain/boilerplate",
    "lexforge/internal/domain/geometry",
    "lexforge/internal/domain/headings",
    "lexforge/internal/domain/language",
    "lexforge/internal/domain/layout",
    "lexforge/internal/domain/line_classification",
    "lexforge/internal/domain/models",
    "lexforge/internal/domain/paragraphs",
    "lexforge/internal/domain/patterns",
    "lexforge/internal/domain/structure",
    "lexforge/internal/domain/text",
    "lexforge/internal/domain/titles",
)
MAX_MODULE_LINES = 900
MAX_ENTRY_POINT_LINES = 40
ENTRY_POINT_ALLOWED_MODULES = {"__future__", "cli", "pathlib", "sys"}
CLI_FORBIDDEN_PREFIXES = (
    "lexforge.domain",
    "lexforge.application",
    "lexforge.adapters",
    "ocr",
)
LEXFORGE_RING_PREFIXES = (
    "lexforge.domain",
    "lexforge.application",
    "lexforge.adapters",
)
DOMAIN_FORBIDDEN_PREFIXES = (
    "lexforge.application",
    "lexforge.adapters",
    "lexforge.api",
    "ocr",
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def _absolute_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _package_imports(path: Path, nodes: set[str]) -> set[str]:
    """Módulos propios importados, calificados (``ocr.internal.reader``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module in nodes:
                modules.add(node.module)
            elif node.module.split(".")[0] in PACKAGES:
                modules.add(node.module.split(".")[0])
    return modules


def _module_files() -> list[tuple[str, Path]]:
    """Todos los módulos propios, calificados; ``__init__`` es su paquete."""
    files: list[tuple[str, Path]] = []
    for package, directory in PACKAGES.items():
        for path in sorted(directory.rglob("*.py")):
            parts = [package, *path.relative_to(directory).with_suffix("").parts]
            if parts[-1] == "__init__":
                parts.pop()
            files.append((".".join(parts), path))
    return files


def _find_cycle(graph: dict[str, set[str]]) -> list[str]:
    visiting: set[str] = set()
    visited: set[str] = set()

    def walk(node: str, path: list[str]) -> list[str]:
        if node in visiting:
            return path[path.index(node) :] + [node]
        if node in visited:
            return []
        visiting.add(node)
        for neighbour in sorted(graph.get(node, ())):
            cycle = walk(neighbour, path + [node])
            if cycle:
                return cycle
        visiting.discard(node)
        visited.add(node)
        return []

    for module in sorted(graph):
        cycle = walk(module, [])
        if cycle:
            return cycle
    return []


@pytest.mark.parametrize("module", PURE_MODULES)
def test_pure_modules_do_not_import_pdf_or_ocr_libraries(module):
    # ARRANGE
    package, *relative = module.split("/")
    source = PACKAGES[package].joinpath(*relative).with_suffix(".py")

    # ACT
    imports = _imported_modules(source)

    # ASSERT
    forbidden = imports & FORBIDDEN_DOMAIN_IMPORTS
    assert forbidden == set(), f"{module}.py importa {sorted(forbidden)}"


def test_package_modules_do_not_depend_on_the_entry_point():
    # ARRANGE
    files = _module_files()

    # ACT
    offenders = [
        name for name, path in files if ENTRY_POINT_NAME in _imported_modules(path)
    ]

    # ASSERT
    assert offenders == []


def test_package_has_no_import_cycles():
    # ARRANGE
    files = _module_files()
    nodes = {name for name, _ in files}
    graph = {name: _package_imports(path, nodes) for name, path in files}

    # ACT
    cycle = _find_cycle(graph)

    # ASSERT
    assert cycle == []


def test_entry_point_only_wires_the_cli():
    # ARRANGE
    tree = ast.parse(ENTRY_POINT.read_text(encoding="utf-8"))

    # ACT
    definitions = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]

    # ASSERT
    assert definitions == []
    assert _imported_modules(ENTRY_POINT) <= ENTRY_POINT_ALLOWED_MODULES


def test_cli_is_an_adapter_over_the_public_api():
    # ARRANGE
    files = [
        (name, path) for name, path in _module_files() if name.startswith("cli")
    ]

    # ACT
    offenders = [
        name
        for name, path in files
        if any(module.startswith(CLI_FORBIDDEN_PREFIXES)
               for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def test_no_module_regrows_into_a_monolith():
    # ARRANGE
    sizes = {
        name: len(path.read_text(encoding="utf-8").splitlines())
        for name, path in [*_module_files(), ("main.py", ENTRY_POINT)]
    }

    # ACT
    oversized = {name: size for name, size in sizes.items() if size > MAX_MODULE_LINES}

    # ASSERT
    assert oversized == {}
    assert sizes["main.py"] <= MAX_ENTRY_POINT_LINES


def test_public_api_exports_every_declared_name():
    # ARRANGE
    declared = lexforge.__all__

    # ACT
    missing = [name for name in declared if not hasattr(lexforge, name)]

    # ASSERT
    assert missing == []


def test_tests_do_not_depend_on_the_entry_point():
    # ARRANGE
    direct_imports: list[str] = []

    # ACT
    for test_file in (ROOT / "tests").rglob("test_*.py"):
        imports = _imported_modules(test_file)
        if ENTRY_POINT_NAME in imports:
            direct_imports.append(test_file.name)

    # ASSERT
    assert direct_imports == []


def test_lexforge_internals_are_only_imported_inside_lexforge():
    # ARRANGE
    outside = [
        (name, path)
        for name, path in _module_files()
        if not (name == "lexforge" or name.startswith("lexforge."))
    ]
    outside += [
        (path.name, path)
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if "unit_tests" not in path.parts
    ]
    outside += [(path.name, path) for path in sorted((ROOT / "tests").glob("conftest.py"))]

    # ACT
    offenders = [
        name
        for name, path in outside
        if any(module.startswith(LEXFORGE_RING_PREFIXES)
               for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def test_domain_does_not_depend_on_outer_rings():
    # ARRANGE
    files = sorted((PACKAGES["lexforge"] / "domain").rglob("*.py"))

    # ACT
    offenders = [
        path.name
        for path in files
        if any(module.startswith(DOMAIN_FORBIDDEN_PREFIXES)
               for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def test_application_does_not_depend_on_adapters_or_frameworks():
    # ARRANGE
    files = sorted((PACKAGES["lexforge"] / "application").rglob("*.py"))
    forbidden = ("lexforge.adapters", "lexforge.api", "ocr", *FORBIDDEN_DOMAIN_IMPORTS)

    # ACT
    offenders = [
        path.name
        for path in files
        if any(module.startswith(forbidden) for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def test_cli_internals_are_only_imported_inside_cli():
    # ARRANGE
    outside = [
        (name, path)
        for name, path in _module_files()
        if not (name == "cli" or name.startswith("cli."))
    ]
    outside += [
        (path.name, path)
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
    ]
    outside += [
        (path.name, path) for path in sorted((ROOT / "tests").glob("conftest.py"))
    ]

    # ACT
    offenders = [
        name
        for name, path in outside
        if any(module.startswith("cli.internal") for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def _top_level_imports(directory: Path) -> dict[str, set[str]]:
    """Paquetes de primer nivel que importa cada fichero ``.py`` de ``directory``."""
    return {
        str(path.relative_to(ROOT)): _imported_modules(path)
        for path in sorted(directory.rglob("*.py"))
        if "__pycache__" not in path.parts
    }


@pytest.mark.parametrize(
    ("package", "other"),
    [("ocr", "lexforge"), ("lexforge", "ocr"), ("cli", "ocr")],
)
def test_ocr_and_lexforge_are_independent(package, other):
    # ARRANGE
    folders = [PACKAGES[package], ROOT / "tests" / package] if package != "cli" else [PACKAGES[package]]

    # ACT
    offenders = [
        name
        for folder in folders
        if folder.is_dir()
        for name, imports in _top_level_imports(folder).items()
        if other in imports
    ]

    # ASSERT
    assert offenders == [], f"{package} importa {other} en {offenders}"


def test_ocr_exposes_only_the_reader_interface_and_its_implementation():
    # ARRANGE
    import ocr

    # ACT
    exposed = set(ocr.__all__)

    # ASSERT
    assert exposed == {"OcrReader", "OcrEngine"}


def test_ocr_internals_are_only_imported_inside_ocr():
    # ARRANGE
    outside = [
        (name, path)
        for name, path in _module_files()
        if not (name == "ocr" or name.startswith("ocr."))
    ]
    outside += [
        (path.name, path) for path in sorted((ROOT / "tools").glob("*.py"))
    ]
    outside += [
        (path.name, path)
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if "unit_tests" not in path.parts and "component_tests" not in path.parts
    ]

    # ACT
    offenders = [
        name
        for name, path in outside
        if any(module.startswith("ocr.internal") for module in _absolute_imports(path))
    ]

    # ASSERT
    assert offenders == []


def test_ocr_integration_tests_only_use_the_public_api():
    # ARRANGE
    files = sorted((ROOT / "tests" / "ocr" / "integration_tests").rglob("*.py"))

    # ACT
    offenders = [
        str(path.relative_to(ROOT))
        for path in files
        if any(module.startswith("ocr.internal") for module in _absolute_imports(path))
    ]

    # ASSERT
    assert files
    assert offenders == []
