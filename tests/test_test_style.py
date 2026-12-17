"""Meta-test: la suite de tests debe respetar la estructura AAA de ``testing.md``.

Cada test debe declarar los bloques ``# ARRANGE``, ``# ACT`` y ``# ASSERT``
en ese orden, con una sola sentencia en el bloque ACT y una línea en blanco
antes de cada bloque. Los tests de integración y de componente usan GIVEN/WHEN/THEN.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
ARRANGE = "# ARRANGE"
ACT = "# ACT"
ASSERT = "# ASSERT"
MARKERS = (ARRANGE, ACT, ASSERT)
# Los tests de integración y de componente usan GIVEN/WHEN/THEN en lugar de AAA.
EXEMPT_FILES = {
    "test_integration.py",
    "test_ocr_suite.py",
    "test_page_layout_detection.py",
    "test_diagnostic_outputs.py",
    "test_vlm_page_reading.py",
    "test_layout_model_loading.py",
    "test_test_style.py",
}
EXPECTED_ACT_STATEMENTS = 1


def aaa_violations(source: str) -> list[str]:
    """Devuelve una lista de violaciones de formato AAA del módulo dado."""
    lines = source.splitlines()
    return [
        problem
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        for problem in _function_violations(node, lines)
    ]


def _function_violations(node: ast.FunctionDef, lines: list[str]) -> list[str]:
    problems = _marker_problems(node, lines)
    positions = _marker_positions(node, lines)
    if positions is None:
        return problems
    return problems + _spacing_problems(node, lines, positions) + _act_problems(
        node, positions
    )


def _marker_problems(node: ast.FunctionDef, lines: list[str]) -> list[str]:
    problems = []
    for marker in MARKERS:
        count = len(_marker_lines(node, lines, marker))
        if count != 1:
            problems.append(f"{node.name}: '{marker}' aparece {count} veces")
    return problems


def _marker_positions(node: ast.FunctionDef, lines: list[str]) -> dict[str, int] | None:
    positions = {}
    for marker in MARKERS:
        found = _marker_lines(node, lines, marker)
        if len(found) != 1:
            return None
        positions[marker] = found[0]
    return positions


def _marker_lines(node: ast.FunctionDef, lines: list[str], marker: str) -> list[int]:
    return [
        index
        for index in range(node.lineno - 1, _last_line(node))
        if lines[index].strip() == marker
    ]


def _last_line(node: ast.FunctionDef) -> int:
    return node.end_lineno or node.lineno


def _spacing_problems(
    node: ast.FunctionDef, lines: list[str], positions: dict[str, int]
) -> list[str]:
    problems = []
    if positions[ARRANGE] != _body_start_line(node):
        problems.append(f"{node.name}: '{ARRANGE}' debe ir justo tras el 'def'")
    for marker in (ACT, ASSERT):
        if lines[positions[marker] - 1].strip():
            problems.append(f"{node.name}: falta una línea en blanco antes de '{marker}'")
    if not positions[ARRANGE] < positions[ACT] < positions[ASSERT]:
        problems.append(f"{node.name}: los bloques AAA están desordenados")
    return problems


def _body_start_line(node: ast.FunctionDef) -> int:
    """Índice 0-based de la primera línea libre del 'def', tras el docstring."""
    docstring = _docstring(node)
    return (docstring.end_lineno or docstring.lineno) if docstring else node.lineno


def _docstring(node: ast.FunctionDef) -> ast.Expr | None:
    first = node.body[0] if node.body else None
    if not isinstance(first, ast.Expr) or not isinstance(first.value, ast.Constant):
        return None
    return first if isinstance(first.value.value, str) else None


def _act_problems(node: ast.FunctionDef, positions: dict[str, int]) -> list[str]:
    act_line = positions[ACT] + 1
    assert_line = positions[ASSERT] + 1
    statements = [
        statement
        for statement in node.body
        if statement.lineno > act_line and (statement.end_lineno or 0) < assert_line
    ]
    if len(statements) == EXPECTED_ACT_STATEMENTS:
        return []
    return [f"{node.name}: el bloque ACT tiene {len(statements)} sentencias"]


def _test_files() -> list[Path]:
    return sorted(
        path
        for path in TESTS_DIRECTORY.rglob("test_*.py")
        if path.name not in EXEMPT_FILES
    )


def test_every_test_follows_the_aaa_structure():
    # ARRANGE
    files = _test_files()

    # ACT
    violations = {
        path.name: aaa_violations(path.read_text(encoding="utf-8")) for path in files
    }

    # ASSERT
    assert {name: problems for name, problems in violations.items() if problems} == {}


def test_guard_accepts_a_well_formed_test():
    # ARRANGE
    source = (
        "def test_example():\n"
        "    # ARRANGE\n"
        "    text = 'x'\n"
        "\n"
        "    # ACT\n"
        "    result = text.strip()\n"
        "\n"
        "    # ASSERT\n"
        "    assert result == 'x'\n"
    )

    # ACT
    violations = aaa_violations(source)

    # ASSERT
    assert violations == []


def test_guard_flags_a_missing_assert_block():
    # ARRANGE
    source = (
        "def test_example():\n"
        "    # ARRANGE\n"
        "    text = 'x'\n"
        "\n"
        "    # ACT\n"
        "    result = text.strip()\n"
    )

    # ACT
    violations = aaa_violations(source)

    # ASSERT
    assert violations


def test_guard_flags_two_statements_in_the_act_block():
    # ARRANGE
    source = (
        "def test_example():\n"
        "    # ARRANGE\n"
        "    first = 1\n"
        "\n"
        "    # ACT\n"
        "    second = first\n"
        "    third = second\n"
        "\n"
        "    # ASSERT\n"
        "    assert third == 1\n"
    )

    # ACT
    violations = aaa_violations(source)

    # ASSERT
    assert violations == ["test_example: el bloque ACT tiene 2 sentencias"]


def test_guard_flags_a_missing_blank_line_before_assert():
    # ARRANGE
    source = (
        "def test_example():\n"
        "    # ARRANGE\n"
        "    text = 'x'\n"
        "\n"
        "    # ACT\n"
        "    result = text.strip()\n"
        "    # ASSERT\n"
        "    assert result == 'x'\n"
    )

    # ACT
    violations = aaa_violations(source)

    # ASSERT
    assert violations == [
        "test_example: falta una línea en blanco antes de '# ASSERT'"
    ]
