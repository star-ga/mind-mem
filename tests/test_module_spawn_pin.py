# Copyright 2026 STARGA, Inc.
"""Static pin: every child interpreter of shipped code is built by ``module_spawn``.

``python -m <module>`` puts the working directory first on ``sys.path``, so a
``mind_mem/`` or ``pip/`` folder there ran as the user whenever a spawn of our
own module was written by hand. :mod:`mind_mem.module_spawn` is the one place
that builds such a command. This test parses every file of ``src/`` with
``ast`` and fails on:

* a ``"-m"`` string, or a use of ``sys.executable``, outside the helper,
* a call of ``os.exec*``, ``os.spawn*``, ``os.system``, ``os.popen``,
  ``os.posix_spawn*``, ``multiprocessing.set_executable`` or
  ``asyncio.create_subprocess_*``,

unless the (file, function) pair is a row of :data:`ALLOWED`, with its
reason. The table is literal and fail-closed: a new row is a reviewed change.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "mind_mem"
HELPER = "module_spawn.py"

#: (file relative to src/mind_mem, enclosing function, finding kind) -> reason.
ALLOWED: dict[tuple[str, str, str], str] = {
    ("self_update.py", "is_pipx_install", "sys.executable"): "reads the interpreter path to detect pipx; no spawn",
    ("client_mcp.py", "mcp_server_spec", "sys.executable"): "MCP client config record; the client runs a script path, not -m",
    ("init_workspace.py", "init", "sys.executable"): "bakes the interpreter path into the validate.sh shim; no spawn",
    ("bench/ab_cli.py", "_add_common", "sys.executable"): "argparse default of --python for sandboxed pytest runs of another tree",
    ("bench/repo_task_cli.py", "_parse_args", "sys.executable"): "argparse default of --python for sandboxed pytest runs of another tree",
    ("bench/repo_task_validation.py", "run_pytest", "-m"): "pytest of a foreign tree in its sandbox (cwd=tree by design)",
}

_OS_SPAWN_PREFIXES = ("exec", "spawn", "posix_spawn")
_OS_SPAWN_NAMES = frozenset({"system", "popen"})


def _call_kind(node: ast.Call) -> str | None:
    func = node.func
    if not isinstance(func, ast.Attribute):
        return None
    base = ast.unparse(func.value)
    if base == "os" and (func.attr.startswith(_OS_SPAWN_PREFIXES) or func.attr in _OS_SPAWN_NAMES):
        return f"os.{func.attr}"
    if func.attr == "set_executable" or func.attr.startswith("create_subprocess_"):
        return f"{base}.{func.attr}"
    return None


def scan(source: str) -> list[tuple[str, str, int]]:
    """Each spawn finding of *source* as ``(function, kind, line)``."""
    found: list[tuple[str, str, int]] = []

    def visit(node: ast.AST, func: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
            kind = None
            if isinstance(child, ast.Constant) and child.value == "-m":
                kind = "-m"
            elif isinstance(child, ast.Attribute) and ast.unparse(child) == "sys.executable":
                kind = "sys.executable"
            elif isinstance(child, ast.Call):
                kind = _call_kind(child)
            if kind is not None:
                found.append((func, kind, getattr(child, "lineno", 0)))
            visit(child, name)

    visit(ast.parse(source), "<module>")
    return found


def _findings() -> list[tuple[str, str, str, int]]:
    rows = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel == HELPER:
            continue
        for func, kind, line in scan(path.read_text(encoding="utf-8")):
            rows.append((rel, func, kind, line))
    return rows


def test_every_spawn_goes_through_the_helper() -> None:
    stray = [f"{rel}:{line} {func}() {kind}" for rel, func, kind, line in _findings() if (rel, func, kind) not in ALLOWED]
    why = "spawn outside mind_mem.module_spawn (use module_command, or add a row with its reason):\n"
    assert not stray, why + "\n".join(stray)


def test_every_allowed_row_is_still_needed() -> None:
    seen = {(rel, func, kind) for rel, func, kind, _ in _findings()}
    assert not set(ALLOWED) - seen, f"rows with no finding left: {sorted(set(ALLOWED) - seen)}"


def test_the_helper_is_the_one_place_that_builds_the_command() -> None:
    kinds = {kind for _, kind, _ in scan((SRC / HELPER).read_text(encoding="utf-8"))}
    assert kinds == {"-m", "sys.executable"}


@pytest.mark.parametrize(
    "planted",
    [
        'import subprocess, sys\ndef go():\n    subprocess.run([sys.executable, "-m", "mind_mem.validate_py", "ws"])\n',
        'import subprocess\ndef go(py):\n    subprocess.Popen([py, "-m", "mind_mem.self_update"])\n',
        "import os\ndef go():\n    os.execv('/usr/bin/python3', ['python3'])\n",
        "import multiprocessing\ndef go():\n    multiprocessing.set_executable('/x')\n",
    ],
)
def test_control_a_planted_direct_spawn_is_found(planted: str) -> None:
    findings = scan(planted)
    assert findings and all((("planted.py", func, kind) not in ALLOWED) for func, kind, _ in findings)
