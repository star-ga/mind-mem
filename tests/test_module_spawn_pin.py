# Copyright 2026 STARGA, Inc.
"""Static pin: every child interpreter of shipped code is built by ``module_spawn``.

``python -m <module>`` (and ``-c``, and a script on stdin) puts the working
directory first on ``sys.path``, so a ``mind_mem/`` or ``pip/`` folder there
ran as the user whenever a spawn of our own module was written by hand.
:mod:`mind_mem.module_spawn` is the one place that builds such a command.
This test parses every file of ``src/`` with ``ast``, resolves import aliases
(``import os as o``, ``from os import execv``, ``from sys import executable``),
and fails on:

* a string that is ``-c`` or starts with ``-m``, or an argv list whose first
  item names a Python interpreter, outside the helper,
* a use of ``sys.executable`` or ``sys._base_executable`` (also through
  ``getattr``), or ``shutil.which`` of a Python interpreter,
* a call of ``os.exec*``, ``os.spawn*``, ``os.posix_spawn*``, ``os.system``,
  ``os.popen``, ``pty.spawn``, ``multiprocessing.set_executable`` or
  ``asyncio.create_subprocess_*``,
* any import of ``multiprocessing``, ``pty`` or
  ``concurrent.futures.ProcessPoolExecutor``: a ``spawn`` or ``forkserver``
  child (the Linux default from 3.14) imports its modules again, and the
  cwd of the parent can shadow them. ``src`` uses none of them.

unless the (file, function, kind) row is in :data:`ALLOWED`, with its reason.
The table is literal and fail-closed: a new row is a reviewed change. The
shell and text files are pinned by ``tests/test_shell_spawn_pin.py``.
"""

from __future__ import annotations

import ast
import pathlib
import re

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
    ("bench/repo_task_validation.py", "_hypothesis_flags", "-c"): "probe of the foreign tree's interpreter in its sandbox, by design",
}

_OS_SPAWN_PREFIXES = ("os.exec", "os.spawn", "os.posix_spawn")
_SPAWN_CALLS = frozenset({"os.system", "os.popen", "pty.spawn", "multiprocessing.set_executable"})
_EXECUTABLES = frozenset({"sys.executable", "sys._base_executable"})
_FORBIDDEN_IMPORTS = {"multiprocessing": "multiprocessing", "pty": "pty", "concurrent.futures.ProcessPoolExecutor": "ProcessPoolExecutor"}
_PYTHON_NAME = re.compile(r"(?:.*[/\\])?python[0-9.]*(?:\.exe)?\Z")


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> dotted name, from every import of *tree* (``import os as o``, ``from os import execv``)."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _dotted(node: ast.AST, names: dict[str, str]) -> str:
    """The dotted name of a ``Name`` or ``Attribute`` chain with aliases resolved; ``""`` for anything else."""
    if isinstance(node, ast.Name):
        return names.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value, names)
        return f"{base}.{node.attr}" if base else ""
    return ""


def _is_python(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(_PYTHON_NAME.match(node.value))


def _call_kind(node: ast.Call, names: dict[str, str]) -> str | None:
    name = _dotted(node.func, names)
    if name.startswith(_OS_SPAWN_PREFIXES) or name in _SPAWN_CALLS:
        return name
    if name.startswith("asyncio.create_subprocess_") or name.endswith(".set_executable"):
        return name
    if name == "getattr" and len(node.args) >= 2 and _dotted(node.args[0], names) == "sys":
        attr = node.args[1]
        if isinstance(attr, ast.Constant) and f"sys.{attr.value}" in _EXECUTABLES:
            return "sys.executable"
    if name == "shutil.which" and node.args and _is_python(node.args[0]):
        return "which python"
    return None


def _node_kind(node: ast.AST, names: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value == "-c":
            return "-c"
        if node.value.startswith("-m"):
            return "-m"
    elif isinstance(node, (ast.Attribute, ast.Name)) and _dotted(node, names) in _EXECUTABLES:
        return "sys.executable"
    elif isinstance(node, (ast.List, ast.Tuple)) and node.elts and _is_python(node.elts[0]):
        return "python argv"
    elif isinstance(node, ast.Call):
        return _call_kind(node, names)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [f"{node.module}.{a.name}" for a in node.names]
        if isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
        for mod in mods:
            for forbidden, kind in _FORBIDDEN_IMPORTS.items():
                if mod == forbidden or mod.startswith(forbidden + "."):
                    return kind
    return None


def scan(source: str) -> list[tuple[str, str, int]]:
    """Each spawn finding of *source* as ``(function, kind, line)``."""
    tree = ast.parse(source)
    names = _aliases(tree)
    found: list[tuple[str, str, int]] = []

    def visit(node: ast.AST, func: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
            if (kind := _node_kind(child, names)) is not None:
                found.append((func, kind, getattr(child, "lineno", 0)))
            elif isinstance(child, ast.Attribute) and _dotted(child, names) == "concurrent.futures.ProcessPoolExecutor":
                found.append((func, "ProcessPoolExecutor", child.lineno))
            visit(child, name)

    visit(tree, "<module>")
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
        # The fail-open forms: each one ran a child that could import a cwd package, and none was found.
        'from sys import executable\nimport subprocess\ndef go():\n    subprocess.run([executable, "-mmind_mem.x"])\n',
        'import shutil, subprocess\ndef go():\n    subprocess.run(shutil.which("python3") + " -mmind_mem.x", shell=True)\n',
        "import subprocess\ndef go():\n    subprocess.run(['python3', '-c', 'import mind_mem'])\n",
        "from concurrent.futures import ProcessPoolExecutor\ndef go():\n    ProcessPoolExecutor().submit(print)\n",
        "import concurrent.futures\ndef go():\n    concurrent.futures.ProcessPoolExecutor()\n",
        "import multiprocessing\ndef go():\n    multiprocessing.get_context('spawn').Process(target=print).start()\n",
        "from multiprocessing import get_context\ndef go():\n    get_context('forkserver').Process(target=print).start()\n",
        "import subprocess, sys\ndef go():\n    subprocess.run([getattr(sys, 'executable'), 'x.py'])\n",
        "import subprocess, sys\ndef go():\n    subprocess.run([sys._base_executable, 'x.py'])\n",
        "import pty\ndef go():\n    pty.spawn(['sh'])\n",
        "import os as o\ndef go():\n    o.execv('/bin/sh', ['sh'])\n",
        "from os import execv\ndef go():\n    execv('/bin/sh', ['sh'])\n",
        "import sys as s\nimport subprocess\ndef go():\n    subprocess.run([s.executable, 'x.py'])\n",
    ],
)
def test_control_a_planted_direct_spawn_is_found(planted: str) -> None:
    findings = scan(planted)
    assert findings and all((("planted.py", func, kind) not in ALLOWED) for func, kind, _ in findings)


@pytest.mark.parametrize(
    "clean",
    [
        "import shutil\ndef go():\n    return shutil.which('git')\n",
        "from concurrent.futures import ThreadPoolExecutor\ndef go():\n    ThreadPoolExecutor().submit(print)\n",
        "import os as _os\ndef go():\n    return _os.path.join('a', 'b')\n",
        "def go():\n    return {'backend': 'python'}\n",
    ],
)
def test_control_code_with_no_spawn_is_clean(clean: str) -> None:
    assert scan(clean) == []
