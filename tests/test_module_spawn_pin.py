# Copyright 2026 STARGA, Inc.
"""Static pin: every child interpreter of shipped code is built by ``module_spawn``.

``python -m <module>`` (and ``-c``, and a script on stdin) puts the working
directory first on ``sys.path``, so a ``mind_mem/`` or ``pip/`` folder there
ran as the user whenever a spawn of our own module was written by hand.
:mod:`mind_mem.module_spawn` is the one place that builds such a command.
This test parses every file of ``src/`` with ``ast``, resolves import aliases
(``import os as o``, ``from os import execv``, ``from sys import executable``),
and fails on:

* a string that is ``-c`` or starts with ``-m``, or an argv list led by a
  Python interpreter (also a module constant that names one, and also after
  a launcher such as ``env``, ``nice -n 5`` or ``uv run``), outside the helper,
* a combined run flag (``-Bc``, ``-Em``) or a joined ``-c`` code
  (``-cimport mind_mem``) anywhere in an argv list, a list of flags only that
  holds ``-`` (``("-B", "-")``), and an interpreter flag ``-`` (a script on
  stdin) after an interpreter that is not a plain command name; the scan
  steps over the values of ``-X``, ``-W`` and ``-Q``, and it reads an argv
  built with ``+`` or ``*`` (a literal list, or a module constant) as one list,
* a command string (for ``shell=True``; also an f-string, a ``.format`` or
  ``%`` template, or a ``+`` concatenation, as for ``shlex.split``) where a
  Python interpreter or a placeholder is followed by such a flag,
* a use of ``sys.executable``, ``sys._base_executable`` or ``sys.orig_argv``
  (also through ``getattr``), ``shutil.which`` of a Python interpreter, an
  argv led by a path joined from parts that end in an interpreter name
  (``os.path.join(d, "python3")``, ``d + "/python3"``), or by the ``py``
  launcher with a version flag (``py -3``),
* a call of ``os.exec*``, ``os.spawn*``, ``os.posix_spawn*``, ``os.system``,
  ``os.popen``, ``pty.spawn``, ``multiprocessing.set_executable`` or
  ``asyncio.create_subprocess_*``, also through ``getattr`` with a literal name,
* any import of ``multiprocessing``, ``pty``, ``runpy``,
  ``concurrent.futures.ProcessPoolExecutor`` or ``concurrent.futures.process``: a ``spawn`` or ``forkserver``
  child (the Linux default from 3.14) imports its modules again, and the
  cwd of the parent can shadow them. ``src`` uses none of them.
* a dynamic import (``__import__``, ``importlib.import_module``) of a literal
  name of a module that starts a process (``os``, ``subprocess``, ``pty``,
  ``multiprocessing``, ``asyncio``, ``concurrent.futures.process``,
  ``runpy``), and a star import (``from os import *``) of one.

unless the (file, function, kind) row is in :data:`ALLOWED`, with its reason.
The table is literal and fail-closed: a new row is a reviewed change. The
shell and text files are pinned by ``tests/test_shell_spawn_pin.py``. The planted
and clean controls of :func:`scan` are in ``tests/test_module_spawn_pin_controls.py``.
"""

from __future__ import annotations

import ast
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "mind_mem"
HELPER = "module_spawn.py"

#: (file relative to src/mind_mem, enclosing function, finding kind) -> reason.
ALLOWED: dict[tuple[str, str, str], str] = {
    ("self_update.py", "is_pipx_install", "sys.executable"): "reads the interpreter path to detect pipx; no spawn",
    ("client_mcp.py", "mcp_server_spec", "sys.executable"): "MCP client config record; the client runs a script path, not -m",
    ("approval_identity.py", "rollback_text", "command string"): "an error text that names the command for the operator; no spawn",
    ("key_lineage.py", "reserved_name_report", "command string"): "an advice text that names the command for the operator; no spawn",
    ("vector_guard.py", "guard_rebuild", "command string"): "an error text that names the command for the operator; no spawn",
    ("vector_provenance.py", "<module>", "command string"): "an error text that names the command for the operator; no spawn",
    ("init_workspace.py", "init", "sys.executable"): "bakes the interpreter path into the validate.sh shim; no spawn",
    ("bench/ab_cli.py", "_add_common", "sys.executable"): "argparse default of --python for sandboxed pytest runs of another tree",
    ("bench/repo_task_cli.py", "_parse_args", "sys.executable"): "argparse default of --python for sandboxed pytest runs of another tree",
    ("bench/repo_task_validation.py", "run_pytest", "-m"): "pytest of a foreign tree in its sandbox (cwd=tree by design)",
    ("bench/repo_task_validation.py", "_hypothesis_flags", "-c"): "probe of the foreign tree's interpreter in its sandbox, by design",
    ("stage_trace_schema.py", "<module>", "python argv"): "VERSION_KEYS names the libraries a trace file records; the tuple is no argv",
}

_OS_SPAWN_PREFIXES = ("os.exec", "os.spawn", "os.posix_spawn")
_SPAWN_CALLS = frozenset({"os.system", "os.popen", "pty.spawn", "multiprocessing.set_executable"})
_EXECUTABLES = frozenset({"sys.executable", "sys._base_executable", "sys.orig_argv"})
_FORBIDDEN_IMPORTS = {
    "multiprocessing": "multiprocessing",
    "pty": "pty",
    "runpy": "runpy",
    "concurrent.futures.ProcessPoolExecutor": "ProcessPoolExecutor",
    "concurrent.futures.process": "ProcessPoolExecutor",
}
_PROCESS_POOL = ("concurrent.futures.ProcessPoolExecutor", "concurrent.futures.process")
#: Modules that start a process: a dynamic import (``__import__``, ``importlib.import_module``) or a star import of one is found.
_PROCESS_MODULES = ("os", "posix", "nt", "subprocess", "pty", "multiprocessing", "asyncio", "concurrent.futures.process", "runpy")
_DYNAMIC_IMPORTS = frozenset({"__import__", "builtins.__import__", "importlib.import_module", "importlib.__import__"})
#: The Windows launcher ``py``, found with a version flag (``py -3``, ``py -3.12``, ``py -V:3.12``).
_PY_LAUNCHER = re.compile(r"(?:.*[/\\])?py(?:\.exe)?\Z")
_PYTHON_NAME = re.compile(r"(?:.*[/\\])?python[0-9.]*(?:\.exe)?\Z")
#: A short-flag cluster of the interpreter that ends in ``-c`` or ``-m`` (its value may be joined: ``-cimport x``, ``-mmod``).
_RUN_FLAG = re.compile(r"-[bBdEhiIOPqsSuvVx]*[cm]")
#: A run flag that is no other tool's flag, so it is found anywhere: a combined cluster, or ``-c`` with joined code.
_ANYWHERE_FLAG = re.compile(r"-[bBdEhiIOPqsSuvVx]+[cm]\S*|-[bBdEhiIOPqsSuvVx]*c\S*[\s;(]")
#: Interpreter flags whose value is the next argv item.
_VALUED_FLAGS = frozenset({"-X", "-W", "-Q", "--check-hash-based-pycs"})
#: Commands that run the rest of their argv as a command (their own options are skipped).
_LAUNCHERS = frozenset(
    {"env", "nice", "ionice", "nohup", "timeout", "stdbuf", "setsid", "sudo", "doas", "chrt", "taskset", "time", "exec"}
    | {"uv", "uvx", "pipx", "poetry", "pdm", "hatch", "rye", "conda", "xvfb-run"}
)
#: In a command string: an interpreter or a placeholder, its other flags, then a run flag; or an interpreter, then ``-`` (stdin).
_FLAGS = r"(?:\s+-[A-Za-z]\S*(?:\s+[^\s-]\S*)?)*?\s+"
_COMMAND = re.compile(
    r"(?:\A|[\s;&|(`'\"])(?:"
    r"(?:\S*[/\\])?(?:python[0-9.]*(?:\.exe)?|\{[^{}]*\}|%(?:\([^)]*\))?s)" + _FLAGS + r"-[bBdEhiIOPqsSuvVx]*[cm]"
    r"|(?:\S*[/\\])?python[0-9.]*(?:\.exe)?" + _FLAGS + r"-(?=\s|\Z))"
)
#: Keyword arguments whose string is text for people (argparse), not a command.
_DISPLAY_KEYWORDS = frozenset({"prog", "usage", "help", "description", "epilog"})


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


def _is_python(node: ast.AST, consts: dict[str, ast.AST] | None = None) -> bool:
    """A string that names a Python interpreter, a module constant that holds one, or a path joined from parts that end in one."""
    if isinstance(node, ast.Name) and consts and node.id in consts:
        node = consts[node.id]
    if isinstance(node, (ast.Call, ast.BinOp, ast.JoinedStr)):  # os.path.join(d, "python3"), d + "/python3", f"{d}/python3"
        return any(_is_python(part) for part in ast.walk(node) if isinstance(part, ast.Constant))
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(_PYTHON_NAME.match(node.value))


def _is_process_module(name: object) -> bool:
    return isinstance(name, str) and any(name == mod or name.startswith(mod + ".") for mod in _PROCESS_MODULES)


def _str(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _constants(tree: ast.Module) -> dict[str, ast.AST]:
    """Module-level ``NAME = <str, list or tuple literal>``: an interpreter name or an argv part kept in a constant."""
    out: dict[str, ast.AST] = {}
    for node in tree.body:
        target, value = (node.targets[0], node.value) if isinstance(node, ast.Assign) and len(node.targets) == 1 else (None, None)
        if isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and isinstance(value, (ast.Constant, ast.List, ast.Tuple)):
            out[target.id] = value
    return out


def _elements(node: ast.AST, consts: dict[str, ast.AST]) -> list[ast.AST] | None:
    """The items of an argv built from literal lists: ``[a, *B]``, ``[a] + [b]``, ``[a] * 1``; ``None`` for anything else."""
    if isinstance(node, ast.Name) and isinstance(consts.get(node.id), (ast.List, ast.Tuple)):
        node = consts[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        items: list[ast.AST] = []
        for elt in node.elts:
            inner = _elements(elt.value, consts) if isinstance(elt, ast.Starred) else None
            items.extend(inner if inner is not None else [elt])
        return items
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _elements(node.left, consts), _elements(node.right, consts)
        return None if left is None and right is None else [*(left or [node.left]), *(right or [node.right])]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _elements(node.left, consts) or _elements(node.right, consts)
    return None


def _spawn_call(name: str) -> bool:
    return name.startswith((*_OS_SPAWN_PREFIXES, "asyncio.create_subprocess_")) or name in _SPAWN_CALLS or name.endswith(".set_executable")


def _call_kind(node: ast.Call, names: dict[str, str]) -> str | None:
    name = _dotted(node.func, names)
    if _spawn_call(name):
        return name
    if name == "getattr" and len(node.args) >= 2 and (attr := _str(node.args[1])) is not None:
        target = f"{_dotted(node.args[0], names)}.{attr}"
        if target in _EXECUTABLES:
            return "sys.executable"
        if _spawn_call(target):
            return target  # getattr(os, "execv")
    if name == "shutil.which" and node.args and _is_python(node.args[0]):
        return "which python"
    if name in _DYNAMIC_IMPORTS and node.args and _is_process_module(_str(node.args[0])):
        return "dynamic import"
    return None


def _interpreters(elts: list[ast.AST], consts: dict[str, ast.AST]) -> list[int]:
    """The argv positions that can hold the interpreter: a Python name after any launcher prefix, or a value (a variable)."""
    first = _str(elts[0])
    if first is None or _is_python(elts[0], consts):
        return [0]
    if first.rsplit("/", 1)[-1] not in _LAUNCHERS:
        return []  # led by a plain command name (``git``, ``sh``): not an interpreter
    named = [i for i, item in enumerate(elts) if _is_python(item, consts)]
    return named[:1] or [i for i, item in enumerate(elts) if _str(item) is None]


def _stdin_or_run_flag(flags: list[ast.AST]) -> bool:
    """The interpreter's own flags (the items after it): ``-``, or a joined or combined ``-c`` or ``-m``."""
    skip = False
    for item in flags:
        flag = _str(item)
        if skip:
            skip = False
            continue
        if flag is None or not flag.startswith("-"):
            return False  # the script or the first argument: the interpreter flags end here
        if flag in _VALUED_FLAGS:
            skip = True
        elif flag == "-" or (_RUN_FLAG.match(flag) and flag != "-c" and not flag.startswith("-m")):
            return True
    return False


def _argv_kind(elts: list[ast.AST], consts: dict[str, ast.AST]) -> str | None:
    """``python argv``, or ``run flag`` for ``[py, "-Bc", ...]``, ``[py, "-X", "utf8", "-"]``, ``["env", "python3", "-"]``."""
    if any((flag := _str(item)) is not None and _ANYWHERE_FLAG.fullmatch(flag) for item in elts):
        return "run flag"
    if _PY_LAUNCHER.match(_str(elts[0]) or "") and re.match(r"-(?:[0-9]|V:)", _str(elts[1]) or ""):
        return "python argv"
    if all(_str(item) is not None and re.fullmatch(r"-[A-Za-z]?\S*", _str(item) or "") for item in elts) and any(
        _str(item) == "-" for item in elts
    ):
        return "run flag"  # a list of interpreter flags only, kept for a later argv (``FLAGS = ("-B", "-")``)
    for at in _interpreters(elts, consts):
        if at and _is_python(elts[at], consts):
            return "python argv"
        if _stdin_or_run_flag(elts[at + 1 :]):
            return "run flag"
    return None


def _template(node: ast.AST) -> str:
    """The text of an f-string or a ``+`` concatenation of strings, with ``{}`` for each value."""
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _template(node.left) + _template(node.right)
    return _str(node) or "{}"


def _node_kind(node: ast.AST, names: dict[str, str], consts: dict[str, ast.AST]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value == "-c":
            return "-c"
        if node.value.startswith("-m"):
            return "-m"
        if _COMMAND.search(node.value):
            return "command string"
    elif isinstance(node, (ast.JoinedStr, ast.BinOp)) and _COMMAND.search(_template(node)):
        return "command string"
    elif isinstance(node, (ast.Attribute, ast.Name)) and _dotted(node, names) in _EXECUTABLES:
        return "sys.executable"
    elif isinstance(node, (ast.List, ast.Tuple)) and node.elts and _is_python(node.elts[0], consts):
        return "python argv"
    elif isinstance(node, (ast.List, ast.Tuple, ast.BinOp)) and (elts := _elements(node, consts)) and len(elts) > 1:
        return _argv_kind(elts, consts)
    elif isinstance(node, ast.Call):
        return _call_kind(node, names)
    elif isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names) and _is_process_module(node.module):
        return "star import"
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
    names, consts = _aliases(tree), _constants(tree)
    found: list[tuple[str, str, int]] = []
    # A bare string statement (a docstring) is text for people: it runs nothing.
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    docs |= {
        id(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg in _DISPLAY_KEYWORDS and isinstance(n.value, ast.Constant)
    }

    def visit(node: ast.AST, func: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
            if id(child) in docs:
                continue
            if (kind := _node_kind(child, names, consts)) is not None:
                found.append((func, kind, getattr(child, "lineno", 0)))
            elif isinstance(child, ast.Attribute) and _dotted(child, names).startswith(_PROCESS_POOL):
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
