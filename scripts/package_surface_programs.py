"""Which program a start runs, and the shell line it carries: one reading for both legs of the package surface gate.

The run-time leg (:mod:`package_surface_runtime`) names the program of each
start that the audit hook sees, and the scan (:mod:`package_surface_scan`)
names the program of each literal call. Both ask :func:`shell_command` whether
the call is a shell line, so a shell started with options before its command
text (``sh -ec``, ``sh -e -c``, ``bash -lc``, ``busybox sh -c``) is a shell line
in both.

A declared name matches only one file: the file that the ``PATH`` of the gate
gives for that name. That ``PATH`` is kept once, when the gate starts, and it
goes to the children of the run in :data:`GATE_PATH_ENV`. A start that brings
its own ``PATH``, or a program named by a path, is compared with that file by
real path, and a relative path is read against the working folder of the child.

This module is standard library only.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any

#: Programs whose ``-c`` option makes their next operand a shell line.
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash", "busybox"})
#: The ``PATH`` of the gate, kept for the children of the run.
GATE_PATH_ENV = "MIND_MEM_SURFACE_GATE_PATH"
#: Options of a shell that take the next argument as their value.
_VALUED = frozenset({"-o", "+o", "-O", "+O", "--rcfile", "--init-file"})
#: What :func:`shell_command` gives for a shell line whose text or options are computed.
COMPUTED = object()
_state: dict[str, Any] = {}


def gate_path() -> str | None:
    """The ``PATH`` of the gate: the one the run started with, kept the first time it is asked."""
    if "path" not in _state:
        _state["path"] = os.environ.get(GATE_PATH_ENV) or os.environ.get("PATH")
        if _state["path"] is not None:
            os.environ.setdefault(GATE_PATH_ENV, _state["path"])
    found: str | None = _state["path"]
    return found


def shell_command(argv: list[str | None], program: str | None = None) -> object:
    """The shell line of *argv*, :data:`COMPUTED`, or None when the call runs no shell line.

    *program* is the file that runs, when the call names it apart from
    ``argv[0]``; a ``None`` item of *argv* is a value that the reader cannot see.
    The options before the command text are read: ``-c`` in any group of
    letters (``-ec``, ``-lc``) makes the first operand after them the shell line.
    """
    first = program if program else (argv[0] if argv else None)
    if first is None:
        return None
    items = list(argv[1:])
    base = os.path.basename(first)
    if base == "busybox" and items and items[0] is not None and os.path.basename(items[0]) in SHELLS - {"busybox"}:
        items = items[1:]
    elif base not in SHELLS:
        return None
    command, index = False, 0
    while index < len(items):
        item = items[index]
        if item is None:
            return COMPUTED if command else None  # an option the reader cannot see
        if item == "--":
            index += 1
            break
        if item in _VALUED:
            index += 2
            continue
        if item.startswith("--"):
            index += 1
            continue
        if len(item) > 1 and item[0] in "-+":
            command = command or (item[0] == "-" and "c" in item[1:])
            index += 1
            continue
        break
    if not command:
        return None
    text = items[index] if index < len(items) else ""
    return COMPUTED if text is None else text


def literal_shell(node: Any) -> object:
    """:func:`shell_command` of a program list written in source (an ``ast`` list or tuple), or None for any other node."""
    import ast

    if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
        return None
    return shell_command([e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None for e in node.elts])


def text(value: Any) -> str:
    """*value* as text: a path or bytes decoded as the system decodes file names."""
    if isinstance(value, (bytes, os.PathLike)):
        return os.fsdecode(value)
    return str(value) if value is not None else ""


def argv_of(event: str, args: tuple[Any, ...]) -> tuple[str, list[str], Any, Any]:
    """``(program as given, argv, env, working folder)`` of a start event."""
    if event == "subprocess.Popen":  # (executable, args, cwd, env)
        executable, argv = args[0], args[1] if len(args) > 1 else None
        listed = [text(a) for a in argv] if isinstance(argv, (list, tuple)) else [text(argv)]
        return (
            text(executable) or (listed[0] if listed else ""),
            listed,
            args[3] if len(args) > 3 else None,
            args[2] if len(args) > 2 else None,
        )
    if event in ("os.exec", "os.posix_spawn"):  # (path, argv, env)
        argv = args[1] if len(args) > 1 else ()
        return text(args[0]) if args else "", [text(a) for a in argv or ()], args[2] if len(args) > 2 else None, None
    if event == "pty.spawn":
        argv = args[0] if args else ""
        listed = [text(a) for a in argv] if isinstance(argv, (list, tuple)) else text(argv).split()
        return (listed[0] if listed else ""), listed, None, None
    return "", [], None, None


def resolve(program: str, env: Any = None, cwd: Any = None) -> str:
    """The name a start is declared under: the bare name when the gate's ``PATH`` gives this very file for it, else its full path."""
    if not program:
        return "dynamic"
    if isinstance(env, dict) and isinstance(env.get("PATH"), str):
        path: str | None = env["PATH"]
    else:
        path = os.environ.get("PATH")
    if os.sep in program or (os.altsep is not None and os.altsep in program):
        folder = text(cwd) if cwd is not None else os.getcwd()
        full = os.path.realpath(os.path.join(folder, program))
    else:
        found = shutil.which(program, path=path)
        full = os.path.realpath(found) if found is not None else program
    if full == os.path.realpath(sys.executable):
        return "sys.executable"
    name = os.path.basename(program)
    allowed = shutil.which(name, path=gate_path())
    return name if allowed is not None and os.path.realpath(allowed) == full else full


def program_of(event: str, args: tuple[Any, ...]) -> tuple[str, str | None]:
    """``(program, shell line or None)`` of an event, the program named as the allow-list names it."""
    if event in ("os.fork", "os.forkpty"):
        return "fork", None
    if event == "ctypes.dlopen":
        return (text(args[0]) if args else ""), None
    if event == "os.system":
        return "shell", text(args[0]) if args else ""
    given, argv, env, cwd = argv_of(event, args)
    line = shell_command(list(argv), given)
    if isinstance(line, str):
        return "shell", line  # judged by its whole text, never by its first word
    return resolve(given, env, cwd), None
