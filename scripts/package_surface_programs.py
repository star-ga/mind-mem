"""Which program a start runs: one reading and one table of start functions for both legs of the package surface gate.

The run-time leg (:mod:`package_surface_runtime`) names the program of each
start that the audit hook sees, and the scan (:mod:`package_surface_scan`)
names the program of each call in the source. Both read the start functions
from :data:`STARTS`.

The rule is one: what the gate cannot resolve without doubt is
``unresolved``, and an unresolved start is red. A declared name matches only
one file, the file that the ``PATH`` of the gate gives for that name. That
``PATH`` is kept once, when the gate starts, and it goes to the children of the
run in :data:`GATE_PATH_ENV`. A start is resolved only when

* its program is an absolute path, or
* its program is a bare name, the call searches ``PATH`` for it, the
  environment of the call is None or an exact ``dict`` of ``str`` to ``str``,
  that ``PATH`` holds only absolute, non-empty entries, and the search finds
  the file.

A start of a shell (:data:`SHELLS`, also behind ``env``) is a shell line,
whatever its options: it passes only when its whole argument list is on the
allow-list, word for word.

This module is standard library only.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from typing import Any

#: The closed list of shells: a start of one is a shell line, read by the base name of its program.
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "busybox", "cmd", "powershell", "pwsh"})
#: The ``PATH`` of the gate, kept for the children of the run.
GATE_PATH_ENV = "MIND_MEM_SURFACE_GATE_PATH"
#: What a start is named when the gate cannot resolve it; the reason follows it.
UNRESOLVED = "unresolved"
#: The program of the shell line that ``shell=True``, ``os.system`` and their kin start.
SYSTEM_SHELL = "/bin/sh"
_FORMS = ("v", "ve", "vp", "vpe", "l", "le", "lp", "lpe")
#: Every start function of the standard library, by module: ``search`` when it searches ``PATH`` for a bare
#: name, ``exact`` when it runs the path that it is given, ``shell`` when it runs a shell line.
STARTS: dict[str, dict[str, str]] = {
    "subprocess": {n: "search" for n in ("run", "Popen", "call", "check_call", "check_output")}
    | {"getoutput": "shell", "getstatusoutput": "shell"},
    "os": {"system": "shell", "popen": "shell", "startfile": "exact", "posix_spawn": "exact", "posix_spawnp": "search"}
    | {f"{kind}{form}": "search" if "p" in form else "exact" for kind in ("exec", "spawn") for form in _FORMS},
    "asyncio": {"create_subprocess_exec": "search", "create_subprocess_shell": "shell"},
    "asyncio.subprocess": {"create_subprocess_exec": "search", "create_subprocess_shell": "shell"},
    "pty": {"spawn": "search"},
    "loop": {"subprocess_exec": "search", "subprocess_shell": "shell"},  # methods of an event loop, after the protocol factory
}
#: Audit events that start a program or load native code.
EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty", "pty.spawn", "ctypes.dlopen")
_state: dict[str, Any] = {}


def gate_path() -> str | None:
    """The ``PATH`` of the gate: the one the run started with, kept the first time it is asked."""
    if "path" not in _state:
        _state["path"] = os.environ.get(GATE_PATH_ENV) or os.environ.get("PATH")
        if _state["path"] is not None:
            os.environ.setdefault(GATE_PATH_ENV, _state["path"])
    found: str | None = _state["path"]
    return found


def _base(name: str) -> str:
    return os.path.basename(name).lower().removesuffix(".exe")


def shell_program(argv: list[str | None], program: str | None = None) -> bool | None:
    """True when the start runs a shell (by its base name, also behind ``env``), None when a computed word hides it."""
    first = program if program else (argv[0] if argv else None)
    if first is None:
        return None
    if _base(first) != "env":
        return _base(first) in SHELLS
    for item in argv[1:]:
        if item is None:
            return None
        if not item.startswith("-") and "=" not in item:
            return _base(item) in SHELLS
    return False


def shell_line(argv: list[str | None]) -> str | None:
    """The whole argument list of a shell start, word for word, or None when a word of it is computed."""
    return None if any(item is None for item in argv) else shlex.join(str(item) for item in argv)


def text(value: Any) -> str:
    """*value* as text: a path or bytes decoded as the system decodes file names."""
    if isinstance(value, (bytes, os.PathLike)):
        return os.fsdecode(value)
    return str(value) if value is not None else ""


def argv_of(event: str, args: tuple[Any, ...]) -> tuple[str, list[str], Any, str]:
    """``(program as given, argv, env, how the call finds the program)`` of a start event."""
    if event == "subprocess.Popen":  # (executable, args, cwd, env): the executable is args[0] unless the call gave its own
        executable, argv = text(args[0]) if args else "", args[1] if len(args) > 1 else None
        listed = [text(a) for a in argv] if isinstance(argv, (list, tuple)) else [text(argv)]
        how = "search" if not listed or executable in ("", listed[0]) else "exact"
        return executable or (listed[0] if listed else ""), listed, args[3] if len(args) > 3 else None, how
    if event in ("os.exec", "os.posix_spawn"):  # (path, argv, env): the path is the file that runs
        argv = args[1] if len(args) > 1 else ()
        return text(args[0]) if args else "", [text(a) for a in argv or ()], args[2] if len(args) > 2 else None, "exact"
    if event == "pty.spawn":
        argv = args[0] if args else ""
        listed = [text(a) for a in argv] if isinstance(argv, (list, tuple)) else text(argv).split()
        return (listed[0] if listed else ""), listed, None, "search"
    return "", [], None, "exact"


def search_path(env: Any) -> str | None:
    """The ``PATH`` that the search of a start with *env* reads, or None when it is not resolved without doubt."""
    if env is None:
        path = os.environ.get("PATH")
    elif type(env) is dict and all(type(k) is str and type(v) is str for k, v in env.items()):
        path = env.get("PATH")
    else:
        return None
    if not path or not all(entry and os.path.isabs(entry) for entry in path.split(os.pathsep)):
        return None
    return path


def unresolved(reason: str) -> str:
    """The name of a start that the gate cannot resolve, with *reason*: it is red whatever the allow-list holds."""
    return f"{UNRESOLVED} ({reason})"


def resolve(program: str, env: Any = None, how: str = "search") -> str:
    """The name a start is declared under, or :func:`unresolved` with the reason.

    The bare name when the gate's ``PATH`` gives this very file for it, ``sys.executable`` for the running
    interpreter, else the full path of the file.
    """
    if not program:
        return "dynamic"
    if os.path.isabs(program):
        full = os.path.realpath(program)
    elif os.sep in program or (os.altsep is not None and os.altsep in program):
        return unresolved(f"the relative path {program!r}")
    elif how != "search":
        return unresolved(f"the bare name {program!r} in a call that does not search PATH")
    else:
        path = search_path(env)
        if path is None:
            return unresolved(f"the environment of the call for {program!r} is not an exact str dict with an absolute PATH")
        found = shutil.which(program, path=path)
        if found is None:
            return unresolved(f"no file named {program!r} on the PATH of the call")
        full = os.path.realpath(found)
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
        return "shell", shell_line([SYSTEM_SHELL, "-c", text(args[0]) if args else ""])
    given, argv, env, how = argv_of(event, args)
    if shell_program(list(argv), given):
        return "shell", shell_line(list(argv))  # judged by its whole argument list, never by its first word
    return resolve(given, env, how), None
