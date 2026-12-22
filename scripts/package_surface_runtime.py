#!/usr/bin/env python3
"""The run-time leg of the package surface gate (:mod:`package_surface`).

An interpreter audit hook records every program start and native library load
that a run executes, however the code that makes it names, imports or reaches
the module, because the interpreter reports the call itself. The hook only
records: one JSON line per event, appended to the file named by
:data:`LOG_ENV`. It never raises.

A start counts for the package when a package frame is on its stack, or when
no frame of the test tree is on it (site ``unattributed``). Only a start with a
test frame and no package frame is the test's own. Each counted start must be
declared: its program in ``subprocess_targets``, ``dynamic@<site>`` there, or
``<program>@<site>`` in ``runtime_starts``. A native load whose first frame
outside the standard library is a package frame must match ``native@<site>``.

This module is standard library only. It is loaded by the test session plugin,
by the start-up file of the child processes the tests start, and by the smoke
run of a built wheel.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import sysconfig
import threading
from typing import Any, Iterable

#: Audit events that start a program or load native code. Each one is seen red
#: by its own cell in tests/test_package_surface_runtime.py on Linux CPython.
#: ``os.spawn*`` raises ``os.fork`` and then ``os.exec`` in the child on POSIX.
EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty", "pty.spawn", "ctypes.dlopen")
#: Paths that start a process with no audit event (measured, Python 3.12 and 3.13):
#: ``_posixsubprocess.fork_exec`` called directly, and ``multiprocessing`` with the
#: ``spawn`` or ``forkserver`` start method. The source scan lists each import of
#: these modules in shipped code as a ``process@`` site.
SILENT_PATHS = ("_posixsubprocess.fork_exec", "multiprocessing spawn", "multiprocessing forkserver")
LOG_ENV = "MIND_MEM_SURFACE_AUDIT_LOG"
TESTS_ENV = "MIND_MEM_SURFACE_TEST_ROOT"
_EVENT_SET = frozenset(EVENTS)
_PACKAGE = os.sep + "mind_mem" + os.sep
_STDLIB = tuple(os.path.realpath(p) + os.sep for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]} if p)
_SITE_DIRS = tuple(os.path.realpath(p) + os.sep for p in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]} if p)
_state: dict[str, Any] = {"installed": False}
_lock = threading.Lock()


def _is_package(filename: str) -> bool:
    return _PACKAGE in filename and not filename.startswith("<")


def _is_stdlib(filename: str) -> bool:
    if filename.startswith("<frozen "):
        return True
    real = os.path.realpath(filename)
    return real.startswith(_STDLIB) and not real.startswith(_SITE_DIRS)


def _module_of(filename: str) -> str:
    """``mind_mem.a.b`` for a file under a ``mind_mem`` directory."""
    tail = filename[filename.rindex(_PACKAGE) + 1 :]
    stem = tail[:-3] if tail.endswith(".py") else tail
    return stem.replace(os.sep, ".")


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value) if value is not None else ""


def program_of(event: str, args: tuple[Any, ...]) -> str:
    """The program an event starts, named as the scan names it."""
    if event in ("os.fork", "os.forkpty"):
        return "fork"
    if event == "ctypes.dlopen":
        return _text(args[0]) if args else ""
    first: Any = args[0] if args else None
    if event == "subprocess.Popen":
        executable, argv = args[0], args[1] if len(args) > 1 else None
        first = executable if executable else argv
    if event == "pty.spawn":
        first = args[0] if args else None
    if isinstance(first, (list, tuple)):
        first = first[0] if first else ""
    text = _text(first)
    if event in ("os.system", "subprocess.Popen", "pty.spawn") and " " in text.strip():
        text = text.strip().split()[0]
    if not text:
        return "dynamic"
    resolved = text if os.sep in text else (shutil.which(text) or text)
    if os.path.realpath(resolved) == os.path.realpath(sys.executable):
        return "sys.executable"
    return os.path.basename(text)


def _stack(frame: Any) -> list[str]:
    """``file:function`` of each frame, innermost first: kept on an unattributed start, to name its source."""
    out: list[str] = []
    while frame is not None and len(out) < 24:
        out.append(f"{frame.f_code.co_filename}:{frame.f_code.co_name}")
        frame = frame.f_back
    return out


def _attribute(frame: Any) -> tuple[str, str, bool]:
    """``(attribution, site, first frame outside the standard library is a package frame)``.

    The load of the running process that ``ctypes`` makes while it is first
    imported is the standard library's own, so it never counts for the package.
    """
    tests = os.environ.get(TESTS_ENV, "")
    site, test, first_outside = "", False, None
    while frame is not None:
        filename = frame.f_code.co_filename
        if first_outside is None and frame.f_code.co_name == "<module>" and filename.endswith(os.path.join("ctypes", "__init__.py")):
            first_outside = False
        if first_outside is None and not _is_stdlib(filename) and filename != __file__:
            first_outside = _is_package(filename)
        if not site and _is_package(filename):
            qualname = getattr(frame.f_code, "co_qualname", frame.f_code.co_name).replace(".<locals>", "")
            site = f"{_module_of(filename)}:{qualname}"  # named as the scan names a nested function
        if tests and os.path.realpath(filename).startswith(tests):
            test = True
        frame = frame.f_back
    if site:
        return "package", site, bool(first_outside)
    return ("test" if test else "unattributed"), "unattributed", bool(first_outside)


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in _EVENT_SET:
        return
    try:
        path = _state.get("log") or os.environ.get(LOG_ENV)
        if not path:
            return
        attribution, site, native_by_package = _attribute(sys._getframe(1))
        record = {
            "event": event,
            "program": program_of(event, args),
            "site": site,
            "attribution": attribution,
            "native_by_package": native_by_package,
            "pid": os.getpid(),
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
        }
        if attribution == "unattributed" and event != "ctypes.dlopen":
            record["stack"] = _stack(sys._getframe(1))
            record["thread"] = threading.current_thread().name
        line = json.dumps(record, sort_keys=True) + "\n"
        with _lock:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
    except BaseException:  # noqa: BLE001 - the hook records, it never changes the run
        return


def install(log: str | None = None) -> None:
    """Install the hook once in this process; *log* also goes to the children."""
    if log:
        _state["log"] = log
        os.environ[LOG_ENV] = log
    if not _state["installed"]:
        sys.addaudithook(_hook)
        _state["installed"] = True


def read_log(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unmatched(records: Iterable[dict[str, Any]], allowed: dict[str, Any]) -> list[str]:
    """Every counted start or package native load that the allow-list does not declare."""
    targets = set(allowed.get("subprocess_targets", []))
    runtime = set(allowed.get("runtime_starts", []))
    found: set[str] = set()
    for record in records:
        if record["attribution"] == "test":
            continue
        program, site = record["program"], record["site"]
        if record["event"] == "ctypes.dlopen":
            if record["native_by_package"] and f"native@{site}" not in targets:
                found.add(f"native@{site} (loads {program or 'the process itself'})")
            continue
        if program in targets or f"dynamic@{site}" in targets or f"{program}@{site}" in runtime:
            continue
        found.add(f"{program}@{site} ({record['event']})")
    return sorted(found)


def sites_seen(records: Iterable[dict[str, Any]]) -> set[str]:
    """The declared-entry names the records show executed: programs, ``dynamic@`` and ``native@`` sites."""
    seen: set[str] = set()
    for record in records:
        if record["attribution"] != "package":
            continue
        if record["event"] == "ctypes.dlopen":
            seen.add(f"native@{record['site']}")
        else:
            seen.update({record["program"], f"dynamic@{record['site']}", f"{record['program']}@{record['site']}"})
    return seen


#: Where the child start-up file lives: put this folder first on a child's PYTHONPATH.
STARTUP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "surface_audit_startup")


def smoke(root: str) -> dict[str, Any]:
    """Import every ``mind_mem`` module under *root* and list the tools of every server object.

    Runs in a child whose import path starts with the unpacked wheel at *root*.
    A ``__main__`` module is not imported, because importing it runs it; the
    console entry points are called apart, with ``--help``.
    """
    import asyncio
    import contextlib
    import gc
    import importlib
    import io

    import mind_mem

    assert os.path.realpath(mind_mem.__file__).startswith(os.path.realpath(root) + os.sep), mind_mem.__file__
    failed: dict[str, str] = {}
    skipped: list[str] = []
    for base, _dirs, files in sorted(os.walk(os.path.join(root, "mind_mem"))):
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue
            parts = os.path.relpath(os.path.join(base, filename[:-3]), root).split(os.sep)
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if parts[-1] == "__main__":
                skipped.append(name)
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    importlib.import_module(name)
            except BaseException as exc:  # noqa: BLE001 - every failure is a result
                failed[name] = f"{type(exc).__name__}: {exc}"[:300]
    fastmcp = sys.modules.get("fastmcp")
    servers = [obj for obj in gc.get_objects() if fastmcp is not None and isinstance(obj, fastmcp.FastMCP)]
    names: set[str] = set()
    for server in servers:
        try:
            tools = asyncio.run(server.list_tools(run_middleware=False))
        except TypeError:
            tools = asyncio.run(server.list_tools())
        names.update(tool.name for tool in tools)
    return {"failed": failed, "skipped": sorted(skipped), "servers": len(servers), "tools": sorted(names)}


#: Run as ``python -c SMOKE <this file> <unpacked wheel>`` with the wheel first on the import path.
SMOKE = (
    "import importlib.util, json, sys\n"
    "runtime = sys.modules.get('package_surface_runtime')\n"
    "if runtime is None:\n"
    "    spec = importlib.util.spec_from_file_location('package_surface_runtime', sys.argv[1])\n"
    "    runtime = importlib.util.module_from_spec(spec)\n"
    "    sys.modules['package_surface_runtime'] = runtime\n"
    "    spec.loader.exec_module(runtime)\n"
    "    runtime.install()\n"
    "print(json.dumps(runtime.smoke(sys.argv[2])))\n"
)
#: Run as ``python -c HELP <module> <attribute> <name>``: one console entry point with ``--help``.
HELP = (
    "import importlib, sys\n"
    "target = importlib.import_module(sys.argv[1])\n"
    "for part in sys.argv[2].split('.'):\n"
    "    target = getattr(target, part)\n"
    "sys.argv = [sys.argv[3], '--help']\n"
    "sys.exit(target())\n"
)
