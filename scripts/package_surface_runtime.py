#!/usr/bin/env python3
"""The run-time leg of the package surface gate (:mod:`package_surface`).

An interpreter audit hook records every program start and native library load
that a run executes, however the code that makes it names, imports or reaches
the module, because the interpreter reports the call itself. The hook only
records: one JSON line per event, appended to the file named by
:data:`LOG_ENV`. It never raises. It judges what the run executes, by Python
audit events on Linux.

A start is the package's when a frame of the installed package folder is on
its stack (the folder that ``mind_mem`` is imported from, not any folder of
that name); the first such frame is its site. A start with a frame of the test
tree and no package frame is the test's own. A start with a frame of a file
outside the package (a tool script that imports it), or in a process that has
loaded no shipped module (the pip process of the install test), has that
process as its site (``process:<name>``). Any other start is unattributed, and
an unattributed start is red. A started program is its resolved path: a
declared name matches only the file that ``PATH`` gives for that name at that
moment. A shell line (``os.system``, ``shell=True``, ``sh -c``) is red unless
the allow-list holds its exact text. A native load is the package's when the
first frame outside the standard library is a package frame, and unattributed
when no frame is outside it.

This module is standard library only. It is loaded by the test session plugin,
by the start-up file of the child processes the tests start, and by the smoke
run of a built wheel.
"""

from __future__ import annotations

import importlib.util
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
#: Folders whose frames are package frames, set only by a test that runs planted package code.
PACKAGE_ENV = "MIND_MEM_SURFACE_PACKAGE_DIRS"
#: Set in the environment of the control child: its start carries the value as ``control``.
CONTROL_ENV = "MIND_MEM_SURFACE_CONTROL"
#: Programs whose ``-c`` argument is a shell line.
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash", "busybox"})
_EVENT_SET = frozenset(EVENTS)
_STDLIB = tuple(os.path.realpath(p) + os.sep for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]} if p)
_SITE_DIRS = tuple(os.path.realpath(p) + os.sep for p in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]} if p)
_state: dict[str, Any] = {"installed": False, "package": None}
_lock = threading.Lock()


def package_dirs() -> tuple[str, ...]:
    """The installed package folder of this process, each with a trailing separator; empty when none is found."""
    found: tuple[str, ...] | None = _state["package"]
    if found is None:
        listed = [p for p in os.environ.get(PACKAGE_ENV, "").split(os.pathsep) if p]
        if not listed:
            try:
                spec = importlib.util.find_spec("mind_mem")
            except (ImportError, ValueError):
                spec = None
            listed = [os.path.dirname(spec.origin)] if spec is not None and spec.origin else []
        found = tuple(os.path.realpath(p) + os.sep for p in listed)
        if found:
            _state["package"] = found
    return found


def _package_root(filename: str) -> str | None:
    if filename.startswith("<"):
        return None
    real = os.path.realpath(filename)
    return next((d for d in package_dirs() if real.startswith(d)), None)


def _is_stdlib(filename: str) -> bool:
    if filename.startswith("<frozen "):
        return True
    real = os.path.realpath(filename)
    return real.startswith(_STDLIB) and not real.startswith(_SITE_DIRS)


def _module_of(filename: str, root: str) -> str:
    """``mind_mem.a.b`` for a file under the package folder *root*."""
    tail = os.path.relpath(os.path.realpath(filename), root)
    stem = tail[:-3] if tail.endswith(".py") else tail
    return ".".join(["mind_mem", *stem.split(os.sep)])


def _text(value: Any) -> str:
    if isinstance(value, (bytes, os.PathLike)):
        return os.fsdecode(value)
    return str(value) if value is not None else ""


def _argv(event: str, args: tuple[Any, ...]) -> tuple[str, list[str], Any]:
    """``(program as given, argv, env)`` of a start event."""
    if event == "subprocess.Popen":
        executable, argv, env = args[0], args[1] if len(args) > 1 else None, args[3] if len(args) > 3 else None
        listed = [_text(a) for a in argv] if isinstance(argv, (list, tuple)) else [_text(argv)]
        return _text(executable) or (listed[0] if listed else ""), listed, env
    if event in ("os.exec", "os.posix_spawn"):
        argv = args[1] if len(args) > 1 else ()
        return _text(args[0]) if args else "", [_text(a) for a in argv or ()], args[2] if len(args) > 2 else None
    if event == "pty.spawn":
        argv = args[0] if args else ""
        listed = [_text(a) for a in argv] if isinstance(argv, (list, tuple)) else _text(argv).split()
        return (listed[0] if listed else ""), listed, None
    return "", [], None


def resolve(program: str, env: Any = None) -> str:
    """The name a start is declared under: the bare name when ``PATH`` gives this very file for it, else its full path."""
    if not program:
        return "dynamic"
    path = env.get("PATH") if isinstance(env, dict) and isinstance(env.get("PATH"), str) else None
    full = os.path.realpath(program) if os.sep in program else os.path.realpath(shutil.which(program, path=path) or program)
    if full == os.path.realpath(sys.executable):
        return "sys.executable"
    name = os.path.basename(program)
    given = shutil.which(name, path=path)
    return name if given is not None and os.path.realpath(given) == full else full


def program_of(event: str, args: tuple[Any, ...]) -> tuple[str, str | None]:
    """``(program, shell line or None)`` of an event, the program named as the allow-list names it."""
    if event in ("os.fork", "os.forkpty"):
        return "fork", None
    if event == "ctypes.dlopen":
        return (_text(args[0]) if args else ""), None
    if event == "os.system":
        return "shell", _text(args[0]) if args else ""
    given, argv, env = _argv(event, args)
    if os.path.basename(given) in SHELLS and len(argv) >= 3 and argv[1] == "-c":
        return "shell", argv[2]  # judged by its whole text, never by its first word
    return resolve(given, env), None


def _stack(frame: Any) -> list[str]:
    """``file:function`` of each frame, innermost first: kept on an unattributed start, to name its source."""
    out: list[str] = []
    while frame is not None and len(out) < 24:
        out.append(f"{frame.f_code.co_filename}:{frame.f_code.co_name}")
        frame = frame.f_back
    return out


def _shipped_loaded() -> bool:
    """True when this process has loaded a module of the package folder, or the package itself."""
    seen: dict[str, bool] = _state.setdefault("shipped", {})
    for name, module in list(sys.modules.items()):
        if name == "mind_mem" or name.startswith("mind_mem.") or name == "mcp_server":
            return True
        if name not in seen:
            filename = getattr(module, "__file__", None)
            seen[name] = isinstance(filename, str) and _package_root(filename) is not None
        if seen[name]:
            return True
    return False


def _process_site() -> str:
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    name = spec.name.split(".")[0] if spec is not None and spec.name else os.path.basename(sys.argv[0] if sys.argv else "")
    return f"process:{name or 'python'}"


def _attribute(frame: Any) -> tuple[str, str, bool | None]:
    """``(attribution, site, first frame outside the standard library is a package frame, or None when there is none)``.

    The load of the running process that ``ctypes`` makes while it is first
    imported is the standard library's own, so it never counts for the package.
    """
    tests = os.environ.get(TESTS_ENV, "")
    site, test, first_outside, other = "", False, None, False
    while frame is not None:
        filename = frame.f_code.co_filename
        root = _package_root(filename)
        if first_outside is None and frame.f_code.co_name == "<module>" and filename.endswith(os.path.join("ctypes", "__init__.py")):
            first_outside = False
        if not _is_stdlib(filename) and filename != __file__:
            other = other or root is None
            if first_outside is None:
                first_outside = root is not None
        if not site and root is not None:
            qualname = getattr(frame.f_code, "co_qualname", frame.f_code.co_name).replace(".<locals>", "")
            site = f"{_module_of(filename, root)}:{qualname}"  # named as the scan names a nested function
        if tests and os.path.realpath(filename).startswith(tests):
            test = True
        frame = frame.f_back
    if site:
        return "package", site, first_outside
    if test:
        return "test", "test", first_outside
    if other or not _shipped_loaded():  # a file outside the package acts, or no shipped code is loaded
        return "process", _process_site(), first_outside
    return "unattributed", "unattributed", first_outside


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in _EVENT_SET:
        return
    try:
        path = _state.get("log") or os.environ.get(LOG_ENV)
        if not path:
            return
        attribution, site, first_outside = _attribute(sys._getframe(1))
        program, shell = program_of(event, args)
        record = {
            "event": event,
            "program": program,
            "site": site,
            "attribution": attribution,
            "native_by_package": bool(first_outside),
            "native_outside": first_outside is not None,
            "pid": os.getpid(),
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
            "control": os.environ.get(CONTROL_ENV, ""),
        }
        if shell is not None:
            record["shell"] = shell
        if attribution == "unattributed":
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
    package_dirs()  # the package folder is fixed before any code under test runs
    if not _state["installed"]:
        sys.addaudithook(_hook)
        _state["installed"] = True


def read_log(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unmatched(records: Iterable[dict[str, Any]], allowed: dict[str, Any], control: str | None = None) -> list[str]:
    """Every counted start or native load that the allow-list does not declare; *control* names this run's control start."""
    targets = set(allowed.get("subprocess_targets", []))
    runtime = set(allowed.get("runtime_starts", []))
    shells = set(allowed.get("shell_lines", []))
    found: set[str] = set()
    for record in records:
        attribution, program, site = record["attribution"], record["program"], record["site"]
        if attribution == "test" or (control is not None and record.get("control") == control):
            continue
        if record["event"] == "ctypes.dlopen":
            counted = bool(record["native_by_package"]) if attribution == "package" else not record.get("native_outside", True)
            if counted and f"native@{site}" not in targets:
                found.add(f"native@{site} (loads {program or 'the process itself'})")
            continue
        if "shell" in record:
            if record["shell"] not in shells:
                found.add(f"shell@{site}: {record['shell']!r} ({record['event']})")
            continue
        if attribution == "unattributed":
            found.add(f"{program}@unattributed ({record['event']})")  # unattributed is red; no entry declares it
        elif attribution == "process":
            if f"{program}@{site}" not in runtime:
                found.add(f"{program}@{site} ({record['event']})")
        elif program not in targets and f"dynamic@{site}" not in targets and f"{program}@{site}" not in runtime:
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
#: The control child: a Python process that starts one more, which only its own hook can record.
CONTROL = "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'], check=True)\n"


def run_control(env: dict[str, str], token: str, python: str = sys.executable) -> None:
    """Start the control child with *env*: its start is recorded only when its start-up installed the hook."""
    import subprocess

    subprocess.run([python, "-c", CONTROL], env={**env, CONTROL_ENV: token}, check=False, capture_output=True, timeout=120)


def control_seen(records: Iterable[dict[str, Any]], token: str) -> bool:
    """True when a child that the run started recorded the control start."""
    return any(r.get("control") == token and r["event"] == "subprocess.Popen" and r["program"] == "sys.executable" for r in records)


def smoke(root: str) -> dict[str, Any]:
    """Import every shipped module under *root* and list the tools of every server object.

    Runs in a child whose import path starts with the unpacked wheel at *root*:
    every module of ``mind_mem`` (private modules and subpackages too) and every
    top-level module of the wheel. A ``__main__`` module is not imported,
    because importing it runs it; the console entry points are called apart,
    with ``--help``.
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
    names = sorted(f[:-3] for f in os.listdir(root) if f.endswith(".py"))
    for base, _dirs, files in sorted(os.walk(os.path.join(root, "mind_mem"))):
        for filename in sorted(files):
            if filename.endswith(".py"):
                parts = os.path.relpath(os.path.join(base, filename[:-3]), root).split(os.sep)
                names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    for name in names:
        if name.rsplit(".", 1)[-1] == "__main__":
            skipped.append(name)
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - every failure is a result
            failed[name] = f"{type(exc).__name__}: {exc}"[:300]
    fastmcp = sys.modules.get("fastmcp")
    servers = [obj for obj in gc.get_objects() if fastmcp is not None and isinstance(obj, fastmcp.FastMCP)]
    tools: set[str] = set()
    for server in servers:
        try:
            listed = asyncio.run(server.list_tools(run_middleware=False))
        except TypeError:
            listed = asyncio.run(server.list_tools())
        tools.update(tool.name for tool in listed)
    return {
        "failed": failed,
        "skipped": sorted(skipped),
        "imported": len(names) - len(skipped),
        "servers": len(servers),
        "tools": sorted(tools),
    }


#: Run as ``python -c SMOKE <this file> <unpacked wheel>``: the start-up file must have installed the hook.
SMOKE = (
    "import json, sys\n"
    "runtime = sys.modules.get('package_surface_runtime')\n"
    "if runtime is None or not runtime._state['installed']:\n"
    "    raise SystemExit('the audit hook is not installed: the start-up file did not run')\n"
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
