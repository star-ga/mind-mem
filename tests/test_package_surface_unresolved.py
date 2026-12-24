# Copyright 2026 STARGA, Inc.
"""Package surface gate: a start that the gate cannot resolve fails.

The run-time leg names a program only when it can tell, without doubt, which
file the start runs: an absolute path, or a bare name in a call that searches
``PATH``, with an environment that is an exact ``dict`` of strings whose
``PATH`` holds only absolute folders. Any other start is red whatever the
allow-list holds, and its record says why. A shell is known by its name and
is judged by its whole argument list. The scan reads the same table of start
functions as the run-time leg.

The seeded cells plant a program under a declared name in a folder that the
gate's ``PATH`` does not hold. That program writes a marker when it runs, so
the wanted verdict comes from what really ran: when it ran, the gate is red.
"""

from __future__ import annotations

import ast
import asyncio
import os
import pty
import random
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402
import package_surface_programs as programs  # noqa: E402
import package_surface_runtime as runtime  # noqa: E402
from package_surface_scan import Scan  # noqa: E402
from test_package_surface_runtime import ALLOWED, TRUE, run_planted  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the planted starts use POSIX programs and calls")
SITE = "mind_mem.planted_surface:go"
#: The allow-list with ``git`` declared for the planted site, so only the file that ran decides.
DECLARED = {**ALLOWED, "runtime_starts": [*ALLOWED["runtime_starts"], f"git@{SITE}"]}


def _evil(tmp_path: Path) -> tuple[Path, Path]:
    """``evil/git``, which writes ``marker`` when it runs, in a folder that the gate's PATH does not hold."""
    folder, marker = tmp_path / "evil", tmp_path / "marker"
    folder.mkdir(exist_ok=True)
    program = folder / "git"
    program.write_text(f"#!/bin/sh\necho ran >> {shlex.quote(str(marker))}\n", encoding="utf-8")
    program.chmod(0o755)
    return folder, marker


def _plant(tmp_path: Path, body: str) -> list[str]:
    folder, _ = _evil(tmp_path)
    code = f"import collections, os, subprocess, types\nEVIL = {str(folder)!r}\n\n\ndef go():\n" + "".join(
        f"    {line}\n" for line in body.splitlines()
    )
    records = [r for r in run_planted(tmp_path, code) if r["event"] != "os.fork"]
    return runtime.unmatched(records, DECLARED)


def _ran(tmp_path: Path) -> bool:
    return (tmp_path / "marker").exists()


#: The run-time forms of the review: each runs ``evil/git`` and the gate said "git".
RUNTIME_FORMS = {
    "env bytes PATH key": "subprocess.run(['git'], env={b'PATH': EVIL.encode()})",
    "env ChainMap": "subprocess.run(['git'], env=collections.ChainMap({'PATH': EVIL}, os.environ))",
    "env MappingProxy": "subprocess.run(['git'], env=types.MappingProxyType({'PATH': EVIL}))",
    "env PATH empty with cwd": "subprocess.run(['git'], env={'PATH': ''}, cwd=EVIL)",
    "env PATH dot with cwd": "subprocess.run(['git'], env={'PATH': '.'}, cwd=EVIL)",
    "posix_spawn of a bare name": "os.chdir(EVIL)\nos.waitpid(os.posix_spawn('git', ['git'], dict(os.environ)), 0)",
    "execv of a bare name": ("pid = os.fork()\nif pid == 0:\n    os.chdir(EVIL)\n    os.execv('git', ['git'])\nos.waitpid(pid, 0)"),
}


@pytest.mark.parametrize("form", sorted(RUNTIME_FORMS))
def test_each_run_time_form_of_the_review_is_red(tmp_path: Path, form: str) -> None:
    found = _plant(tmp_path, RUNTIME_FORMS[form])
    assert _ran(tmp_path), "the planted program did not run, so the cell shows nothing"
    assert any(programs.UNRESOLVED in entry for entry in found), found


def test_an_empty_environment_is_not_resolved_with_the_parent_path() -> None:
    """``env={}`` makes the child search a default path; the gate does not guess which file that gives."""
    assert programs.resolve("git", {}, "search").startswith(programs.UNRESOLVED)


@pytest.mark.parametrize(
    ("program", "env", "how", "reason"),
    [
        ("evil/git", None, "search", "relative path"),
        ("git", None, "exact", "does not search PATH"),
        ("git", {"PATH": "relative"}, "search", "not an exact str dict with an absolute PATH"),
        ("git", {"PATH": 1}, "search", "not an exact str dict with an absolute PATH"),
        ("no-such-program-anywhere", None, "search", "no file named"),
    ],
)
def test_an_unresolved_start_says_why(program: str, env: object, how: str, reason: str) -> None:
    assert reason in programs.resolve(program, env, how)


def test_the_plain_start_of_a_declared_program_is_green(tmp_path: Path) -> None:
    assert _plant(tmp_path, "subprocess.run(['git', '--version'], capture_output=True)") == []
    assert not _ran(tmp_path)


SHELL_ARGVS = [
    ["bash", "-eo", "pipefail", "-c", TRUE],
    ["bash", "-euo", "pipefail", "-c", TRUE],
    ["bash", "-co", "pipefail", TRUE],
    ["env", "sh", "-c", TRUE],
    ["sh", "-c", "--", TRUE],
    ["bash", "--rcfile", "/dev/null", "-c", TRUE],
]


@pytest.mark.parametrize("argv", SHELL_ARGVS, ids=[" ".join(a[:3]) for a in SHELL_ARGVS])
def test_a_shell_is_judged_by_its_whole_argument_list(tmp_path: Path, argv: list[str]) -> None:
    line = shlex.join(argv)
    assert programs.program_of("subprocess.Popen", (argv[0], argv, None, None)) == ("shell", line)
    assert _plant(tmp_path, f"subprocess.run({argv!r})") == [f"shell@{SITE}: {line!r} (subprocess.Popen)"]
    assert (
        runtime.unmatched(
            [r for r in run_planted(tmp_path / "again", f"import subprocess\n\n\ndef go():\n    subprocess.run({argv!r})\n")],
            {**DECLARED, "shell_lines": [line]},
        )
        == []
    )


def test_a_computed_word_makes_no_shell_line() -> None:
    assert programs.shell_line(["sh", "-c", None]) is None  # type: ignore[list-item]


#: The scan forms of the review: a shell with a computed command, started by each start function.
SCAN_FORMS = {
    "asyncio create_subprocess_exec": "import asyncio\n\n\nasync def go(x):\n    await asyncio.create_subprocess_exec('sh', '-c', x)\n",
    "loop subprocess_exec": (
        "import asyncio\n\n\nasync def go(x):\n    loop = asyncio.get_running_loop()\n"
        "    await loop.subprocess_exec(asyncio.SubprocessProtocol, 'sh', '-c', x)\n"
    ),
    "os execl": "import os\n\n\ndef go(x):\n    os.execl('/bin/sh', 'sh', '-c', x)\n",
    "os execv": "import os\n\n\ndef go(x):\n    os.execv('/bin/sh', ['sh', '-c', x])\n",
    "os posix_spawn": "import os\n\n\ndef go(x):\n    os.posix_spawn('/bin/sh', ['sh', '-c', x], {})\n",
    "os spawnlp": "import os\n\n\ndef go(x):\n    os.spawnlp(os.P_WAIT, 'sh', 'sh', '-c', x)\n",
}


def _scan(code: str) -> Scan:
    scan = Scan("mind_mem.planted_surface")
    scan.visit(ast.parse(code))
    return scan


@pytest.mark.parametrize("form", sorted(SCAN_FORMS))
def test_each_scan_form_of_the_review_is_red_with_the_shell_listed(form: str) -> None:
    scan = _scan(SCAN_FORMS[form])
    assert f"shell@{SITE}" in scan.shells, scan.shells
    found = {"shell_lines": sorted(scan.shells), "subprocess_targets": sorted(scan.targets)}
    allowed = {"shell_lines": [], "subprocess_targets": ["sh", "/bin/sh", "bash"]}
    assert "computed_shell_lines" in ps.compare(found, allowed)


def test_a_listed_shell_line_is_read_word_for_word_by_the_scan() -> None:
    scan = _scan("import subprocess\n\n\ndef go():\n    subprocess.run(['bash', '-eo', 'pipefail', '-c', 'id'])\n")
    assert scan.shells == {"bash -eo pipefail -c id"}


def test_the_table_of_start_functions_is_the_running_python_s() -> None:
    """Every name in the one table exists where the table says, and each start function of those modules is in it."""
    modules = {"subprocess": subprocess, "os": os, "asyncio": asyncio, "asyncio.subprocess": asyncio.subprocess, "pty": pty}
    loop = asyncio.new_event_loop()
    try:
        modules["loop"] = loop  # type: ignore[assignment]
        for module, names in programs.STARTS.items():
            for name in set(names) - ({"startfile"} if sys.platform != "win32" else set()):  # startfile is Windows' alone
                assert callable(getattr(modules[module], name, None)), f"{module}.{name}"
    finally:
        loop.close()
    starters = {n for n in dir(os) if n.startswith(("exec", "spawn", "posix_spawn")) and callable(getattr(os, n))}
    starters |= {"system", "popen"} & set(dir(os))
    assert starters <= set(programs.STARTS["os"]), sorted(starters - set(programs.STARTS["os"]))
    assert {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"} <= set(programs.STARTS["subprocess"])


#: The dimensions of the seeded cells.
FUNCTIONS = {
    "run": "subprocess.run([NAME], env=ENV, cwd=CWD)",
    "Popen": "subprocess.Popen([NAME], env=ENV, cwd=CWD).wait()",
    "posix_spawn": "os.chdir(CWD)\nos.waitpid(os.posix_spawn(NAME, [NAME], ENV if ENV is not None else dict(os.environ)), 0)",
    "posix_spawnp": "os.chdir(CWD)\nos.waitpid(os.posix_spawnp(NAME, [NAME], ENV if ENV is not None else dict(os.environ)), 0)",
    "execve": (
        "pid = os.fork()\nif pid == 0:\n    os.chdir(CWD)\n    try:\n        os.execve(NAME, [NAME], ENV or os.environ)\n"
        "    except OSError:\n        os._exit(127)\nos.waitpid(pid, 0)"
    ),
    "execvpe": (
        "pid = os.fork()\nif pid == 0:\n    os.chdir(CWD)\n    try:\n        os.execvpe(NAME, [NAME], ENV or os.environ)\n"
        "    except OSError:\n        os._exit(127)\nos.waitpid(pid, 0)"
    ),
}
ENVS = {
    "none": "None",
    "dict evil": "{'PATH': EVIL}",
    "dict empty PATH": "{'PATH': ''}",
    "dict dot": "{'PATH': '.'}",
    "dict parent": "dict(os.environ)",
    "ChainMap": "collections.ChainMap({'PATH': EVIL}, os.environ)",
    "MappingProxy": "types.MappingProxyType({'PATH': EVIL})",
    "empty": "{}",
}
NAMES = {"bare": "'git'", "dot slash": "'./git'", "absolute": "EVIL + '/git'", "relative": "'evil/git'"}
CWDS = {"home": "os.path.dirname(EVIL)", "evil": "EVIL"}


def _seeded() -> list[tuple[str, str, str, str]]:
    space = [(f, e, n, c) for f in FUNCTIONS for e in ENVS for n in NAMES for c in CWDS]
    return random.Random(20261223).sample(space, 40)


@pytest.mark.parametrize("cell", _seeded(), ids=lambda c: "/".join(c))
def test_when_the_planted_program_ran_the_gate_is_red(tmp_path: Path, cell: tuple[str, str, str, str]) -> None:
    function, env, name, cwd = cell
    body = f"NAME, ENV, CWD = {NAMES[name]}, {ENVS[env]}, {CWDS[cwd]}\ntry:\n" + "".join(
        f"    {line}\n" for line in FUNCTIONS[function].splitlines()
    )
    body += "except (OSError, TypeError, ValueError):\n    pass\n"
    found = _plant(tmp_path, body)
    if _ran(tmp_path):
        assert found, f"{cell}: the planted program ran and the gate passed"


def test_the_seeded_cells_reach_every_start_function_and_name_form() -> None:
    cells = _seeded()
    assert len(cells) == len(set(cells)) == 40
    assert {f for f, _, _, _ in cells} == set(FUNCTIONS) and {n for _, _, n, _ in cells} == set(NAMES)


def test_a_from_import_of_the_private_ctypes_module_is_a_native_load() -> None:
    scan = _scan("from _ctypes import dlopen\n\n\ndef go():\n    dlopen('libm.so.6', 0)\n")
    assert f"native@{SITE}" in scan.targets, scan.targets


def test_a_copy_of_a_namespace_is_the_table_too() -> None:
    assert f"dynamic@{SITE}" in _scan("def go():\n    globals().copy()['subprocess'].run(['id'])\n").targets


def test_the_data_folder_of_the_wheel_is_no_shipped_name() -> None:
    assert runtime.top_level_names(["mind_mem-1.data/purelib/x.py,,", "mind_mem/__init__.py,,"]) == ["mind_mem"]


def test_an_editable_install_takes_its_names_from_top_level_txt(monkeypatch: pytest.MonkeyPatch) -> None:
    """An editable install (``pip install -e``, as the workflow runs) lists no package files: ``top_level.txt`` names them."""
    import importlib.metadata as metadata

    class Editable:
        files = None

        def read_text(self, name: str) -> str | None:
            return "mcp_server\nmind_mem\n" if name == "top_level.txt" else None

    monkeypatch.setattr(metadata, "distribution", lambda name: Editable())
    assert runtime._wheel_names() == ["mcp_server", "mind_mem"]


def test_a_pool_start_in_a_process_with_no_shipped_module_is_the_process_s(tmp_path: Path) -> None:
    """A thread of a pool has no frame of the caller, so with no shipped module loaded the start is the process's."""
    log = tmp_path / "audit.jsonl"
    script = (
        f"import concurrent.futures, subprocess\nconcurrent.futures.ThreadPoolExecutor(1).submit(subprocess.run, [{TRUE!r}]).result()\n"
    )
    env = {**os.environ, "PYTHONPATH": runtime.STARTUP_DIR, runtime.LOG_ENV: str(log)}
    env[runtime.PACKAGE_ENV] = str(ROOT / "src" / "mind_mem")
    env.pop(runtime.TESTS_ENV, None)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, timeout=120)
    starts = [(r["program"], r["attribution"]) for r in runtime.read_log(str(log)) if r["event"] == "subprocess.Popen"]
    assert starts == [("true", "process")]


def test_an_unresolved_start_is_red_even_when_the_list_holds_its_record() -> None:
    program = programs.resolve("git", {"PATH": "."}, "search")
    record = {"event": "subprocess.Popen", "attribution": "package", "program": program, "site": SITE}
    listed = {**DECLARED, "subprocess_targets": [program], "runtime_starts": [f"{program}@{SITE}"]}
    assert runtime.unmatched([record], listed) == [f"{program}@{SITE} (subprocess.Popen)"]
