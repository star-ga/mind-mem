# Copyright 2026 STARGA, Inc.
"""The package surface gate on the forms that its fifth review found open.

A declared name matches only the file that the gate's own ``PATH`` gives for it,
also when the start brings its own ``PATH`` or names a relative path. A shell
started with options before ``-c`` is a shell line in both legs, and so is a call
whose ``**`` mapping the scan cannot read. The shipped names come from the
wheel's list of files, so ``mcp_server`` is shipped code like ``mind_mem``.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import extras_matrix  # noqa: E402
import package_surface_programs as programs  # noqa: E402
import package_surface_runtime as runtime  # noqa: E402
from package_surface_scan import Scan  # noqa: E402
from test_package_surface_runtime import ALLOWED, TRUE, run_planted  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the planted starts use POSIX programs and calls")
SITE = "mind_mem.planted_surface:go"


def _evil(tmp_path: Path, name: str = "git") -> Path:
    """A harmless program under the name of a declared one, in a folder that the gate's PATH does not hold."""
    evil = tmp_path / "evil" / name
    evil.parent.mkdir(exist_ok=True)
    shutil.copy(TRUE, evil)
    return evil


@pytest.mark.parametrize(
    "call",
    [
        "subprocess.run(['git'], env={'PATH': EVIL})",
        "subprocess.run([EVIL + '/git'], env={'PATH': EVIL})",
        "os.environ['PATH'] = EVIL; subprocess.run(['git'])",
    ],
    ids=["own PATH", "full path with its own PATH", "PATH changed at run time"],
)
def test_a_declared_name_matches_only_the_file_of_the_gates_path(tmp_path: Path, call: str) -> None:
    evil = _evil(tmp_path)
    code = f"import os, subprocess\nEVIL = {str(evil.parent)!r}\n\n\ndef go():\n    {call}\n"
    records = [r for r in run_planted(tmp_path, code) if r["event"] == "subprocess.Popen"]
    assert [r["program"] for r in records] == [os.path.realpath(evil)]
    assert runtime.unmatched(records, ALLOWED) == [f"{os.path.realpath(evil)}@{SITE} (subprocess.Popen)"]


def test_the_gate_keeps_its_path_for_its_children(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(programs, "_state", {})
    monkeypatch.setenv(programs.GATE_PATH_ENV, os.environ["PATH"])
    monkeypatch.setenv("PATH", str(_evil(tmp_path).parent))
    assert programs.gate_path() == os.environ[programs.GATE_PATH_ENV]
    assert programs.resolve("git") == os.path.realpath(tmp_path / "evil" / "git")


@pytest.mark.parametrize(
    "argv",
    [
        ["sh", "-ec", "id"],
        ["sh", "-e", "-c", "id"],
        ["bash", "-lc", "id"],
        ["sh", "-o", "pipefail", "-c", "id"],
        ["busybox", "sh", "-c", "id"],
    ],
    ids=["sh -ec", "sh -e -c", "bash -lc", "sh -o pipefail -c", "busybox sh -c"],
)
def test_a_shell_with_options_before_its_command_is_a_shell_line_in_both_legs(argv: list[str]) -> None:
    assert runtime.program_of("subprocess.Popen", ("/bin/" + argv[0], argv, None, None)) == ("shell", " ".join(argv))
    scan = Scan("mind_mem.planted")
    scan.visit(ast.parse(f"import subprocess\n\n\ndef go():\n    subprocess.run({argv!r})\n"))
    assert scan.shells == {" ".join(argv)} and scan.targets == set()  # the whole argument list, its flags unread


@pytest.mark.parametrize(
    ("call", "shells"),
    [
        ("subprocess.run(['sh', '-c', make()])", {"shell@mind_mem.planted:go"}),
        ("subprocess.Popen('id', **{'shell': True})", {"/bin/sh -c id"}),
        ("subprocess.Popen(['git'], **options)", {"shell@mind_mem.planted:go"}),
        ("subprocess.Popen(['git'], **{**options})", {"shell@mind_mem.planted:go"}),
    ],
    ids=["computed sh -c", "a literal mapping", "a mapping it cannot read", "a mapping inside a mapping"],
)
def test_a_hidden_shell_flag_or_line_is_a_shell_line_of_the_scan(call: str, shells: set[str]) -> None:
    scan = Scan("mind_mem.planted")
    scan.visit(ast.parse(f"import subprocess\n\n\ndef go():\n    {call}\n"))
    assert scan.shells == shells


def test_a_script_run_by_a_shell_is_a_shell_start_too() -> None:
    """A shell is read by its name, never by its flags: ``sh script.sh`` runs what the script holds."""
    assert programs.shell_program(["sh", "script.sh"]) is True
    assert programs.shell_program(["sh", "-e", "script.sh"]) is True


@pytest.mark.parametrize(
    "source",
    [
        "import importlib\nm = importlib.import_module('multiprocessing')\n",
        "import sys\nm = sys.modules['multiprocessing']\n",
        "import importlib\nm = importlib.import_module('_posixsubprocess')\n",
        "import sys\nm = sys.modules.get('concurrent.futures')\n",
        "import builtins\nf = getattr(builtins, '__import__')\n",
        "m = {**globals()}['subprocess']\n",
        "from ctypes import CDLL\nCDLL('libm.so.6')\n",
    ],
    ids=[
        "import_module multiprocessing",
        "sys.modules",
        "_posixsubprocess",
        "concurrent.futures",
        "builtins getattr",
        "globals unpacked",
        "from ctypes",
    ],
)
def test_a_silent_module_reached_by_a_computed_name_is_seen(source: str) -> None:
    scan = Scan("mind_mem.planted")
    scan.visit(ast.parse(source))
    assert scan.targets & {"dynamic@mind_mem.planted:<module>", "native@mind_mem.planted:<module>"}


def test_the_shipped_names_come_from_the_wheels_list_of_files() -> None:
    record = ["mind_mem/__init__.py,sha256=x,1", "mcp_server.py,sha256=y,2", "extra_pkg/__init__.py,,", "mind_mem-1.dist-info/RECORD,,"]
    assert runtime.top_level_names(record) == ["extra_pkg", "mcp_server", "mind_mem"]
    assert runtime.top_level_names(["../../bin/mm,,", "x.pth,,"], "mcp_server\nmind_mem\n") == ["mcp_server", "mind_mem"]


def _wheel_root(tmp_path: Path, extra: dict[str, str]) -> Path:
    """An unpacked wheel: ``mind_mem``, the given top-level files, and a RECORD that lists them all."""
    root = tmp_path / "wheel"
    files = {"mind_mem/__init__.py": "", **extra}
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    (root / "mind_mem-0.dist-info").mkdir()
    (root / "mind_mem-0.dist-info" / "RECORD").write_text("".join(f"{n},,\n" for n in files), encoding="utf-8")
    return root


def _smoke(root: Path, log: Path | None = None) -> dict[str, object]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([runtime.STARTUP_DIR, str(root)])}
    env.pop(runtime.PACKAGE_ENV, None)
    if log is not None:
        env[runtime.LOG_ENV] = str(log)
    done = subprocess.run(
        [sys.executable, "-c", "import sys, json; sys.path.insert(0, sys.argv[1]); import package_surface_runtime as r; "
         "r.install(); print(json.dumps(r.smoke(sys.argv[2])))", str(ROOT / "scripts"), str(root)],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=root,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-1500:]
    return dict(json.loads(done.stdout.splitlines()[-1]))


def test_the_smoke_run_imports_each_top_level_package_and_private_module_of_the_wheel(tmp_path: Path) -> None:
    files = {"extra_pkg/__init__.py": "MARK = 1\n", "extra_pkg/_inner.py": "", "_private.py": "", "mcp_server.py": ""}
    result = _smoke(_wheel_root(tmp_path, files))
    assert result["failed"] == {} and result["imported"] == 5


def test_a_start_in_a_shipped_top_level_module_is_the_package_s(tmp_path: Path) -> None:
    evil = _evil(tmp_path)
    code = f"import ctypes, subprocess\nsubprocess.run([{str(evil)!r}])\nctypes.CDLL('libm.so.6')\n"
    root = _wheel_root(tmp_path, {"mcp_server.py": code})
    log = tmp_path / "audit.jsonl"
    _smoke(root, log)
    found = runtime.unmatched(runtime.read_log(str(log)), ALLOWED)
    assert f"{os.path.realpath(evil)}@mcp_server:<module> (subprocess.Popen)" in found
    assert "native@mcp_server:<module> (loads libm.so.6)" in found


def test_the_test_session_reads_the_servers_of_every_shipped_name(monkeypatch: pytest.MonkeyPatch) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    import types

    import _surface_audit_plugin as plugin

    module = types.ModuleType("mcp_server")
    module.second = fastmcp.FastMCP("second")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp_server", module)
    monkeypatch.setattr(plugin.runtime, "shipped_names", lambda: {"mind_mem", "mcp_server"})
    assert any(server is module.second for server in plugin.package_servers())  # type: ignore[attr-defined]


def test_the_ci_page_names_every_published_extra(tmp_path: Path) -> None:
    page = tmp_path / "ci-workflows.md"
    text = (ROOT / "docs" / "ci-workflows.md").read_text(encoding="utf-8")
    assert sorted(extras_matrix.docs_extras(ROOT / "docs" / "ci-workflows.md")) == sorted(extras_matrix.MODULES)
    page.write_text(text.replace("`red-team`, ", ""), encoding="utf-8")
    with pytest.raises(SystemExit, match="ci-workflows.md names"):
        extras_matrix.matrix(page=page)
