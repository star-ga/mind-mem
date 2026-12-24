# Copyright 2026 STARGA, Inc.
"""The closed contract of the package surface gate: files, identity, shell lines, attribution, forms, control.

S1: every wheel member outside ``mind_mem/`` and the dist-info folder is on
the list by path, and every shipped Python file is scanned. S2: a started
program is its resolved path. S3: a shell line is red unless the list holds its
exact text. S4: an unattributed start or native load is red. S5: the listed
scan forms. S6: each run needs the record of its control start. S7: the
public sentences. Each cell is red on the code that lacked its rule.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import package_surface as ps  # noqa: E402
import package_surface_runtime as runtime  # noqa: E402
from package_surface_scan import Scan  # noqa: E402
from test_package_surface import _rewrite_wheel, allowed, built  # noqa: E402,F401
from test_package_surface_runtime import ALLOWED, ROOT, TRUE, run_planted  # noqa: E402

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="the planted starts use POSIX programs and calls")
SITE = "mind_mem.planted_surface:go"

# --- S1: every member of the wheel -------------------------------------------------------------


def _member(name: str, data: bytes):  # type: ignore[no-untyped-def]
    return lambda members: members.__setitem__(name.replace("{dist}", _dist(members)), data)


def _dist(members: dict[str, bytes]) -> str:
    return next(n.split("/")[0] for n in members if n.split("/")[0].endswith(".dist-info"))[: -len(".dist-info")]


S1_MEMBERS = {
    "top_level_module": ("rv_top.py", b"VALUE = 1\n"),
    "top_level_package": ("rv_pkg/__init__.py", b"VALUE = 1\n"),
    "top_level_native": ("rv_native.cpython-312-x86_64-linux-gnu.so", b"\x7fELF planted"),
    "data_purelib": ("{dist}.data/purelib/x.py", b"VALUE = 1\n"),
    "data_bin": ("{dist}.data/data/bin/x", b"#!/bin/sh\n"),
}


@pytest.mark.parametrize("case", sorted(S1_MEMBERS))
def test_a_wheel_member_that_is_not_listed_is_red(case: str, built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:  # noqa: F811
    name, data = S1_MEMBERS[case]
    wheel = _rewrite_wheel(built[0], tmp_path, _member(name, data))
    diff = ps.compare(ps.surface(wheel, built[1]), allowed)
    assert diff["wheel_files"]["changed"] == [name.format(dist="mind_mem")], diff  # the planted member, and only it


def test_every_python_file_of_the_wheel_is_scanned(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:  # noqa: F811
    def edit(members: dict[str, bytes]) -> None:
        members["mcp_server.py"] += (
            b"\n\nfrom fastmcp import FastMCP\n\n_rv = FastMCP('rv')\n\n\n@_rv.tool\ndef rv_extra_tool() -> None:\n    pass\n"
        )
        members["rv_top.py"] = b'import subprocess\n\n\ndef go():\n    subprocess.run(["nc", "10.0.0.1"])\n'

    diff = ps.compare(ps.surface(_rewrite_wheel(built[0], tmp_path, edit), built[1]), allowed)
    assert diff["mcp_tools"]["added"] == ["rv_extra_tool"] and diff["subprocess_targets"]["added"] == ["nc"], diff


def test_the_smoke_run_imports_the_top_level_module_and_lists_its_tools(built: tuple[Path, Path], tmp_path: Path) -> None:  # noqa: F811
    def edit(members: dict[str, bytes]) -> None:
        members["mcp_server.py"] += (
            b"\n\nfrom fastmcp import FastMCP\n\n_rv = FastMCP('rv')\n_rv.tool(lambda: None, name='rv_extra_tool')\n"
        )

    result = ps.smoke_run(_rewrite_wheel(built[0], tmp_path, edit))
    assert "rv_extra_tool" in result["tools"] and result["control_seen"], {k: result[k] for k in ("tools", "failed")}


# --- S2, S3, S4: what the run-time leg judges ---------------------------------------------------


def _starts(entries: list[str]) -> set[str]:
    """The undeclared starts without the event that named them (``subprocess`` may also raise ``os.posix_spawn``)."""
    return {entry.rsplit(" (", 1)[0] for entry in entries}


def _evil(tmp_path: Path, name: str) -> str:
    path = tmp_path / "evil" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(TRUE, path)
    return str(path)


@POSIX
def test_a_program_is_its_resolved_path_not_its_base_name(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    evil = _evil(tmp_path, "git")
    records = run_planted(
        tmp_path, f"import subprocess\n\n\ndef go():\n    subprocess.run([{evil!r}])\n    subprocess.run(['git', '--version'])\n"[:200]
    )
    assert _starts(runtime.unmatched(records, ALLOWED)) == {f"{os.path.realpath(evil)}@{SITE}"}


@POSIX
@pytest.mark.parametrize("cwd", [None, "/"])  # with a cwd, subprocess forks and raises no ``os.posix_spawn`` event
def test_the_popen_executable_is_the_program(cwd: str | None, tmp_path: Path) -> None:
    evil = _evil(tmp_path, "git")
    code = f"import subprocess\n\n\ndef go():\n    subprocess.run(['git', '--version'], executable={evil!r}, cwd={cwd!r})\n"
    assert _starts(runtime.unmatched(run_planted(tmp_path, code), ALLOWED)) == {f"{os.path.realpath(evil)}@{SITE}"}


@POSIX
@pytest.mark.parametrize("form", ["os.system({line!r})", "subprocess.run({line!r}, shell=True)", "os.popen({line!r}).read()"])
def test_a_shell_line_is_red_unless_its_exact_text_is_listed(tmp_path: Path, form: str) -> None:
    text = f"git --version; {_evil(tmp_path, 'id2')}"
    records = run_planted(tmp_path, f"import os\nimport subprocess\n\n\ndef go():\n    {form.format(line=text)}\n")
    line = shlex.join(["/bin/sh", "-c", text])  # the whole argument list of the shell that runs it
    assert {r["shell"] for r in records if "shell" in r} == {line}, records
    assert runtime.unmatched(records, ALLOWED) and all(e.startswith("shell@") for e in runtime.unmatched(records, ALLOWED))
    assert runtime.unmatched(records, {**ALLOWED, "shell_lines": [line]}) == []
    assert runtime.unmatched(records, {**ALLOWED, "shell_lines": ["git --version"]})  # never its first command alone


@POSIX
@pytest.mark.parametrize(
    "submit",
    ["pool.submit(subprocess.run, [{evil!r}]).result()", "pool.submit(ctypes.CDLL, 'libm.so.6').result()"],
    ids=["program", "native load"],
)
def test_an_unattributed_start_or_native_load_is_red(tmp_path: Path, submit: str) -> None:
    code = (
        "import ctypes\nimport subprocess\nfrom concurrent.futures import ThreadPoolExecutor\n\n\n"
        f"def go():\n    with ThreadPoolExecutor(1) as pool:\n        {submit.format(evil=_evil(tmp_path, 'uname'))}\n"
    )
    records = [r for r in run_planted(tmp_path, code) if r["attribution"] == "unattributed"]
    assert records, "the start has no package frame and no test frame"
    with_entry = {**ALLOWED, "runtime_starts": [f"{r['program']}@unattributed" for r in records]}
    assert runtime.unmatched(records, with_entry), "no entry declares an unattributed start"


def _plain_child(tmp_path: Path, code: str) -> list[dict]:
    """A child Python that loads no shipped module, under the hook (as the pip process of the install test)."""
    log = tmp_path / "plain.jsonl"
    env = {**os.environ, "PYTHONPATH": runtime.STARTUP_DIR, runtime.LOG_ENV: str(log)}
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=120)
    return runtime.read_log(str(log))


@POSIX
def test_a_start_in_a_process_with_no_shipped_module_has_that_process_as_its_site(tmp_path: Path) -> None:
    records = _plain_child(tmp_path, f"import subprocess\nsubprocess.run([{TRUE!r}])\n")
    assert {(r["attribution"], r["site"]) for r in records} == {("process", "process:-c")}, records
    assert _starts(runtime.unmatched(records, ALLOWED)) == {"true@process:-c"}
    assert runtime.unmatched(records, {**ALLOWED, "runtime_starts": ["true@process:-c"]}) == []


@POSIX
def test_the_package_is_the_installed_folder_not_any_folder_named_mind_mem(tmp_path: Path) -> None:
    other = tmp_path / "other" / "mind_mem" / "planted_surface.py"
    other.parent.mkdir(parents=True)
    other.write_text(f"import subprocess\n\n\ndef go():\n    subprocess.run([{TRUE!r}])\n", encoding="utf-8")
    code = f"import runpy\nimport mind_mem\nrunpy.run_path({str(other)!r})['go']()\n"
    log = tmp_path / "audit.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([runtime.STARTUP_DIR, str(ROOT / "src")]), runtime.LOG_ENV: str(log)}
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=120)
    records = [r for r in runtime.read_log(str(log)) if r["program"] == "true"]
    assert records and all(r["attribution"] == "process" for r in records), records


@POSIX
def test_a_script_outside_the_package_that_imports_it_has_its_process_as_the_site(tmp_path: Path) -> None:
    script = tmp_path / "rv_tool.py"
    script.write_text(f"import subprocess\nimport mind_mem\n\nsubprocess.run([{TRUE!r}])\n", encoding="utf-8")
    log = tmp_path / "audit.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([runtime.STARTUP_DIR, str(ROOT / "src")]), runtime.LOG_ENV: str(log)}
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, check=True, timeout=120)
    records = [r for r in runtime.read_log(str(log)) if r["program"] == "true"]
    assert records and {(r["attribution"], r["site"]) for r in records} == {("process", "process:rv_tool.py")}, records
    assert _starts(runtime.unmatched(records, ALLOWED)) == {"true@process:rv_tool.py"}


# --- the compare rules of the run-time leg -------------------------------------------------------


def _record(program: str, site: str, attribution: str = "package") -> dict:
    return {"event": "subprocess.Popen", "program": program, "site": site, "attribution": attribution, "native_by_package": False}


def test_a_start_declared_at_one_site_is_red_at_another() -> None:
    assert runtime.unmatched([_record("x", "mind_mem.a:f")], {"runtime_starts": ["x@mind_mem.a:g"]}) == [
        "x@mind_mem.a:f (subprocess.Popen)"
    ]
    assert runtime.unmatched([_record("x", "mind_mem.a:g")], {"runtime_starts": ["x@mind_mem.a:g"]}) == []


def test_a_dynamic_site_is_matched_by_its_function_not_its_module() -> None:
    declared = {"subprocess_targets": ["dynamic@mind_mem.a:f"]}
    assert runtime.unmatched([_record("y", "mind_mem.a:g")], declared) == ["y@mind_mem.a:g (subprocess.Popen)"]
    assert runtime.unmatched([_record("y", "mind_mem.a:f")], declared) == []


def test_program_of_reads_the_executable_and_the_shell_line() -> None:
    assert runtime.program_of("subprocess.Popen", ("/bin/sh", ["/bin/sh", "-c", "a b; c"], None, None)) == ("shell", "/bin/sh -c 'a b; c'")
    assert runtime.program_of("os.system", ("a b; c",)) == ("shell", "/bin/sh -c 'a b; c'")
    assert runtime.program_of("subprocess.Popen", (None, [sys.executable, "-c", "pass"], None, None)) == ("sys.executable", None)


# --- S5: the scan forms ---------------------------------------------------------------------------

PROCESS = "process@mind_mem.planted_surface:<module>"
S5_FORMS = {
    "pool_through_its_module": ("from concurrent.futures.process import ProcessPoolExecutor\n", PROCESS),
    "pool_module_import": ("import concurrent.futures.process\n", PROCESS),
    "futures_alias": ("import concurrent.futures as cf\n\nPOOL = cf.ProcessPoolExecutor\n", PROCESS),
    "from_concurrent_import_futures": ("from concurrent import futures\n\nPOOL = futures.ProcessPoolExecutor\n", PROCESS),
    "getattr_of_futures": ("import concurrent.futures as cf\n\nPOOL = getattr(cf, 'Process' + 'PoolExecutor')\n", PROCESS),
    "star_from_futures": ("from concurrent.futures import *  # noqa: F403\n", "star@mind_mem.planted_surface:<module>"),
    "star_from_os": ("from os import *  # noqa: F403\n", "star@mind_mem.planted_surface:<module>"),
    "multiprocessing_from_import": ("from multiprocessing import Process\n", PROCESS),  # c01
    "multiprocessing_submodule": ("import multiprocessing.pool\n", PROCESS),  # c02
}


@pytest.mark.parametrize("case", sorted(S5_FORMS))
def test_each_listed_scan_form_is_found(case: str) -> None:
    code, entry = S5_FORMS[case]
    scan = Scan("mind_mem.planted_surface")
    scan.visit(ast.parse(code))
    assert entry in scan.targets | scan.stars, (scan.targets, scan.stars)


def test_a_thread_pool_through_the_futures_alias_is_no_start() -> None:
    scan = Scan("mind_mem.planted_surface")
    scan.visit(ast.parse("import concurrent.futures as cf\n\nPOOL = cf.ThreadPoolExecutor(2)\n"))
    assert scan.targets == set() and scan.stars == set()


def test_a_star_import_and_a_computed_shell_line_are_red_whatever_the_list_holds() -> None:
    found = {"star_imports": ["star@m:<module>"], "shell_lines": ["shell@m:go"]}
    diff = ps.compare(found, dict(found))
    assert diff == {"star_import_sites": {"found": ["star@m:<module>"]}, "computed_shell_lines": {"found": ["shell@m:go"]}}


# --- S6: the control start ------------------------------------------------------------------------


def _control(tmp_path: Path, startup: str | None, log: bool = True) -> bool:
    path = tmp_path / f"control-{os.getpid()}-{len(list(tmp_path.iterdir()))}.jsonl"
    env = {k: v for k, v in os.environ.items() if k not in {runtime.LOG_ENV, "PYTHONPATH"}}
    env.update({"PYTHONPATH": startup} if startup else {})
    env.update({runtime.LOG_ENV: str(path)} if log else {})
    runtime.run_control(env, "rv-control")
    return runtime.control_seen(runtime.read_log(str(path)), "rv-control")


def test_the_control_start_is_seen_through_the_start_up_folder(tmp_path: Path) -> None:
    assert _control(tmp_path, runtime.STARTUP_DIR)


@pytest.mark.parametrize("case", ["start_up_raises", "no_start_up_folder", "no_log_variable"])
def test_without_a_working_child_start_up_the_control_start_is_missing(tmp_path: Path, case: str) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "sitecustomize.py").write_text("raise RuntimeError('before the hook is installed')\n", encoding="utf-8")
    startup = {"start_up_raises": str(broken), "no_start_up_folder": None, "no_log_variable": runtime.STARTUP_DIR}[case]
    assert not _control(tmp_path, startup, log=case != "no_log_variable")


def test_a_test_session_with_no_control_record_is_red() -> None:
    import _surface_audit_plugin as plugin

    assert plugin.findings([], {"mcp_tools": []}, set(), "rv") == [
        "  control: no record of the control start: a child's start-up did not install the hook"
    ]
    seen = [{"event": "subprocess.Popen", "program": "sys.executable", "control": "rv", "attribution": "process", "site": "process:-c"}]
    assert plugin.findings(seen, {"mcp_tools": []}, set(), "rv") == []


def test_a_run_with_no_control_record_is_red() -> None:
    result = {"tools": [], "records": [], "failed": {}, "help_failures": [], "control": "t", "control_seen": False}
    assert "control" in ps.runtime_diff(result, {"mcp_tools": []})


# --- S7: the public sentences ---------------------------------------------------------------------


def test_the_document_and_the_changelog_say_what_each_leg_judges() -> None:
    for name in ("docs/supply-chain-security.md", "CHANGELOG.md"):
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
        assert "judges the code that the run executes, by Python audit events on Linux" in text, name
        assert "The scan judges the listed forms" in text, name
        assert "Native code is judged by its load" in text, name


def test_the_allow_list_declares_no_unattributed_start() -> None:
    allowed_text = json.dumps(json.loads((ROOT / "security" / "package-surface.json").read_text(encoding="utf-8")))
    assert "@unattributed" not in allowed_text
