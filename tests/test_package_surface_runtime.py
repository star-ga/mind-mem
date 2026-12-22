"""The run-time leg of the package surface gate: the audit hook sees what a run executes.

Each cell runs planted code in a child Python process that installs the hook
through the start-up folder, as every child of the test suite does, and reads
the child's audit log. A planted module lives in a folder that the run names
as a package folder (``PACKAGE_ENV``), so its frames are package frames.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface_runtime as runtime  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the planted starts use POSIX programs and calls")
ALLOWED = json.loads((ROOT / "security" / "package-surface.json").read_text(encoding="utf-8"))
SITE = "mind_mem.planted_surface:go"
TRUE = shutil.which("true") or "/bin/true"


def run_planted(tmp_path: Path, code: str, call: str | None = "go", startup: bool = True) -> list[dict]:
    """Run *code* as ``mind_mem/planted_surface.py`` in a child and return its audit records.

    *call* names a function of the planted module, or is a statement to run after it loads.
    """
    module = tmp_path / "pkg" / "mind_mem" / "planted_surface.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(code, encoding="utf-8")
    log = tmp_path / "audit.jsonl"
    script = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('planted_surface', {str(module)!r})\n"
        "planted = importlib.util.module_from_spec(spec)\n"
        "import sys\nsys.modules['planted_surface'] = planted\n"
        "spec.loader.exec_module(planted)\n" + (call if call and "(" in call else f"planted.{call}()" if call else "") + "\n"
    )
    path = [runtime.STARTUP_DIR] if startup else []
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*path, str(ROOT / "src")]), runtime.LOG_ENV: str(log)}
    env[runtime.TESTS_ENV] = os.path.realpath(ROOT / "tests") + os.sep
    env[runtime.PACKAGE_ENV] = os.pathsep.join([str(module.parent), str(ROOT / "src" / "mind_mem")])
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return runtime.read_log(str(log))


#: One planted start for each event of the table, with a harmless program.
EVENT_CELLS = {
    "subprocess.Popen": f"import subprocess\n\n\ndef go():\n    subprocess.run([{TRUE!r}])\n",
    "os.system": f"import os\n\n\ndef go():\n    os.system({TRUE!r})\n",
    "os.posix_spawn": f"import os\n\n\ndef go():\n    os.waitpid(os.posix_spawn({TRUE!r}, ['true'], dict(os.environ)), 0)\n",
    "os.fork": "import os\n\n\ndef go():\n    pid = os.fork()\n    if pid == 0:\n        os._exit(0)\n    os.waitpid(pid, 0)\n",
    "os.exec": (
        f"import os\n\n\ndef go():\n    pid = os.fork()\n    if pid == 0:\n        os.execv({TRUE!r}, ['true'])\n    os.waitpid(pid, 0)\n"
    ),
    "os.forkpty": (
        "import os\n\n\ndef go():\n    pid, fd = os.forkpty()\n    if pid == 0:\n        os._exit(0)\n"
        "    os.waitpid(pid, 0)\n    os.close(fd)\n"
    ),
    "pty.spawn": f"import pty\n\n\ndef go():\n    pty.spawn([{TRUE!r}])\n",
    "ctypes.dlopen": "import ctypes\nimport ctypes.util\n\n\ndef go():\n    ctypes.CDLL(ctypes.util.find_library('c'))\n",
}


def test_every_event_of_the_table_has_a_cell() -> None:
    assert sorted(EVENT_CELLS) == sorted(runtime.EVENTS)


@pytest.mark.parametrize("event", sorted(EVENT_CELLS))
def test_a_planted_start_through_each_event_is_seen_and_is_red(event: str, tmp_path: Path) -> None:
    records = run_planted(tmp_path, EVENT_CELLS[event])
    mine = [r for r in records if r["event"] == event and r["site"] == SITE and r["attribution"] == "package"]
    assert mine, records
    assert runtime.unmatched(mine, ALLOWED), "an undeclared start through this event must fail the gate"


#: The scan's forms, executed: each reaches ``subprocess.run`` by another spelling.
EXECUTED_FORMS = {
    "alias": "import subprocess as _sp\n\n\ndef go():\n    _sp.run([P])\n",
    "annotated_rebinding": "import subprocess\nfrom typing import Any\n\n\ndef go():\n    _m: Any = subprocess\n    _m.run([P])\n",
    "walrus": "import subprocess\n\n\ndef go():\n    (_m := subprocess).run([P])\n",
    "default_parameter": "import subprocess\n\n\ndef go(_m=subprocess):\n    _m.run([P])\n",
    "comprehension": "import subprocess\n\n\ndef go():\n    [_m.run([P]) for _m in [subprocess]]\n",
    "globals_get": "import subprocess\n\n\ndef go():\n    globals().get('subprocess').run([P])\n",
    "sys_modules_pop_and_back": (
        "import subprocess, sys\n\n\ndef go():\n    m = sys.modules.pop('subprocess')\n    sys.modules['subprocess'] = m\n    m.run([P])\n"
    ),
    "dunder_builtins_import": (
        "def go():\n    found = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__\n"
        "    found('subprocess').run([P])\n"
    ),
    "getattribute": "import subprocess\n\n\ndef go():\n    subprocess.__getattribute__('run')([P])\n",
    "computed_getattr": "import importlib\n\n\ndef go():\n    getattr(importlib.import_module('sub' + 'process'), 'r' + 'un')([P])\n",
    "exec_of_text": "def go():\n    exec(\"import subprocess\\nsubprocess.run([P])\", {'P': P})\n",
    "loop_subprocess_exec": (
        "import asyncio\n\n\ndef go():\n    async def main():\n        loop = asyncio.get_running_loop()\n"
        "        transport, _ = await loop.subprocess_exec(asyncio.SubprocessProtocol, P)\n"
        "        await asyncio.sleep(0.2)\n        transport.close()\n\n    asyncio.run(main())\n"
    ),
}


@pytest.mark.parametrize("form", sorted(EXECUTED_FORMS))
def test_an_executed_start_is_seen_however_the_module_is_reached(form: str, tmp_path: Path) -> None:
    code = f"P = {TRUE!r}\n" + EXECUTED_FORMS[form]
    records = run_planted(tmp_path, code)
    assert any(r["program"] == "true" and r["site"].startswith(SITE) for r in records), records


def test_a_start_in_a_nested_function_is_named_as_the_scan_names_it(tmp_path: Path) -> None:
    code = f"import subprocess\n\n\ndef go():\n    def inner():\n        subprocess.run([{TRUE!r}])\n\n    inner()\n"
    records = run_planted(tmp_path, code)
    assert any(r["site"] == "mind_mem.planted_surface:go.inner" for r in records), records
    assert runtime.unmatched(records, {"subprocess_targets": ["dynamic@mind_mem.planted_surface:go.inner"]}) == []


def test_a_start_in_a_cli_child_is_seen(tmp_path: Path) -> None:
    cli = tmp_path / "pkg" / "mind_mem" / "planted_cli.py"
    cli.parent.mkdir(parents=True, exist_ok=True)
    cli.write_text(f"import subprocess\n\n\ndef main():\n    subprocess.run([{TRUE!r}])\n\n\nmain()\n", encoding="utf-8")
    code = f"import subprocess\nimport sys\n\n\ndef go():\n    subprocess.run([sys.executable, {str(cli)!r}], check=True)\n"
    records = run_planted(tmp_path, code)
    assert any(r["program"] == "true" and r["site"] == "mind_mem.planted_cli:main" for r in records), records
    assert len({r["pid"] for r in records}) >= 2


def test_without_the_child_start_up_the_cli_child_is_not_seen(tmp_path: Path) -> None:
    """Positive control for the start-up folder: with it off, the child records nothing."""
    cli = tmp_path / "pkg" / "mind_mem" / "planted_cli.py"
    cli.parent.mkdir(parents=True, exist_ok=True)
    cli.write_text(f"import subprocess\nsubprocess.run([{TRUE!r}])\n", encoding="utf-8")
    code = f"import subprocess\nimport sys\n\n\ndef go():\n    subprocess.run([sys.executable, {str(cli)!r}], check=True)\n"
    assert run_planted(tmp_path, code, startup=False) == []


def test_a_start_from_a_thread_pool_with_no_package_frame_is_unattributed_and_red(tmp_path: Path) -> None:
    code = (
        "import subprocess\nfrom concurrent.futures import ThreadPoolExecutor\n\n\n"
        f"def go():\n    with ThreadPoolExecutor(1) as pool:\n        pool.submit(subprocess.run, [{TRUE!r}]).result()\n"
    )
    records = run_planted(tmp_path, code)
    assert any(r["attribution"] == "unattributed" and r["program"] == "true" for r in records), records
    assert "true@unattributed (subprocess.Popen)" in runtime.unmatched(records, ALLOWED)


def test_a_start_that_no_run_executes_is_not_seen(tmp_path: Path) -> None:
    """The limit of this leg: planted code that is not executed leaves no record (the scan reads it)."""
    assert run_planted(tmp_path, f"import subprocess\n\n\ndef go():\n    subprocess.run([{TRUE!r}])\n", call=None) == []


def test_a_start_that_only_a_test_frame_makes_is_the_tests_own(tmp_path: Path) -> None:
    records = [{"event": "subprocess.Popen", "program": "true", "site": "unattributed", "attribution": "test", "native_by_package": False}]
    assert runtime.unmatched(records, ALLOWED) == []


def test_a_declared_start_is_not_red() -> None:
    record = {"event": "subprocess.Popen", "program": "git", "site": SITE, "attribution": "package", "native_by_package": False}
    assert runtime.unmatched([record], ALLOWED) == []
    site = {"event": "subprocess.Popen", "program": "x", "site": "mind_mem.world_git_probe:_run", "attribution": "package"}
    assert runtime.unmatched([{**site, "native_by_package": False}], ALLOWED) == []


# --- each declared start site: executed here, or a row of the table with its reason ----------

#: Declared sites the test suite executes, with the test that runs each one. A full run of
#: ``tests/`` (without ``tests/integration``) under the hook recorded each of them.
EXECUTED_SITES = {
    "git": "this file, through mind_mem.world_git_probe._run",
    "dynamic@mind_mem.world_git_probe:_run": "this file",
    "dynamic@mind_mem.project_key:_run": "this file",
    "dynamic@mind_mem.apply_engine:check_preconditions": "this file, through mind_mem.apply_engine.check_preconditions",
    "dynamic@mind_mem.append_only:_apply": "tests/test_append_only_audit_log.py (chattr)",
    "dynamic@mind_mem.bench.ab_agent:make_command_agent.run": "tests/test_memory_ab_harness.py",
    "dynamic@mind_mem.bench.repo_task_validation:_hypothesis_flags": "tests/test_repo_task_generation.py",
    "dynamic@mind_mem.bench.repo_task_validation:run_pytest": "tests/test_repo_task_generation.py",
    "dynamic@mind_mem.cron_runner:run_job": "tests/test_cron_runner.py",
    "dynamic@mind_mem.mm_cli:_cmd_tool_run": "tests/test_tool_output.py",
    "native@mind_mem.mind_ffi:MindMemKernel.__init__": "tests/test_mind_ffi.py",
}
#: The ones this file's own cell executes.
CELL_SITES = (
    "git",
    "dynamic@mind_mem.world_git_probe:_run",
    "dynamic@mind_mem.project_key:_run",
    "dynamic@mind_mem.apply_engine:check_preconditions",
)
#: Declared sites the test suite does not execute, with the reason. This table only gets shorter.
NOT_EXECUTED = {
    "dynamic@mind_mem.api.grpc_server:handle_governance": "runs a governance subprocess for a gRPC request; needs a served gRPC call",
    "dynamic@mind_mem.compliance.detectors:load_external_detector": "runs an operator-installed detector program",
    "dynamic@mind_mem.mcp.infra.__init__:__getattr__": "a lazy attribute of the MCP infra package that names a spawn function",
    "dynamic@mind_mem.mcp.tools.arch_mind:_run": "starts the arch-mind binary, which the test environment does not have",
    "dynamic@mind_mem.mm_cli:_cmd_install_model": "starts pip to install a model package",
    "dynamic@mind_mem.self_update:_run_pip_cmd": "starts pip to update the package",
    "dynamic@mind_mem.self_update:_spawn_refresh_worker": "starts the background refresh worker",
    "tail": "mm logs --follow starts tail -f, which does not end by itself",
}


def test_every_declared_start_site_has_a_cell_or_a_reason() -> None:
    assert sorted({*EXECUTED_SITES, *NOT_EXECUTED}) == sorted(ALLOWED["subprocess_targets"])
    assert not set(EXECUTED_SITES) & set(NOT_EXECUTED)


def test_the_executed_declared_sites_are_seen(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    code = (
        "from mind_mem import apply_engine, project_key, world_git_probe\n\n\n"
        f"def go():\n    world_git_probe._run({str(tmp_path)!r}, ['--version'], 10)\n"
        f"    project_key._run({str(tmp_path)!r}, ['--version'])\n"
        f"    apply_engine.check_preconditions({str(tmp_path)!r})\n"
    )
    seen = runtime.sites_seen(run_planted(tmp_path, code))
    assert set(CELL_SITES) <= seen, sorted(seen)
    assert set(CELL_SITES) <= set(EXECUTED_SITES)


# --- the session plugin ----------------------------------------------------------------------


def _session(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    """A pytest session of one planted test, with this repository's configuration and plugin."""
    planted = tmp_path / "pkg" / "mind_mem" / "planted_surface.py"
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text(f"import subprocess\n\n\ndef go():\n    subprocess.run([{TRUE!r}])\n", encoding="utf-8")
    test = tmp_path / "test_planted_session.py"
    test.write_text(
        "import importlib.util\n\n\n"
        f"spec = importlib.util.spec_from_file_location('planted_surface', {str(planted)!r})\n"
        "planted = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(planted)\n\n\n"
        f"def test_planted():\n{body}",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k not in {runtime.LOG_ENV, runtime.TESTS_ENV}}
    env[runtime.PACKAGE_ENV] = os.pathsep.join([str(planted.parent), str(ROOT / "src" / "mind_mem")])
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-c",
        str(ROOT / "pyproject.toml"),
        "--rootdir",
        str(ROOT),
        str(test),
    ]
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=300)


def test_the_session_fails_on_an_undeclared_start_a_test_drives(tmp_path: Path) -> None:
    done = _session(tmp_path, "    planted.go()\n")
    assert done.returncode == 1 and "1 passed" in done.stdout, done.stdout[-1500:]
    assert "start: true@mind_mem.planted_surface:go (subprocess.Popen)" in done.stdout, done.stdout[-1500:]


def test_the_session_fails_on_an_undeclared_start_in_a_child_of_a_test(tmp_path: Path) -> None:
    evil = tmp_path / "evil" / "rv-child-start"
    evil.parent.mkdir()
    shutil.copy(TRUE, evil)
    child = f"import subprocess; subprocess.run([{str(evil)!r}], check=True)"
    done = _session(tmp_path, f"    import subprocess, sys\n    subprocess.run([sys.executable, '-c', {child!r}], check=True)\n")
    assert done.returncode == 1 and "1 passed" in done.stdout, done.stdout[-1500:]
    assert f"start: {os.path.realpath(evil)}@process:-c" in done.stdout, done.stdout[-1500:]


def test_the_session_passes_when_nothing_undeclared_runs(tmp_path: Path) -> None:
    done = _session(tmp_path, "    assert planted.go\n")
    assert done.returncode == 0, done.stdout[-1500:]


def test_the_session_lists_a_tool_a_test_call_registers_on_a_package_server(tmp_path: Path) -> None:
    body = (
        "    import sys, types\n    from fastmcp import FastMCP\n"
        "    module = types.ModuleType('mind_mem.planted_server')\n    module.mcp = FastMCP('planted')\n"
        "    module.mcp.tool(lambda: None, name='rv_session_tool')\n    sys.modules['mind_mem.planted_server'] = module\n"
    )
    done = _session(tmp_path, body)
    assert done.returncode == 1 and "tool: rv_session_tool" in done.stdout, done.stdout[-1500:]


def test_the_document_names_the_event_table_and_the_site_counts() -> None:
    text = " ".join((ROOT / "docs" / "supply-chain-security.md").read_text(encoding="utf-8").split())
    for event in runtime.EVENTS:
        assert f"`{event}`" in text, event
    for path in ("_posixsubprocess.fork_exec", "`spawn`", "`forkserver`"):
        assert path in text, path
    declared = ALLOWED["subprocess_targets"]
    assert f"{len(EXECUTED_SITES)} of the {len(declared)} declared start sites are executed in the test suite" in text


@pytest.mark.parametrize("hooked", [False, True])
def test_the_start_up_file_leaves_the_child_to_import_its_own_modules(hooked: bool, tmp_path: Path) -> None:
    """A child imports a module from its own path as it would without the hook (the hook's imports stay its own)."""
    marker = tmp_path / "planted"
    for name in ("json", "shutil", "sysconfig", "typing"):
        (tmp_path / f"{name}.py").write_text(f"open({str(marker)!r}, 'a').write({name!r} + ' ')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": runtime.STARTUP_DIR}
    env.pop(runtime.LOG_ENV, None)
    if hooked:
        env[runtime.LOG_ENV] = str(tmp_path / "audit.jsonl")
    code = "import json, shutil, sysconfig, typing"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=120)
    assert sorted(marker.read_text(encoding="utf-8").split()) == ["json", "shutil", "sysconfig", "typing"]
