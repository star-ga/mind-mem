# Copyright 2026 STARGA, Inc.
"""One cell for each rule of the package surface gate that a planted fault left green.

Each row names the rule and checks it at its smallest place: the scan's tables,
the run-time hook's attribution, the extras matrix and its workflow, and the
child start-up file. A row fails when its rule is taken out.
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import extras_matrix  # noqa: E402
import package_surface as ps  # noqa: E402
import package_surface_runtime as runtime  # noqa: E402
from package_surface_scan import Scan  # noqa: E402

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="the planted starts use POSIX programs")


def _scan(source: str) -> Scan:
    scan = Scan("mind_mem.planted")
    scan.visit(ast.parse(source))
    return scan


#: A star import from each module of the table is red.
STAR_ROWS = ["concurrent.futures.process", "builtins", "ctypes", "importlib", "subprocess", "multiprocessing"]


@pytest.mark.parametrize("module", STAR_ROWS)
def test_a_star_import_from_a_module_of_the_table_is_red(module: str) -> None:
    assert _scan(f"from {module} import *\n").stars == {"star@mind_mem.planted:<module>"}


#: Each call that runs a shell line, with its line.
SHELL_ROWS = ["os.popen", "os.system", "subprocess.getoutput", "subprocess.getstatusoutput"]


@pytest.mark.parametrize("call", SHELL_ROWS)
def test_each_shell_call_is_a_shell_line(call: str) -> None:
    module = call.rsplit(".", 1)[0]
    assert _scan(f"import {module}\n{call}('id')\n").shells == {"/bin/sh -c id"}


@pytest.mark.parametrize(
    "source",
    [
        "from concurrent import futures\nworker = futures.process._process_worker\n",
        "import concurrent\nerror = concurrent.futures.process.BrokenProcessPool\n",
    ],
    ids=["through the futures package", "through the concurrent package"],
)
def test_a_name_under_the_process_pool_module_is_the_process_pool(source: str) -> None:
    assert "process@mind_mem.planted:<module>" in _scan(source).targets


# -- the extras matrix ------------------------------------------------------------------------------------------------


def _pyproject(tmp_path: Path, extras: dict[str, list[str]]) -> Path:
    body = "".join(f"{name} = {specs!r}\n" for name, specs in extras.items()).replace("'", '"')
    path = tmp_path / "pyproject.toml"
    path.write_text(f'[project]\nname = "x"\n[project.optional-dependencies]\n{body}', encoding="utf-8")
    return path


def _page(tmp_path: Path, extras: list[str]) -> Path:
    page = tmp_path / "ci.md"
    page.write_text("| extras install | " + ", ".join(f"`{e}`" for e in extras) + " |\n", encoding="utf-8")
    return page


def _published() -> dict[str, list[str]]:
    return {extra: [distribution] for extra, (distribution, _module) in extras_matrix.MODULES.items()}


def test_a_row_of_an_extra_that_is_no_longer_published_is_red(tmp_path: Path) -> None:
    extras = _published()
    gone = sorted(extras)[0]
    del extras[gone]
    with pytest.raises(SystemExit, match=f"row '{gone}' names an extra that is not published"):
        extras_matrix.matrix(_pyproject(tmp_path, extras), _page(tmp_path, sorted(extras)))


def test_an_extra_that_does_not_require_the_distribution_of_its_row_is_red(tmp_path: Path) -> None:
    extras = _published()
    extra = sorted(extras)[0]
    extras[extra] = ["some-other-distribution"]
    with pytest.raises(SystemExit, match=f"extra '{extra}' does not require"):
        extras_matrix.matrix(_pyproject(tmp_path, extras), _page(tmp_path, sorted(extras)))


def _step(name: str) -> str:
    text = (ROOT / ".github" / "workflows" / "extras-install.yml").read_text(encoding="utf-8")
    start = text.index(f"- name: {name}")
    end = text.find("- name:", start + 1)
    return text[start : end if end > 0 else None]


def test_the_extras_workflow_installs_torch_from_its_cpu_index_for_a_torch_row() -> None:
    step = _step("Install torch from its CPU index")
    assert "if: matrix.torch" in step and "--index-url https://download.pytorch.org/whl/cpu" in step


def test_the_extras_workflow_imports_the_module_that_the_row_brings() -> None:
    step = _step("Import the module the extra brings")
    assert "MODULE: ${{ matrix.module }}" in step and "importlib.import_module(sys.argv[1])" in step and '"$MODULE"' in step


# -- the run-time hook --------------------------------------------------------------------------------------------------


def test_a_file_reached_through_a_link_belongs_to_its_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "real" / "mind_mem"
    package.mkdir(parents=True)
    (package / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    monkeypatch.setattr(runtime, "_state", {"package": (str(package) + os.sep,), "names": {str(package) + os.sep: "mind_mem"}})
    assert runtime._package_root(str(tmp_path / "link" / "mind_mem" / "a.py")) == str(package) + os.sep


def test_a_file_in_site_packages_is_not_the_standard_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib = os.path.realpath(tmp_path / "lib" / "python3") + os.sep
    monkeypatch.setattr(runtime, "_STDLIB", (lib,))
    monkeypatch.setattr(runtime, "_SITE_DIRS", (os.path.join(lib, "site-packages") + os.sep,))  # inside the library, as on most systems
    assert not runtime._is_stdlib(os.path.join(lib, "site-packages", "some_dist", "x.py"))
    assert runtime._is_stdlib(os.path.join(lib, "json", "__init__.py"))


@POSIX
def test_a_start_is_named_by_the_innermost_package_frame(tmp_path: Path) -> None:
    from test_package_surface_runtime import TRUE, run_planted

    code = f"import subprocess\n\n\ndef helper():\n    subprocess.run([{TRUE!r}])\n\n\ndef go():\n    helper()\n"
    sites = {r["site"] for r in run_planted(tmp_path, code) if r["event"] == "subprocess.Popen"}
    assert sites == {"mind_mem.planted_surface:helper"}


def test_a_loaded_module_of_any_shipped_name_marks_the_process_as_the_package_s(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    monkeypatch.setattr(runtime, "_state", {"package": ("/nowhere/",), "names": {"/nowhere/": "mind_mem", "/nowhere.py": "mcp_server"}})
    held = sys.modules
    try:  # only these two modules, for the one call: the package folder is never loaded
        sys.modules = {"os": os, "mcp_server": types.ModuleType("mcp_server")}  # type: ignore[misc]
        loaded = runtime._shipped_loaded()
    finally:
        sys.modules = held  # type: ignore[misc]
    assert loaded


#: (executable, argv) of a start and whether it is a shell line: the program run is the executable.
PROGRAM_ROWS = [
    ("/bin/bash", ["bash", "-c", "id"], True),
    ("/bin/dash", ["dash", "-c", "id"], True),
    ("/bin/zsh", ["zsh", "-c", "id"], True),
    ("/bin/true", ["sh", "-c", "id"], False),
    ("/bin/sh", ["anything", "-c", "id"], True),
]


@pytest.mark.parametrize(("executable", "argv", "shell"), PROGRAM_ROWS, ids=[" ".join(r[1]) + f" as {r[0]}" for r in PROGRAM_ROWS])
def test_a_start_is_judged_by_the_program_that_it_runs(executable: str, argv: list[str], shell: bool) -> None:
    program, line = runtime.program_of("subprocess.Popen", (executable, argv, None, None))
    assert (program == "shell" and line == " ".join(argv)) is shell  # a shell by its name: its whole argument list


def _record(**fields: object) -> dict[str, object]:
    return {"attribution": "process", "program": "/usr/bin/git", "site": "process:pytest", "event": "subprocess.Popen", **fields}


def test_a_start_of_the_process_is_matched_only_by_its_own_entry() -> None:
    allowed = {"subprocess_targets": ["/usr/bin/git"], "runtime_starts": []}
    assert runtime.unmatched([_record()], allowed) == ["/usr/bin/git@process:pytest (subprocess.Popen)"]
    assert runtime.unmatched([_record()], {**allowed, "runtime_starts": ["/usr/bin/git@process:pytest"]}) == []


CONTROL_ROWS = [
    ({"control": "t", "event": "subprocess.Popen", "program": "sys.executable"}, True),
    ({"control": "t", "event": "os.system", "program": "sys.executable"}, False),
    ({"control": "t", "event": "subprocess.Popen", "program": "/bin/true"}, False),
    ({"control": "u", "event": "subprocess.Popen", "program": "sys.executable"}, False),
]


@pytest.mark.parametrize(("record", "seen"), CONTROL_ROWS, ids=["the control start", "another event", "another program", "another token"])
def test_only_the_control_start_itself_shows_the_hook_ran(record: dict[str, str], seen: bool) -> None:
    assert runtime.control_seen([record], "t") is seen


def test_the_run_time_diff_is_red_when_the_smoke_run_failed() -> None:
    result = {"error": "the child stopped", "control_seen": True, "tools": [], "records": [], "failed": {}, "help_failures": []}
    assert ps.runtime_diff(result, {"mcp_tools": []}) == {"smoke": {"error": "the child stopped"}}


# -- the child start-up file -------------------------------------------------------------------------------------------


def _child(tmp_path: Path, code: str, path: list[str]) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([runtime.STARTUP_DIR, *path]), runtime.LOG_ENV: str(tmp_path / "audit.jsonl")}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr[-1500:]
    return done.stdout.strip()


def test_the_start_up_file_leaves_no_module_of_its_own_imports_behind(tmp_path: Path) -> None:
    held = _child(tmp_path, "import sys; print(sorted(n for n in ('json', 'shutil', 'zipfile', 'tomllib') if n in sys.modules))", [])
    assert held == "[]"


def test_the_start_up_file_runs_the_sitecustomize_that_it_shadows(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import builtins\nbuiltins.SHADOWED_RAN = True\n", encoding="utf-8")
    assert _child(tmp_path, "import builtins; print(getattr(builtins, 'SHADOWED_RAN', False))", [str(other)]) == "True"


# -- the wheel scan ----------------------------------------------------------------------------------------------------


def _artifacts(tmp_path: Path, members: dict[str, str]) -> tuple[Path, Path]:
    wheel, sdist = tmp_path / "mind_mem-0-py3-none-any.whl", tmp_path / "mind_mem-0.tar.gz"
    files = {"mind_mem/__init__.py": "", "mind_mem-0.dist-info/METADATA": "Name: mind-mem\n", **members}
    with zipfile.ZipFile(wheel, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    with tarfile.open(sdist, "w:gz") as tar:
        data = b'[build-system]\nrequires = []\n[project]\nname = "mind-mem"\n'
        info = tarfile.TarInfo("mind_mem-0/pyproject.toml")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return wheel, sdist


DATA_ROWS: list[tuple[str, Callable[[dict], object], object]] = [
    ("mind_mem-0.data/purelib/extra.py", lambda found: found["subprocess_targets"], ["git"]),
    ("mind_mem-0.data/scripts/tool.py", lambda found: found["install_hooks"]["wheel_data_scripts"], ["mind_mem-0.data/scripts/tool.py"]),
]


@pytest.mark.parametrize(("member", "read", "expected"), DATA_ROWS, ids=["purelib code", "data script"])
def test_the_scan_reads_the_code_of_the_wheels_data_folder(
    tmp_path: Path, member: str, read: Callable[[dict], object], expected: object
) -> None:
    found = ps.surface(*_artifacts(tmp_path, {member: "import subprocess\nsubprocess.run(['git'])\n"}))
    assert read(found) == expected
