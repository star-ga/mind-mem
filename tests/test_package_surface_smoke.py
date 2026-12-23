# Copyright 2026 STARGA, Inc.
"""The smoke run of the package surface gate, on a small planted wheel.

The planted wheel has a private module, a subpackage, a top-level module, two
console entry points and one server. The smoke run must import each module,
call each entry point with ``--help`` in a child that has the hook, merge the
tools it lists into the gate's result, and turn red on what it saw and the
allow-list does not hold. ``--write`` keeps the reviewed entries.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402
import package_surface_runtime as runtime  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the planted entry point starts a POSIX program")
TRUE = shutil.which("true") or "/bin/true"
SERVER = "from fastmcp import FastMCP\n\nmcp = FastMCP('rv')\n\n\ndef rv_listed():\n    pass\n\n\nmcp.tool(rv_listed)\n"
#: The scan cannot read this registration; only the run-time list names it.
HIDDEN = "from mind_mem.server import mcp\n\n\ndef rv_hidden():\n    pass\n\n\ngetattr(mcp, 'to' + 'ol')(rv_hidden)\n"
MEMBERS = {
    "mind_mem/__init__.py": "",
    "mind_mem/server.py": SERVER,
    "mind_mem/_private.py": "raise ImportError('rv private module ran')\n",
    "mind_mem/sub/__init__.py": "",
    "mind_mem/sub/deep.py": "raise ImportError('rv subpackage module ran')\n",
    "mind_mem/hidden.py": HIDDEN,
    "mind_mem/cli_a.py": "def main():\n    print('a')\n    return 0\n",
    "mind_mem/cli_b.py": f"import subprocess\n\n\ndef main():\n    subprocess.run([{TRUE!r}])\n    return 3\n",
    "mcp_server.py": "raise ImportError('rv top-level module ran')\n",
}
ENTRY_POINTS = "[console_scripts]\nrv-a = mind_mem.cli_a:main\nrv-b = mind_mem.cli_b:main\n"


def _wheel(tmp_path: Path, members: dict[str, str] = MEMBERS, record: bool = True) -> Path:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    wheel = dist / "mind_mem-0.0.1-py3-none-any.whl"
    info = "mind_mem-0.0.1.dist-info"
    with zipfile.ZipFile(wheel, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
        zf.writestr(f"{info}/METADATA", "Metadata-Version: 2.4\nName: mind-mem\nVersion: 0.0.1\n")
        zf.writestr(f"{info}/entry_points.txt", ENTRY_POINTS)
        if record:  # a built wheel lists its files, and the smoke run imports what the list names
            listed = [*members, f"{info}/METADATA", f"{info}/entry_points.txt", f"{info}/RECORD"]
            zf.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in listed))
    with tarfile.open(dist / "mind_mem-0.0.1.tar.gz", "w:gz") as tar:
        data = b'[build-system]\nrequires = ["setuptools"]\n'
        info = tarfile.TarInfo("mind_mem-0.0.1/pyproject.toml")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return wheel


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return ps.smoke_run(_wheel(tmp_path_factory.mktemp("smoke")))


def test_private_modules_subpackages_and_top_level_modules_are_imported(smoke: dict) -> None:
    assert set(smoke["failed"]) == {"mind_mem._private", "mind_mem.sub.deep", "mcp_server"}, smoke["failed"]


def test_every_entry_point_is_called_with_help(smoke: dict) -> None:
    assert [f.split(":")[0] for f in smoke["help_failures"]] == ["rv-b"], smoke["help_failures"]


def test_the_runtime_list_names_the_tool_the_scan_cannot_read(smoke: dict) -> None:
    assert smoke["tools"] == ["rv_hidden", "rv_listed"] and smoke["control_seen"]


def _declared(smoke: dict) -> dict:
    return {
        "mcp_tools": smoke["tools"],
        "not_imported": [f"{name}: planted" for name in smoke["failed"]],
        "subprocess_targets": ["true"],
    }


def test_the_planted_wheel_is_green_when_the_list_holds_what_the_run_saw(smoke: dict) -> None:
    diff = ps.runtime_diff(smoke, _declared(smoke))
    assert set(diff) == {"entry_points_help"}, diff  # an entry point whose --help fails is always red


def test_a_start_made_inside_an_entry_point_child_is_red(smoke: dict) -> None:
    declared = {**_declared(smoke), "subprocess_targets": []}
    assert "true@mind_mem.cli_b:main" in " ".join(ps.runtime_diff(smoke, declared)["runtime_starts"]["undeclared"])


def test_a_declared_tool_that_no_server_holds_is_red(smoke: dict) -> None:
    declared = {**_declared(smoke), "mcp_tools": [*smoke["tools"], "rv_gone"]}
    assert ps.runtime_diff(smoke, declared)["runtime_mcp_tools"] == {"added": [], "removed": ["rv_gone"]}


def test_a_not_imported_row_that_now_imports_is_red(smoke: dict) -> None:
    declared = {**_declared(smoke), "not_imported": [*_declared(smoke)["not_imported"], "mind_mem.server: stale"]}
    assert ps.runtime_diff(smoke, declared)["not_imported"]["removed"] == ["mind_mem.server"]


def test_write_merges_the_runtime_tools_and_keeps_the_reviewed_entries(tmp_path: Path) -> None:
    _wheel(tmp_path)
    allow = tmp_path / "allow.json"
    reviewed = {"runtime_starts": ["true@process:pip"], "not_imported": ["mind_mem._private: planted"]}
    allow.write_text(json.dumps(reviewed), encoding="utf-8")
    assert ps.main(["--write", "--runtime", "--dist", str(tmp_path / "dist"), "--allow-list", str(allow)]) == 0
    written = json.loads(allow.read_text(encoding="utf-8"))
    assert {k: written[k] for k in reviewed} == reviewed
    assert "rv_hidden" in written["mcp_tools"], written["mcp_tools"]


@pytest.mark.parametrize("start_up", [True, False])
def test_the_smoke_run_needs_the_hook_that_the_start_up_file_installs(start_up: bool, tmp_path: Path) -> None:
    """The smoke run never installs the hook itself: without the start-up file it stops and judges nothing."""
    (tmp_path / "mind_mem").mkdir()
    (tmp_path / "mind_mem" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "mind_mem-0.dist-info").mkdir()
    (tmp_path / "mind_mem-0.dist-info" / "RECORD").write_text("mind_mem/__init__.py,,\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in (runtime.PACKAGE_ENV, runtime.CONTROL_ENV)}
    env[runtime.LOG_ENV] = str(tmp_path / "audit.jsonl")
    env["PYTHONPATH"] = os.pathsep.join([runtime.STARTUP_DIR, str(tmp_path)] if start_up else [str(tmp_path)])
    done = subprocess.run(
        [sys.executable, "-c", runtime.SMOKE, runtime.__file__, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if start_up:
        assert done.returncode == 0 and json.loads(done.stdout)["failed"] == {}, done.stderr
    else:
        assert done.returncode != 0 and "the audit hook is not installed" in done.stderr, done.stdout
        assert not (tmp_path / "audit.jsonl").exists() or not (tmp_path / "audit.jsonl").read_text(encoding="utf-8")


def test_a_wheel_with_no_list_of_files_is_a_smoke_error(tmp_path: Path) -> None:
    result = ps.smoke_run(_wheel(tmp_path, record=False))
    assert "the wheel has no RECORD" in result["error"]
