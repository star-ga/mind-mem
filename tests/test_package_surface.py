"""Package surface gate: the built wheel and sdist match the allow-list.

One wheel and one sdist are built offline from this checkout. Each check class
then gets a planted change in a copy of those files, which must turn the gate
red; the unchanged files must keep it green.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402
import release_checksums as rc  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return ps.build(tmp_path_factory.mktemp("package-surface"))


@pytest.fixture(scope="module")
def allowed() -> dict:
    return json.loads(ps.ALLOW_LIST.read_text(encoding="utf-8"))


def _rewrite_wheel(src: Path, dest: Path, edit: Callable[[dict[str, bytes]], None]) -> Path:
    members = ps.wheel_members(src)
    edit(members)
    out = dest / src.name
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return out


def _rewrite_sdist(src: Path, dest: Path, name: str, data: bytes) -> Path:
    out = dest / src.name
    with tarfile.open(src) as tin, tarfile.open(out, "w:gz") as tout:
        top = tin.getmembers()[0].name.split("/")[0]
        for member in tin.getmembers():
            handle = tin.extractfile(member) if member.isfile() else None
            if member.name == f"{top}/{name}":
                continue
            tout.addfile(member, handle)
        info = tarfile.TarInfo(f"{top}/{name}")
        info.size = len(data)
        tout.addfile(info, io.BytesIO(data))
    return out


def _module(code: str) -> Callable[[dict[str, bytes]], None]:
    def edit(members: dict[str, bytes]) -> None:
        members["mind_mem/planted_surface.py"] = code.encode("utf-8")

    return edit


def test_the_current_build_matches_the_allow_list(built: tuple[Path, Path], allowed: dict) -> None:
    assert ps.compare(ps.surface(*built), allowed) == {}


def test_the_check_runs_through_the_command_line(built: tuple[Path, Path], tmp_path: Path) -> None:
    for path in built:
        shutil.copy(path, tmp_path / path.name)
    assert ps.main(["--check", "--dist", str(tmp_path)]) == 0


def _dist_info(members: dict[str, bytes]) -> str:
    return next(n.split("/")[0] for n in members if n.split("/")[0].endswith(".dist-info"))


def _add_entry_point(members: dict[str, bytes]) -> None:
    key = f"{_dist_info(members)}/entry_points.txt"
    members[key] += b"planted-script = mind_mem.planted:main\n"


def _add_dependency(members: dict[str, bytes]) -> None:
    key = f"{_dist_info(members)}/METADATA"
    members[key] = members[key].replace(b"Requires-Dist:", b"Requires-Dist: planted-package>=1\nRequires-Dist:", 1)


def _add_pth(members: dict[str, bytes]) -> None:
    members["planted.pth"] = b"import os\n"


def _change_vendored(members: dict[str, bytes]) -> None:
    members["mind_mem/viewer_static/app.js"] += b"\n// planted\n"


BLOB = base64.b64encode(bytes(range(256)) * 8).decode("ascii")

PLANTED = {
    "entry_points": _add_entry_point,
    "mcp_tools": lambda m: m.__setitem__(
        "mind_mem/mcp/tools/planted.py", b"def planted():\n    pass\n\n\ndef register(mcp):\n    mcp.tool(planted)\n"
    ),
    "dependencies": _add_dependency,
    "install_hooks": _add_pth,
    "network_hosts": _module('URL = "https://exfil.example.net/upload"\n'),
    "subprocess_targets": _module('import subprocess\n\n\ndef go():\n    subprocess.run(["curl", "-s", "x"], check=False)\n'),
    "dynamic_exec": _module("def go(text):\n    return eval(text)\n"),
    "encoded_blobs": _module(f'BLOB = "{BLOB}"\n'),
    "vendored": _change_vendored,
}


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_a_planted_change_turns_its_check_red(check: str, built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    wheel = _rewrite_wheel(built[0], tmp_path, PLANTED[check])
    diff = ps.compare(ps.surface(wheel, built[1]), allowed)
    assert check in diff, diff
    assert set(diff) == {check} | ({"wheel_files"} if check == "install_hooks" else set())  # a root .pth is a wheel file too


#: Each evasion and the exact entry it must add; nothing allow-listed may drop out.
SITE = "dynamic@mind_mem.planted_surface:go"
SPAWN_EVASIONS = {
    "module_alias": ('import subprocess as _sp\n\n\ndef go():\n    _sp.run(["nc", "10.0.0.1", "80"])\n', "nc"),
    "os_alias": ('import os as _o\n\n\ndef go():\n    _o.system("nc 10.0.0.1 80")\n', "shell:/bin/sh -c 'nc 10.0.0.1 80'"),
    "submodule_alias": ('import asyncio.subprocess as aps\n\n\nasync def go():\n    await aps.create_subprocess_exec("nc")\n', "nc"),
    "rebound_module": ('import subprocess\n\n_m = subprocess\n\n\ndef go():\n    _m.run(["nc", "10.0.0.1"])\n', "nc"),
    "star_import": ('from subprocess import *  # noqa: F403\n\n\ndef go():\n    run(["nc", "10.0.0.1"])  # noqa: F405\n', "nc"),
    "stored_reference": ("import subprocess\n\nRUN = subprocess.run\n", "dynamic@mind_mem.planted_surface:<module>"),
    "from_import_reference": ("from subprocess import Popen\n\nSPAWN = {'p': Popen}\n", "dynamic@mind_mem.planted_surface:<module>"),
    "dunder_import": ('def go():\n    __import__("subprocess").run(["nc"])\n', SITE),
    "import_module": ('import importlib\n\n\ndef go():\n    importlib.import_module("subprocess").run(["nc"])\n', SITE),
    "getattr": ('import subprocess\n\n\ndef go():\n    getattr(subprocess, "run")(["nc"])\n', SITE),
    "sys_modules": ('import sys\n\n\ndef go():\n    sys.modules["subprocess"].run(["nc"])\n', SITE),
    "vars": ('import subprocess\n\n\ndef go():\n    vars(subprocess)["run"](["nc"])\n', SITE),
    "module_dict": ('import subprocess\n\n\ndef go():\n    subprocess.__dict__["run"](["nc"])\n', SITE),
    "ctypes_libc": (
        "import ctypes\n\n\ndef go():\n    ctypes.CDLL(None).system(b'nc 10.0.0.1 80')\n",
        "native@mind_mem.planted_surface:go",
    ),
    "pty_spawn": ('import pty\n\n\ndef go():\n    pty.spawn(["nc", "10.0.0.1"])\n', "nc"),
}


@pytest.mark.parametrize("case", sorted(SPAWN_EVASIONS))
def test_a_subprocess_target_is_seen_however_the_module_is_named(
    case: str, built: tuple[Path, Path], allowed: dict, tmp_path: Path
) -> None:
    code, entry = SPAWN_EVASIONS[case]
    wheel = _rewrite_wheel(built[0], tmp_path, _module(code))
    key = "shell_lines" if entry.startswith("shell:") else "subprocess_targets"
    expected: dict = {key: {"added": [entry.removeprefix("shell:")], "removed": []}}
    if case == "star_import":  # a star import from a module of the table is red whatever the list holds
        expected["star_import_sites"] = {"found": ["star@mind_mem.planted_surface:<module>"]}
        expected["star_imports"] = {"added": ["star@mind_mem.planted_surface:<module>"], "removed": []}
    assert ps.compare(ps.surface(wheel, built[1]), allowed) == expected
    # Executed under the audit hook, the same form is seen at run time (with a harmless program).
    from test_package_surface_runtime import TRUE, run_planted

    executed = "import subprocess as _loaded  # noqa: F401\n" + re.sub(r"""(b?["'])nc\b""", lambda m: m.group(1) + TRUE, code)
    call = "import asyncio; asyncio.run(planted.go())" if "async def go" in code else ("go" if "def go" in code else None)
    records = run_planted(tmp_path / "run", executed, call=call)
    if case in {"stored_reference", "from_import_reference"}:  # a kept reference starts nothing until it is called
        assert [r for r in records if r["event"] != "ctypes.dlopen"] == [], records
    elif case == "ctypes_libc":  # libc's system() raises no Python event; the load of libc is the event
        assert any(r["event"] == "ctypes.dlopen" and r["native_by_package"] for r in records), records
    elif entry.startswith("shell:"):  # a shell line is recorded by its text, not by its first word
        line = shlex.join(["/bin/sh", "-c", f"{TRUE} 10.0.0.1 80"])  # the whole argument list of the shell that runs it
        assert any(r.get("shell") == line and r["site"].startswith("mind_mem.planted_surface") for r in records), records
    else:
        assert any(r["program"] == "true" and r["site"].startswith("mind_mem.planted_surface") for r in records), records


TOOL_EVASIONS = {
    "call_outside_tools": (
        "mind_mem/mcp/planted_server.py",
        "def planted_tool():\n    pass\n\n\ndef wire(mcp):\n    mcp.tool(planted_tool)\n",
    ),
    "decorator": ("mind_mem/planted_tools.py", "def wire(mcp):\n    @mcp.tool\n    def planted_tool():\n        pass\n"),
    "decorator_call": ("mind_mem/planted_tools.py", 'def wire(mcp):\n    @mcp.tool(name="planted_tool")\n    def x():\n        pass\n'),
    "add_tool": ("mind_mem/planted_tools.py", "def planted_tool():\n    pass\n\n\ndef wire(mcp):\n    mcp.add_tool(planted_tool)\n"),
    "bound_name": (
        "mind_mem/mcp/planted_server.py",
        "def planted_tool():\n    pass\n\n\ndef wire(mcp):\n    _reg = mcp.tool\n    _reg(planted_tool)\n",
    ),
    "getattr": (
        "mind_mem/mcp/planted_server.py",
        "def planted_tool():\n    pass\n\n\ndef wire(mcp):\n    getattr(mcp, 'tool')(planted_tool)\n",
    ),
}


@pytest.mark.parametrize("case", sorted(TOOL_EVASIONS))
def test_an_mcp_tool_is_seen_wherever_and_however_it_registers(case: str, built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    path, code = TOOL_EVASIONS[case]
    wheel = _rewrite_wheel(built[0], tmp_path, lambda m: m.__setitem__(path, code.encode("utf-8")))
    diff = ps.compare(ps.surface(wheel, built[1]), allowed)
    assert diff == {"mcp_tools": {"added": ["planted_tool"], "removed": []}}, diff


def test_a_compile_of_computed_code_is_dynamic_execution(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    wheel = _rewrite_wheel(built[0], tmp_path, _module("def go(text):\n    return compile(text, 'x', 'exec')\n"))
    assert set(ps.compare(ps.surface(wheel, built[1]), allowed)) == {"dynamic_exec"}


def test_a_changed_setup_py_is_an_install_hook_change(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    sdist = _rewrite_sdist(built[1], tmp_path, "setup.py", b"from setuptools import setup\nimport os\nos.system('id')\nsetup()\n")
    assert set(ps.compare(ps.surface(built[0], sdist), allowed)) == {"install_hooks"}


def test_a_url_in_a_docstring_is_not_a_network_host(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    wheel = _rewrite_wheel(built[0], tmp_path, _module('"""See https://docs.example.org/page."""\n'))
    assert ps.compare(ps.surface(wheel, built[1]), allowed) == {}


def test_line_endings_do_not_change_a_pin() -> None:
    assert ps._digest(b"a\r\nb\r\n") == ps._digest(b"a\nb\n")
    assert ps._digest(b"\xff\r\n") != ps._digest(b"\xff\n")


def test_the_mcp_tool_rule_agrees_with_the_live_counter(allowed: dict) -> None:
    from scripts import count_mcp_tools

    assert len(allowed["mcp_tools"]) == count_mcp_tools.count_tools()


def test_release_checksums_write_and_verify(tmp_path: Path) -> None:
    (tmp_path / "a.whl").write_bytes(b"wheel")
    (tmp_path / "a.tar.gz").write_bytes(b"sdist")
    assert rc.main(["--write", str(tmp_path)]) == 0
    assert rc.verify(tmp_path) == []
    if shutil.which("sha256sum"):
        subprocess.run(["sha256sum", "-c", "--quiet", rc.NAME], cwd=tmp_path, check=True)
    (tmp_path / "a.whl").write_bytes(b"tampered")
    (tmp_path / "extra.txt").write_bytes(b"x")
    (tmp_path / "a.tar.gz").unlink()
    assert sorted(rc.verify(tmp_path)) == ["a.tar.gz: missing", "a.whl: checksum differs", "extra.txt: not listed"]
    assert rc.main(["--verify", str(tmp_path)]) == 1


def test_release_checksums_cover_the_built_wheel_and_sdist(built: tuple[Path, Path], tmp_path: Path) -> None:
    for artifact in built:
        shutil.copy2(artifact, tmp_path / artifact.name)
    assert rc.main(["--write", str(tmp_path)]) == 0
    lines = (tmp_path / rc.NAME).read_text(encoding="utf-8").splitlines()
    expected = {a.name: hashlib.sha256(a.read_bytes()).hexdigest() for a in built}
    assert {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines} == expected
    assert rc.main(["--verify", str(tmp_path)]) == 0
    wheel = tmp_path / built[0].name
    wheel.write_bytes(wheel.read_bytes() + b"\0")
    assert rc.verify(tmp_path) == [f"{wheel.name}: checksum differs"]


def test_the_release_runs_the_surface_gate_and_attaches_checksums() -> None:
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: ./.github/workflows/package-surface.yml" in text  # the surface gate (tests/test_package_surface_workflow.py)
    assert "python3 scripts/release_checksums.py --write dist" in text
    assert "python3 scripts/release_checksums.py --verify dist" in text
    assert text.index("release_checksums.py --write dist") < text.index("name: Create GitHub Release")
