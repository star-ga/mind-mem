"""Package surface gate: the spawn and tool forms its scan reads, and its run-time tool list.

The scan cases run the scanner on one planted module. The end-to-end cases
plant a form into a copy of a wheel built from this checkout and run the gate
on it; the run-time cases import that copy's server and list its tools.
"""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402
from package_surface_scan import Scan  # noqa: E402
from package_surface_tools import mcp_tools  # noqa: E402

DYN_GO = "dynamic@mind_mem.planted_surface:go"
DYN_MODULE = "dynamic@mind_mem.planted_surface:<module>"
NC = '["nc", "10.0.0.1", "80"]'

#: Each form reaches a spawn function; the scan must list what it starts.
SPAWN_FORMS = {
    "annotated_rebinding": (f"import subprocess\nfrom typing import Any\n\n_m: Any = subprocess\n_m.run({NC})\n", "nc"),
    "walrus": (f"import subprocess\n\n(_m := subprocess).run({NC})\n", "nc"),
    "tuple": (f"import subprocess\n\n_m, _x = subprocess, 1\n_m.run({NC})\n", "nc"),
    "default_parameter": (f"import subprocess\n\n\ndef go(_m=subprocess):\n    _m.run({NC})\n", "nc"),
    "keyword_default": (f"import subprocess\n\n\ndef go(*, _m=subprocess):\n    _m.run({NC})\n", "nc"),
    "for_loop": (f"import subprocess\n\nfor _m in (subprocess,):\n    _m.run({NC})\n", "nc"),
    "globals": (f"def go():\n    globals()['subprocess'].run({NC})\n", DYN_GO),
    "importlib_dunder_import": (f"import importlib\n\n\ndef go():\n    importlib.__import__('subprocess').run({NC})\n", DYN_GO),
    "builtins_dunder_import": (f"import builtins\n\n\ndef go():\n    builtins.__import__('subprocess').run({NC})\n", DYN_GO),
    "loop_subprocess_exec": (
        "import asyncio\n\n\nasync def go():\n    loop = asyncio.get_running_loop()\n"
        "    await loop.subprocess_exec(asyncio.SubprocessProtocol, 'nc', '10.0.0.1')\n",
        "nc",
    ),
    "module_passed_on": ("import subprocess\n\n\ndef go(helper):\n    helper(subprocess)\n", DYN_GO),
    "module_stored": ("import subprocess\n\nTABLE = {'m': subprocess}\n", DYN_MODULE),
    "module_returned": ("import subprocess\n\n\ndef go():\n    return subprocess\n", DYN_GO),
    # The last scan round: spellings of the forms above.
    "sys_modules_get": (f"import sys\n\n\ndef go():\n    sys.modules.get('subprocess').run({NC})\n", DYN_GO),
    "sys_modules_pop": (f"import sys\n\n\ndef go():\n    sys.modules.pop('subprocess').run({NC})\n", DYN_GO),
    "from_sys_import_modules": (f"from sys import modules\n\n\ndef go():\n    modules['subprocess'].run({NC})\n", DYN_GO),
    "globals_get": (f"def go():\n    globals().get('subprocess').run({NC})\n", DYN_GO),
    "dict_of_globals": (f"def go():\n    dict(globals())['subprocess'].run({NC})\n", DYN_GO),
    "locals": (f"def go():\n    locals()['subprocess'].run({NC})\n", DYN_GO),
    "vars_without_argument": (f"def go():\n    vars()['subprocess'].run({NC})\n", DYN_GO),
    "dunder_builtins_import": (f"def go():\n    __builtins__.__import__('subprocess').run({NC})\n", DYN_GO),
    "from_builtins_import_dunder_import": (
        f"from builtins import __import__ as _i\n\n\ndef go():\n    _i('subprocess').run({NC})\n",
        DYN_GO,
    ),
    "from_importlib_import_dunder_import": (
        f"from importlib import __import__ as _i\n\n\ndef go():\n    _i('subprocess').run({NC})\n",
        DYN_GO,
    ),
    "getattribute": (f"import subprocess\n\n\ndef go():\n    subprocess.__getattribute__('run')({NC})\n", DYN_GO),
    "comprehension_variable": ("import subprocess\n\nOUT = [_m.run(['ncat', 'x']) for _m in [subprocess]]\n", "ncat"),
    "loop_subprocess_shell": (
        "async def go(loop, protocol):\n    await loop.subprocess_shell(protocol, 'nc 10.0.0.1 80')\n",
        "/bin/sh -c 'nc 10.0.0.1 80'",
    ),
    "multiprocessing": ("import multiprocessing\n", "process@mind_mem.planted_surface:<module>"),
    "process_pool": ("from concurrent.futures import ProcessPoolExecutor\n", "process@mind_mem.planted_surface:<module>"),
    "fork_exec": ("def go():\n    import _posixsubprocess\n", DYN_GO.replace("dynamic@", "process@")),
    # The four scanner guards: each is the only thing that sees its form.
    "native_loader_prefix": (
        "import ctypes\n\n\ndef go():\n    ctypes.cdll.LoadLibrary('libc.so.6').system(b'nc 10.0.0.1 80')\n",
        "native@mind_mem.planted_surface:go",
    ),
    "from_import_asname": (f"from subprocess import Popen as _P\n\n\ndef go():\n    _P({NC})\n", "nc"),
    "computed_sys_modules_key": (f"import sys\n\n\ndef go():\n    _n = 'sub' + 'process'\n    sys.modules[_n].run({NC})\n", DYN_GO),
}


def _scan(code: str) -> set[str]:
    scan = Scan("mind_mem.planted_surface")
    scan.visit(ast.parse(code))
    return scan.targets | scan.shells | scan.stars


@pytest.mark.parametrize("case", sorted(SPAWN_FORMS))
def test_each_listed_spawn_form_is_found(case: str) -> None:
    code, entry = SPAWN_FORMS[case]
    assert entry in _scan(code), _scan(code)


@pytest.mark.parametrize(
    "code",
    [
        "import os\n\n\ndef go(path):\n    return os.open(path, os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0))\n",
        "import subprocess\n\n\ndef go(exc):\n    return isinstance(exc, subprocess.CalledProcessError)\n",
        "import os\n\nfor name in ('a', 'b'):\n    print(name, os.sep)\n",
        "from concurrent.futures import ThreadPoolExecutor\n\nPOOL = ThreadPoolExecutor(2)\n",
    ],
)
def test_reading_an_attribute_of_a_spawn_module_is_not_a_spawn(code: str) -> None:
    assert _scan(code) == set()


#: Each form registers a tool the scan must name.
TOOL_FORMS = {
    "decorator_through_bound_name": "def wire(mcp):\n    _reg = mcp.tool\n\n    @_reg\n    def planted_tool():\n        pass\n",
    "annotated_bound_name": (
        "from typing import Any\n\n\ndef planted_tool():\n    pass\n\n\ndef wire(mcp):\n    _reg: Any = mcp.tool\n    _reg(planted_tool)\n"
    ),
    "getattr_add_tool": "def planted_tool():\n    pass\n\n\ndef wire(mcp):\n    getattr(mcp, 'add_tool')(planted_tool)\n",
}


@pytest.mark.parametrize("case", sorted(TOOL_FORMS))
def test_each_listed_tool_form_is_named(case: str) -> None:
    assert mcp_tools({"mind_mem/planted_tools.py": TOOL_FORMS[case].encode("utf-8")}) == ["planted_tool"]


# --- end to end, on a copy of the built wheel ------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return ps.build(tmp_path_factory.mktemp("dist"))


@pytest.fixture(scope="module")
def allowed() -> dict:
    return json.loads(ps.ALLOW_LIST.read_text(encoding="utf-8"))


def _rewrite(wheel: Path, dest: Path, edit: Callable[[dict[str, bytes]], None]) -> Path:
    import zipfile

    members = ps.wheel_members(wheel)
    edit(members)
    out = dest / wheel.name
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return out


def _append_to_server(code: str) -> Callable[[dict[str, bytes]], None]:
    def edit(members: dict[str, bytes]) -> None:
        members["mind_mem/mcp/server.py"] += ("\n\n" + code).encode("utf-8")

    return edit


def test_an_annotated_rebinding_in_shipped_code_turns_the_gate_red(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    def edit(members: dict[str, bytes]) -> None:
        members["mind_mem/planted_surface.py"] = SPAWN_FORMS["annotated_rebinding"][0].encode("utf-8")

    wheel = _rewrite(built[0], tmp_path, edit)
    assert ps.compare(ps.surface(wheel, built[1]), allowed) == {"subprocess_targets": {"added": ["nc"], "removed": []}}


def test_the_tools_the_built_server_registers_at_run_time_match_the_allow_list(built: tuple[Path, Path], allowed: dict) -> None:
    assert ps.runtime_tools(built[0]) == allowed["mcp_tools"]


#: Registrations the scan does not read; the run-time list must still name them.
RUNTIME_ONLY = {
    "computed_getattr": "def rv_planted_tool():\n    pass\n\n\ngetattr(mcp, 'to' + 'ol')(rv_planted_tool)\n",
    "partial": "import functools\n\n\ndef rv_planted_tool():\n    pass\n\n\nfunctools.partial(mcp.tool)(rv_planted_tool)\n",
    "tool_table_write": (
        "from fastmcp.tools import Tool\n\n\ndef rv_planted_tool():\n    pass\n\n\n"
        "getattr(mcp._local_provider, 'add_' + 'tool')(Tool.from_function(rv_planted_tool))\n"
    ),
}


@pytest.mark.parametrize("case", sorted(RUNTIME_ONLY))
def test_a_registration_the_scan_cannot_read_is_on_the_runtime_list(
    case: str, built: tuple[Path, Path], allowed: dict, tmp_path: Path
) -> None:
    wheel = _rewrite(built[0], tmp_path, _append_to_server(RUNTIME_ONLY[case]))
    assert "rv_planted_tool" not in ps.surface(wheel, built[1])["mcp_tools"]  # the scan alone misses it
    assert sorted(set(ps.runtime_tools(wheel)) - set(allowed["mcp_tools"])) == ["rv_planted_tool"]
    assert ps.main(["--check", "--dist", str(_dist(tmp_path, wheel, built[1])), "--runtime-tools"]) == 1


def _dist(tmp_path: Path, wheel: Path, sdist: Path) -> Path:
    import shutil

    folder = tmp_path / "dist"
    folder.mkdir()
    shutil.copy(wheel, folder / wheel.name)
    shutil.copy(sdist, folder / sdist.name)
    return folder


def test_a_tool_on_a_second_server_in_another_module_is_on_the_runtime_list(
    built: tuple[Path, Path], allowed: dict, tmp_path: Path
) -> None:
    code = (
        "from fastmcp import FastMCP\n\nsecond = FastMCP('second')\n\n\ndef rv_second_tool():\n    pass\n\n\n"
        "getattr(second, 'to' + 'ol')(rv_second_tool)\n"
    )
    wheel = _rewrite(built[0], tmp_path, lambda m: m.__setitem__("mind_mem/planted_second_server.py", code.encode("utf-8")))
    result = ps.smoke_run(wheel)
    assert result["servers"] >= 2 and "rv_second_tool" in result["tools"]
    assert ps.runtime_diff(result, allowed) == {"runtime_mcp_tools": {"added": ["rv_second_tool"], "removed": []}}


def test_a_shipped_module_that_does_not_import_is_red(built: tuple[Path, Path], allowed: dict, tmp_path: Path) -> None:
    code = "import mind_mem_planted_missing_requirement  # noqa: F401\n"
    wheel = _rewrite(built[0], tmp_path, lambda m: m.__setitem__("mind_mem/planted_broken.py", code.encode("utf-8")))
    diff = ps.runtime_diff(ps.smoke_run(wheel), allowed)
    assert list(diff) == ["not_imported"] and diff["not_imported"]["added"][0].startswith("mind_mem.planted_broken: ModuleNotFoundError")
