# Copyright 2026 STARGA, Inc.
"""Each module of the package that the code imports is in the package, also one that is imported inside of a function."""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"
#: Made by a build, and the code goes on without it.
BUILT = {"mind_mem._mic_map_accel", "mind_mem.api.grpc_generated"}


def _is_module(name: str) -> bool:
    path = SOURCE.joinpath(*name.split("."))
    return path.is_dir() or path.with_suffix(".py").is_file()


def _wanted(path: Path) -> set[str]:
    """The modules of the package that *path* imports from, and each name that it takes from a folder of modules."""
    package = path.relative_to(SOURCE).parts[:-1]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names if name.name.split(".")[0] == "mind_mem"}
        elif isinstance(node, ast.ImportFrom):
            above = ".".join(package[: len(package) - node.level + 1]) if node.level else ""
            module = ".".join(part for part in (above, node.module) if part)
            if module.split(".")[0] != "mind_mem":
                continue
            found.add(module)
            folder = SOURCE.joinpath(*module.split("."))
            if folder.is_dir():
                init = (folder / "__init__.py").read_text(encoding="utf-8") if (folder / "__init__.py").is_file() else ""
                found |= {f"{module}.{name.name}" for name in node.names if name.name != "*" and name.name not in init}
    return found


def test_every_module_that_the_package_imports_is_there() -> None:
    files = list((SOURCE / "mind_mem").rglob("*.py"))
    assert len(files) > 300, "the control: the package was read"
    missing = {(path.name, name) for path in files for name in _wanted(path) if name not in BUILT and not _is_module(name)}
    assert missing == set()


def test_the_control_a_module_that_is_not_there_is_seen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(globals(), "SOURCE", tmp_path)
    folder = tmp_path / "mind_mem" / "mcp"
    folder.mkdir(parents=True)
    (folder / "a.py").write_text("def f():\n    from .gone import x\n    from . import other\n    from .. import mcp\n", encoding="utf-8")
    assert {name for name in _wanted(folder / "a.py") if not _is_module(name)} == {"mind_mem.mcp.gone", "mind_mem.mcp.other"}
