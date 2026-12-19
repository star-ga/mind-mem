# Copyright 2026 STARGA, Inc.
"""Each block-metadata store that ``src`` opens is closed in its own call, or is listed here with its reason.

The scan reads every function in ``src/mind_mem`` that names
``BlockMetadataManager``. A function passes when each use of the name is the
argument of ``close_with_call``, ``closing`` or a ``with`` item, or is handed
to ``open_block_meta`` (which closes what it opens). Any other function must be
a row of :data:`OPEN_BY_REASON`. A planted function that opens one and never
closes it must be caught.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
NAME = "BlockMetadataManager"
CLOSERS = {"close_with_call", "closing", "open_block_meta"}

#: Functions that open a store and do not close it, with the reason they may.
OPEN_BY_REASON = {
    "mcp/tools/governance.py::memory_evolution": "an MCP tool, not a recall: outside the recall descriptor row, open by name",
    "mcp/tools/recall.py::find_similar": "an MCP tool, not a recall: outside the recall descriptor row, open by name",
}


def _closed(fn: ast.AST) -> bool:
    guarded: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name in CLOSERS:
                guarded |= {id(n) for arg in node.args for n in ast.walk(arg)}
        if isinstance(node, (ast.With, ast.AsyncWith)):
            guarded |= {id(n) for item in node.items for n in ast.walk(item.context_expr)}
    uses = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == NAME]
    return all(id(n) in guarded for n in uses)


def unclosed(root: Path) -> set[str]:
    out: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                isinstance(n, ast.Name) and n.id == NAME for n in ast.walk(fn)
            ):
                if not _closed(fn):
                    out.add(f"{path.relative_to(root).as_posix()}::{fn.name}")
    return out


def test_every_store_is_closed_or_listed_with_its_reason() -> None:
    assert unclosed(SRC) == set(OPEN_BY_REASON)


def test_the_recall_call_store_closes_what_it_opens() -> None:
    tree = ast.parse((SRC / "recall_call_stores.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "open_block_meta")
    wraps = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "close_with_call"]
    assert len(wraps) == 1 and isinstance(wraps[0].args[0], ast.Call) and getattr(wraps[0].args[0].func, "id", "") == "manager"


def test_control_a_planted_store_with_no_close_is_caught(tmp_path: Path) -> None:
    (tmp_path / "planted.py").write_text(
        f"def sweep(path):\n    mgr = {NAME}(path)\n    return mgr.get_importance_boosts([])\n", encoding="utf-8"
    )
    (tmp_path / "kept.py").write_text(
        f"import contextlib\ndef keep(path):\n    with contextlib.closing({NAME}(path)) as mgr:\n        return mgr\n", encoding="utf-8"
    )
    assert unclosed(tmp_path) == {"planted.py::sweep"}
