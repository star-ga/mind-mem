# Copyright 2026 STARGA, Inc.
"""No code builds the name of a temporary file from the name of its target.

Such a name can be there before the write, as a link to another file, and the write goes through it. A writer takes
:func:`mind_mem.file_share.atomic_write` or ``stage_file``, or a random name that it creates exclusively.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("src/mind_mem", "scripts", "train", "hooks")
ENDINGS = (".tmp", ".temp", ".part", ".partial", ".swp", "_tmp", ".migrating", ".staging", "-pending")
RANDOM = frozenset({"token_hex", "token_urlsafe", "urandom", "uuid4"})

#: Each place that may keep a fixed name, with what stops a link there from being written through.
FIXED = {
    "src/mind_mem/block_store.py::_beside_for_swap": "a folder: a link with its name is unlinked, and copytree creates it anew",
    "src/mind_mem/block_store.py::_take_back": "only a real folder moves back; a link with its name stays where it is",
    "src/mind_mem/evidence_recovery.py::recover_chain": "opened with mode x, and a name that is taken refuses the recovery",
    "src/mind_mem/hash_chain_v2.py::convert_from_v1": "whatever has the name, a link too, is removed before the database is created",
}


def _ending(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(ENDINGS)


def _fixed_temp_name(node: ast.AST) -> bool:
    """``x + ".tmp"``, ``f"{x}.tmp"``, ``"%s.tmp" % x`` or ``"{}.tmp".format(x)`` with nothing random in it."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        found = _ending(node.right)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        found = _ending(node.left)
    elif isinstance(node, ast.JoinedStr):
        found = len(node.values) > 1 and _ending(node.values[-1])
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        found = _ending(node.func.value)
    else:
        return False
    names = {getattr(part, "attr", getattr(part, "id", "")) for part in ast.walk(node)}
    return found and not names & RANDOM


def _sites(node: ast.AST, qual: str = ""):
    for child in ast.iter_child_nodes(node):
        inner = qual
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = f"{qual}.{child.name}" if qual else child.name
        if _fixed_temp_name(child):
            yield qual or "<module>"
        yield from _sites(child, inner)


def _scan(root: Path, folders: tuple[str, ...]) -> set[str]:
    found = set()
    for folder in folders:
        for path in sorted((root / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            found.update(f"{path.relative_to(root).as_posix()}::{site}" for site in _sites(tree))
    return found


def test_no_writer_builds_a_temporary_name_from_its_target() -> None:
    assert _scan(ROOT, FOLDERS) == set(FIXED)


def test_positive_control_each_way_to_build_the_name_is_seen(tmp_path: Path) -> None:
    body = "import os, secrets\n\n"
    body += "def a(p):\n    return p + '.tmp'\n\n"
    body += "def b(p):\n    return f'{p}.{os.getpid()}.tmp'\n\n"
    body += "def c(p):\n    return p.with_name(p.name + '.part')\n\n"
    body += "def d(p):\n    return '%s.rotate.tmp' % p\n\n"
    body += "def e(p):\n    return '{}.restore_tmp'.format(p)\n\n"
    body += "def random(p):\n    return f'{p}.{secrets.token_hex(8)}.tmp'\n\n"
    body += "def read(n):\n    return n.endswith('.tmp') or n == '.tmp'\n"
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "planted.py").write_text(body, encoding="utf-8")
    assert _scan(tmp_path, ("pkg",)) == {f"pkg/planted.py::{name}" for name in "abcde"}


def test_the_folders_of_the_pin_exist() -> None:
    assert all(os.path.isdir(ROOT / folder) for folder in FOLDERS)
