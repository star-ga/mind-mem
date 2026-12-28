# Copyright 2026 STARGA, Inc.
"""The caller search (AST, by name) of the rows of ``NO_ENTRY_PATH``: each ``file:function`` under ``src/mind_mem`` that calls one.

A call is ``name(...)`` or ``<expr>.name(...)``; a constructor row (``__init__``) is
called by its class name. The search is by name, so it can name a caller of
another function with the same name: the reason of the row names the caller
that leads to an entry, and the argument, flag or state that guards it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent


def _class_of_init(tree: ast.AST) -> str:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(isinstance(f, ast.FunctionDef) and f.name == "__init__" for f in node.body):
            return node.name
    return "__init__"


def callers_of(rows: list[str]) -> dict[str, set[str]]:
    """row -> ``file:function`` of each caller of the row's function by name, outside the row itself (one parse of the package)."""
    trees = {p.relative_to(SRC).as_posix(): ast.parse(p.read_text(encoding="utf-8")) for p in sorted(SRC.rglob("*.py"))}
    names = {row: _class_of_init(trees[row.split(":")[0]]) if row.endswith(":__init__") else row.split(":")[1] for row in rows}
    calls: dict[str, set[str]] = {}
    for rel, tree in trees.items():
        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
                    calls.setdefault(called, set()).add(f"{rel}:{fn.name}")
    return {row: calls.get(name, set()) - {row} for row, name in names.items()}
