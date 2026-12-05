# Copyright 2026 STARGA, Inc.
"""The AST scan of registry A: every call site in ``src/mind_mem`` that writes or deletes a record, keyed without line numbers."""

from __future__ import annotations

import ast
import os
from collections import Counter

ATTRS = frozenset({"write_block", "delete_block", "create_block", "restore"})
NAMES = frozenset(
    {"_atomic_write", "write_unchanged", "delete_unchanged", "create_block"}
    | {"land_batch", "land_once", "create_or_none", "create_new_blocks"}
)
CLASSES = frozenset({"CREATE", "CAS", "DELEGATE", "UNDO", "OPERATOR_REWIND", "PRIMITIVE", "APPLY_FILE_OP", "NON_CORPUS"})


def _visit(node: ast.AST, qual: str, rel: str, out: Counter) -> None:
    for child in ast.iter_child_nodes(node):
        inner = qual
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = f"{qual}.{child.name}" if qual else child.name
        if isinstance(child, ast.Call):
            fn = child.func
            name = None
            if isinstance(fn, ast.Attribute) and fn.attr in ATTRS:
                name = fn.attr
            elif isinstance(fn, ast.Name) and fn.id in NAMES:
                name = fn.id
            if name:
                out[f"{rel}::{qual or '<module>'}::{name}"] += 1
        _visit(child, inner, rel, out)


def scan(root: str) -> dict[str, int]:
    """``{"relpath::qualname::callee": occurrences}`` for every door call under ``<root>/src/mind_mem``."""
    out: Counter = Counter()
    base = os.path.join(root, "src", "mind_mem")
    for folder, _dirs, files in os.walk(base):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                with open(path, encoding="utf-8") as handle:
                    _visit(ast.parse(handle.read()), "", rel, out)
    return dict(out)
