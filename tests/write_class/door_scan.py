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


RAW_CLASSES = frozenset({"CORPUS_PRIMITIVE", "APPLY_FILE_OP", "STAGE_APPEND", "OPERATOR_REWIND", "UNDO", "NON_CORPUS"})
_OS = frozenset({"replace", "rename", "remove", "unlink"})
_SHUTIL = frozenset({"copy", "copy2", "copyfile", "copytree", "move", "rmtree"})
_PATH = frozenset({"write_text", "write_bytes", "unlink"})


def _open_writes(call: ast.Call) -> bool:
    """``open(...)`` / ``io.open`` / ``os.fdopen`` in a write mode (w, a, x or +), or with a mode that is not a literal."""
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return any(c in mode.value for c in "wax+")
    return True


def _raw_callee(call: ast.Call) -> str | None:
    fn = call.func
    if isinstance(fn, ast.Name) and fn.id == "open":
        return "open" if _open_writes(call) else None
    if not isinstance(fn, ast.Attribute):
        return None
    base = fn.value.id if isinstance(fn.value, ast.Name) else ""
    if fn.attr in ("open", "fdopen") and base in ("io", "os", "codecs"):
        return f"{base}.{fn.attr}" if _open_writes(call) else None
    if base == "os" and fn.attr in _OS:
        return f"os.{fn.attr}"
    if base == "shutil" and fn.attr in _SHUTIL:
        return f"shutil.{fn.attr}"
    if fn.attr in _PATH:
        return f".{fn.attr}"
    return None


def _visit_raw(node: ast.AST, qual: str, rel: str, out: Counter) -> None:
    for child in ast.iter_child_nodes(node):
        inner = qual
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = f"{qual}.{child.name}" if qual else child.name
        if isinstance(child, ast.Call):
            name = _raw_callee(child)
            if name:
                out[f"{rel}::{qual or '<module>'}::{name}"] += 1
        _visit_raw(child, inner, rel, out)


def raw_scan(root: str) -> dict[str, int]:
    """Registry B: ``{"relpath::qualname::callee": occurrences}`` for every raw file write under ``<root>/src/mind_mem``."""
    out: Counter = Counter()
    base = os.path.join(root, "src", "mind_mem")
    for folder, _dirs, files in os.walk(base):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                with open(path, encoding="utf-8") as handle:
                    _visit_raw(ast.parse(handle.read()), "", rel, out)
    return dict(out)
