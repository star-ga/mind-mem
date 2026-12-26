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


DOORS = ATTRS | NAMES


def _door_ref(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """The door a node names: an attribute or a name (call or not, module-qualified or not), an import alias, or a ``getattr``.

    A ``getattr`` whose name is not a string literal is ``getattr(?)``: it fails unless the registry lists it.
    """
    if isinstance(node, ast.Attribute) and node.attr in DOORS:
        return node.attr
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (node.id in NAMES or node.id in aliases):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) > 1:
        name = node.args[1]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            return "getattr(?)"
        return name.value if name.value in DOORS else None
    return None


def _aliases(tree: ast.AST) -> dict[str, str]:
    """``{alias: door}`` for every ``import ... as`` of a door name in the module."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out.update({a.asname: a.name for a in node.names if a.asname and a.name in DOORS})
    return out


def _visit(node: ast.AST, qual: str, rel: str, out: Counter, aliases: dict[str, str] | None = None) -> None:
    aliases = _aliases(node) if aliases is None else aliases
    for child in ast.iter_child_nodes(node):
        inner = qual
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = f"{qual}.{child.name}" if qual else child.name
        name = _door_ref(child, aliases)
        if name:
            out[f"{rel}::{qual or '<module>'}::{name}"] += 1
        _visit(child, inner, rel, out, aliases)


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
_OS = frozenset({"replace", "rename", "remove", "unlink", "link", "symlink", "write", "rmdir"})
_SHUTIL = frozenset({"copy", "copy2", "copyfile", "copytree", "move", "rmtree", "copyfileobj"})
_PATH = frozenset({"write_text", "write_bytes", "unlink"})
#: The writers of :mod:`mind_mem.file_share`: a call of one is a write (or a replace) of its caller's file.
_SHARED_DOORS = frozenset({"replace_file", "atomic_write", "stage_file", "create_beside"})


def _open_writes(call: ast.Call, at: int = 1) -> bool:
    """``open(...)`` / ``io.open`` / ``os.fdopen`` (mode at argument 1) or ``Path.open`` (mode at argument 0) in a write mode
    (w, a, x or +), or with a mode that is not a literal."""
    mode = call.args[at] if len(call.args) > at else next((k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return any(c in mode.value for c in "wax+")
    return True


def _raw_callee(call: ast.Call) -> str | None:
    fn = call.func
    if isinstance(fn, ast.Name) and fn.id == "open":
        return "open" if _open_writes(call) else None
    named = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
    if named in _SHARED_DOORS:
        return named
    if not isinstance(fn, ast.Attribute):
        return None
    base = fn.value.id if isinstance(fn.value, ast.Name) else ""
    if fn.attr in ("open", "fdopen") and base in ("io", "os", "codecs"):
        return f"{base}.{fn.attr}" if _open_writes(call) else None
    if fn.attr == "open" and base in ("tarfile", "gzip", "bz2", "lzma", "zipfile"):
        return f"{base}.open" if _open_writes(call) else None
    if fn.attr == "open":  # Path.open: a literal write mode, or a mode= keyword
        first = call.args[0] if call.args else None
        literal = isinstance(first, ast.Constant) and isinstance(first.value, str)
        return ".open" if (literal or any(k.arg == "mode" for k in call.keywords)) and _open_writes(call, at=0) else None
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
