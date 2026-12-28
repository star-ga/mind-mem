# Copyright 2026 STARGA, Inc.
"""Find each place where the value of a caught exception can leave its handler (syntax tree only).

:func:`uses_of` counts, per function, the uses of a bound exception outside a call that decides what is shown.
:func:`reply_modules` gives the modules that a tool or a resource can reach: everything that ``mind_mem.mcp`` imports,
at any depth and inside functions too, and the modules that one of them starts as a program (its output is a reply).
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

#: The log keeps the full text; the other calls never return an unexpected text.
LOG_METHODS = {"debug", "info", "warning", "error", "exception"}
HELPERS = {
    "type",
    "isinstance",
    "failed",
    "governance_refusal",
    "caller_text",
    "public_cause",
    "redacted_cause",
    "pass_refusal",
    "is_refusal",
    "refusal_body",
    "_delete_failed",
    "_page_failure",
    "_store_failure",
    "_record_auth_failure",
    "_is_db_locked",
    "_is_db_error",
}
#: Outside ``mcp/``: more calls that keep the text on the server (a log line, a yes or no).
LIBRARY_HELPERS = {"_is_lock_contention", "_looks_like_cache_miss", "_log_fanout_failure", "_pass_failed"}


def _to_stderr(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id == "print":
        return any(kw.arg == "file" and ast.unparse(kw.value) == "sys.stderr" for kw in call.keywords)
    return ast.unparse(call.func) in ("sys.stderr.write", "sys.exit")


def _keeps_the_text(node: ast.AST, library: bool) -> bool:
    """True for a node whose exception text stays on the server or is decided by a helper."""
    if library and isinstance(node, (ast.Raise, ast.Compare)):
        return True  # a raised text is judged where it is caught; a comparison gives a yes or no
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr in LOG_METHODS:
        return True
    if isinstance(func, ast.Name) and func.id in (HELPERS | LIBRARY_HELPERS if library else HELPERS):
        return True
    return library and _to_stderr(node)


def _function_uses(function: ast.AST, library: bool) -> int:
    """How often a bound exception of *function* (nested functions excluded) is used outside such a node."""
    uses = 0

    def walk(node: ast.AST, names: frozenset[str], safe: bool) -> None:
        nonlocal uses
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            inner = names | {child.name} if isinstance(child, ast.ExceptHandler) and child.name else names
            if isinstance(child, ast.Name) and child.id in names and not safe:
                uses += 1
            walk(child, inner, safe or _keeps_the_text(child, library))

    walk(function, frozenset(), False)
    return uses


def uses_of(source: str, name: str, *, library: bool = False) -> Counter[str]:
    """``{name::function: uses}`` of the module text *source*."""
    found: Counter[str] = Counter()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (count := _function_uses(node, library)):
            found[f"{name}::{node.name}"] += count
    return found


def _modules(root: Path) -> dict[str, Path]:
    out = {}
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).with_suffix("").parts
        out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return out


def _reached(name: str, path: Path, package: str) -> set[str]:
    """The module names that *path* imports or starts as a program."""
    own = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {alias.name.removeprefix(f"{package}.") for alias in node.names if alias.name.startswith(f"{package}.")}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = [part for part in own if part][: len(own) - node.level + 1]
            elif (node.module or "").split(".")[0] == package:
                base = []
            else:
                continue
            module = (node.module or "") if node.level else (node.module or "").removeprefix(package).lstrip(".")
            base = [*base, *([module] if module else [])]
            out |= {".".join(base)} | {".".join([*base, alias.name]) for alias in node.names}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(f"{package}."):
            out.add(node.value.removeprefix(f"{package}."))
    return out


def reply_modules(root: Path, package: str = "mind_mem") -> dict[str, Path]:
    """``{path below root: file}`` of each module that the MCP package reaches, the MCP package left out."""
    modules = _modules(root)
    todo = [name for name in modules if name.split(".")[0] == "mcp"]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo += [found for found in _reached(name, modules[name], package) if found in modules]
    return {modules[name].relative_to(root).as_posix(): modules[name] for name in seen if name.split(".")[0] != "mcp"}
