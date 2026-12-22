# Copyright 2026 STARGA, Inc.
"""No broad handler around a seam call turns a refusal into a note or an empty result (static pin, fail-closed).

A handler of ``Exception``, ``BaseException`` or no type, whose ``try`` body holds
a use that the one resolver (``tests/_pin_resolver.py``) resolves to a seam
function, must let a refusal through: its first statement is the pass-through
(``pass_refusal(exc)``, ``if is_refusal(exc): raise``, or ``raise``), or an
earlier handler of the same ``try`` names ``BlockStoreError`` or
``StoreRefused`` and raises again. Any other such handler is a row of
:data:`ROWS`, and the only reason for a row is that the branch holds a backend
whose blocks are not local files, where the factory gives no encrypted store.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _pin_resolver import Resolver, _source_module

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
SEAM = {
    "mind_mem.storage": ("corpus_store", "get_block_store", "iter_active_blocks", "iter_blocks", "get_active_blocks"),
    "mind_mem.storage.corpus_files": ("start_reader", "start_root", "corpus_files", "corpus_blocks", "reader_of"),
}
_NON_LOCAL = "the branch holds a backend whose blocks are not local files: the factory gives no encrypted store there"
#: ``(file, function, n-th broad handler on a seam call in that function)`` -> the reason. Only goes down.
ROWS: dict[tuple[str, str, int], str] = {
    ("_recall_workspace.py", "probe_block_count", 1): _NON_LOCAL,
    ("mcp/infra/workspace.py", "_check_store_backend", 0): _NON_LOCAL,
    ("mcp/tools/memory_ops.py", "_delete_from_store", 0): _NON_LOCAL,
    ("mcp/tools/memory_ops.py", "index_stats", 0): _NON_LOCAL,
    ("mcp/tools/memory_ops.py", "memory_health", 0): _NON_LOCAL,
}
_REFUSALS = {"BlockStoreError", "StoreRefused"}


def _broad(handler: ast.ExceptHandler) -> bool:
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(k is None or (isinstance(k, ast.Name) and k.id in ("Exception", "BaseException")) for k in kinds)


def _names_refusal(handler: ast.ExceptHandler) -> bool:
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    named = any(isinstance(k, ast.Name) and k.id in _REFUSALS or isinstance(k, ast.Attribute) and k.attr in _REFUSALS for k in kinds)
    return named and len(handler.body) == 1 and isinstance(handler.body[0], ast.Raise) and handler.body[0].exc is None


def _passes(body: list[ast.stmt]) -> bool:
    """The first statement after the handler's own imports lets a refusal through."""
    stmt = next((s for s in body if not isinstance(s, (ast.Import, ast.ImportFrom))), None)
    if isinstance(stmt, ast.Raise):
        return True
    if isinstance(stmt, (ast.Expr, ast.Return)) and isinstance(stmt.value, ast.Call):  # ``pass_refusal(exc)``, ``return pass_refusal(exc)``
        func = stmt.value.func
        return (func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")) == "pass_refusal"
    if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Call):  # ``if is_refusal(exc): raise`` or the refusal body of a door
        func = stmt.test.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        return name == "is_refusal" and bool(stmt.body) and isinstance(stmt.body[0], (ast.Raise, ast.Return))
    return False


def _own_nodes(node: ast.AST):
    """The nodes of a function body, without the bodies of the functions and classes defined inside it."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            yield from _own_nodes(child)


def _seam_callers() -> tuple[Resolver, dict[str, tuple[set[str], set[tuple[str, str]]]]]:
    """Per module: the local names imported from a seam function (any alias), and the pinned ``(module, name)`` set."""
    base: Resolver | None = None
    pinned: set[tuple[str, str]] = set()
    for module, names in SEAM.items():
        for name in names:
            res = Resolver(SRC, module, name) if base is None else base.pinning(module, name)
            base = base or res
            pinned |= res.pinned
    assert base is not None
    per: dict[str, tuple[set[str], set[tuple[str, str]]]] = {}
    for mod in base.paths:
        local = set()
        for node in base._from[mod]:
            src = _source_module(mod, base._is_pkg(mod), node)
            local |= {a.asname or a.name for a in node.names if (src, a.name) in pinned}
        per[mod] = (local, pinned)
    return base, per


def _calls_seam(stmts: list[ast.stmt], local: set[str], pinned: set[tuple[str, str]], refs: dict[str, str]) -> bool:
    for stmt in stmts:
        for node in [stmt, *_own_nodes(stmt)]:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in local:
                return True
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and (refs.get(func.value.id), func.attr) in pinned:
                return True
    return False


def broad_handlers() -> dict[tuple[str, str, int], bool]:
    """Every broad handler around a direct seam call: ``(file, function, n-th)`` -> True when it lets a refusal through."""
    resolver, per = _seam_callers()
    found: dict[tuple[str, str, int], bool] = {}
    for mod, tree in resolver.trees.items():
        rel = resolver.paths[mod].relative_to(SRC).as_posix()
        local, pinned = per[mod]
        refs = resolver.module_refs(mod)
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            nth = 0
            for node in _own_nodes(fn):
                if not isinstance(node, ast.Try) or not _calls_seam(node.body, local, pinned, refs):
                    continue
                for i, handler in enumerate(node.handlers):
                    if _broad(handler):
                        found[(rel, fn.name, nth)] = _passes(handler.body) or any(_names_refusal(h) for h in node.handlers[:i])
                        nth += 1
    return found


@pytest.fixture(scope="module")
def handlers():
    return broad_handlers()


def test_each_broad_handler_on_a_seam_call_lets_a_refusal_through_or_is_a_row(handlers) -> None:
    swallowing = sorted(k for k, ok in handlers.items() if not ok and k not in ROWS)
    assert swallowing == [], f"broad handlers on a seam call that can swallow a refusal: {swallowing}"


def test_each_row_is_still_a_swallowing_handler_and_the_count_only_goes_down(handlers) -> None:
    stale = sorted(k for k in ROWS if handlers.get(k, True))
    assert stale == [], f"rows that are no longer a broad handler without the pass-through: {stale}"
    assert len(ROWS) <= 5 and set(ROWS.values()) == {_NON_LOCAL}


def test_the_pin_is_not_vacuous(handlers) -> None:
    assert len(handlers) >= 25, f"only {len(handlers)} broad handlers on a seam call: the resolver looks broken"
