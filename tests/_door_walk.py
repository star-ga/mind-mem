"""The call-graph walk that finds every staging and approval door of the package.

A function is an edge source for every name it calls or references:
a direct call, a call through ``.__wrapped__`` (the undecorated tool body),
a function passed as a value (``functools.partial``, a callback, a dispatch
table), and the literal name of a ``getattr``. A module-level assignment is
a node too, so a function that reads a module dispatch table reaches what
the table holds. The walk is by name: an over-approximation.
"""

from __future__ import annotations

import ast
import asyncio
import functools
from pathlib import Path
from typing import Iterable

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
SEEDS = frozenset({"stage_proposal_block", "stamp_graph_proposer", "stage_relation_signals"})
APPROVAL_SEEDS = frozenset({"approval_refusal", "require_approval", "graph_approval_refusal"})
_LOOKUPS = frozenset({"getattr", "attrgetter", "methodcaller"})
_PARTIALS = frozenset({"partial", "partialmethod"})


def callee_name(node: ast.AST) -> str:
    """The name an expression refers to, with every ``.__wrapped__`` step removed."""
    while isinstance(node, ast.Subscript) or isinstance(node, ast.Attribute) and node.attr == "__wrapped__":
        node = node.value  # TABLE[key](...) reaches what TABLE holds
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _local_names(root: ast.AST) -> set[str]:
    """Names *root* binds itself (parameters and assignment targets); an import is not one."""
    names = {a.arg for a in ast.walk(root) if isinstance(a, ast.arg)}
    return names | {n.id for n in ast.walk(root) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _value_refs(node: ast.AST, local: frozenset[str] = frozenset()) -> set[str]:
    """The function names an expression holds as a value (an alias, a dispatch table entry, a partial)."""
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = callee_name(node)
        return set() if isinstance(node, ast.Name) and name in local else {name}
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*(_value_refs(e, local) for e in node.elts))
    if isinstance(node, ast.Dict):
        return set().union(*(_value_refs(v, local) for v in node.values))
    if isinstance(node, ast.IfExp):
        return _value_refs(node.body, local) | _value_refs(node.orelse, local)
    return set()


def _call_refs(call: ast.Call, local: frozenset[str]) -> set[str]:
    """What one call reaches: its callee (through ``.__wrapped__``), a partial target, a literal lookup."""
    name = callee_name(call.func)
    refs = {name}
    if name in _PARTIALS and call.args:
        refs |= _value_refs(call.args[0], local)
    if name in _LOOKUPS:
        refs.update(a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    return refs


def _refs(root: ast.AST, tables: frozenset[str] = frozenset()) -> set[str]:
    """Every name the calls of *root* reach, a module table it reads, and what a local alias is bound to."""
    local = frozenset(_local_names(root))
    refs: set[str] = set()
    for sub in ast.walk(root):
        if isinstance(sub, ast.Name) and sub.id in tables and sub.id not in local:
            refs.add(sub.id)  # TABLE.get(key)(...) reaches what TABLE holds
        elif isinstance(sub, ast.Call):
            refs |= _call_refs(sub, local)
        elif isinstance(sub, ast.Assign) and any(isinstance(t, ast.Name) for t in sub.targets):
            refs |= _value_refs(sub.value, local)  # handler = governance.approve_apply.__wrapped__
    refs.discard("")
    return refs


def _module_tables(tree: ast.Module) -> dict[str, set[str]]:
    """Module-level names bound to function references (aliases, dispatch tables) -> what they hold."""
    tables: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            held = _value_refs(stmt.value) | _refs(stmt.value)
            for target in targets:
                if isinstance(target, ast.Name) and held:
                    tables.setdefault(target.id, set()).update(held)
    return tables


def call_map_of(trees: Iterable[ast.Module]) -> dict[str, frozenset[str]]:
    """Function (or module-level table) -> the names it calls or references."""
    trees = tuple(trees)
    calls: dict[str, set[str]] = {}
    for tree in trees:
        for name, held in _module_tables(tree).items():
            calls.setdefault(name, set()).update(held)
    tables = frozenset(calls)
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls.setdefault(node.name, set()).update(_refs(node, tables))
    return {name: frozenset(refs - {name}) for name, refs in calls.items()}


def reach_of(calls: dict[str, frozenset[str]], seeds: frozenset[str]) -> frozenset[str]:
    """Every name in *calls* that reaches a seed through its edges."""
    reach = set(seeds)
    grew = True
    while grew:
        grew = False
        for name, refs in calls.items():
            if name not in reach and refs & reach:
                reach.add(name)
                grew = True
    return frozenset(reach)


@functools.lru_cache(maxsize=None)
def package_modules() -> tuple[tuple[str, ast.Module], ...]:
    """``(path relative to the package, parsed module)`` for every module (parsed once per run)."""
    return tuple((p.relative_to(SRC).as_posix(), ast.parse(p.read_text(encoding="utf-8"))) for p in sorted(SRC.rglob("*.py")))


def package_trees() -> tuple[ast.Module, ...]:
    return tuple(tree for _rel, tree in package_modules())


@functools.lru_cache(maxsize=None)
def call_map() -> dict[str, frozenset[str]]:
    return call_map_of(package_trees())


@functools.lru_cache(maxsize=None)
def staging_names(seeds: frozenset[str] = SEEDS) -> frozenset[str]:
    """Every function name in the package that can reach a seed."""
    return reach_of(call_map(), seeds)


@functools.lru_cache(maxsize=None)
def registered() -> frozenset[str]:
    from mind_mem.mcp.server import mcp

    return frozenset(tool.name for tool in asyncio.run(mcp.list_tools()))


def dynamic_lookups(tree: ast.Module) -> list[tuple[str, int]]:
    """``(function, line)`` of each name lookup the walk cannot read: a ``getattr`` or import by a computed name."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or len(sub.args) < 1:
                continue
            name = callee_name(sub.func)
            arg = sub.args[1] if name == "getattr" and len(sub.args) > 1 else sub.args[0]
            computed = not (isinstance(arg, ast.Constant) and isinstance(arg.value, str))
            if computed and (name == "getattr" and len(sub.args) > 1 or name in ("import_module", "__import__")):
                found.append((node.name, sub.lineno))
    return found


def held_doors(reach: frozenset[str], modules: Iterable[tuple[str, ast.Module]] = ()) -> set[tuple[str, str, str]]:
    """``(module, function, door)`` where a function holds a door of *reach* as a value it does not call.

    A door passed as a callback or a handler is a call the walk cannot
    follow from the holder: each one needs a reviewed reason.
    """
    modules = tuple(modules) or package_modules()
    calls = call_map_of(tree for _rel, tree in modules)
    found: set[tuple[str, str, str]] = set()
    for rel, tree in modules:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            local = frozenset(_local_names(node))
            for sub in ast.walk(node):
                held: list[ast.AST] = []
                if isinstance(sub, ast.Call):
                    held = [*sub.args, *(k.value for k in sub.keywords)]
                elif isinstance(sub, (ast.Return, ast.Assign)) and sub.value is not None:
                    held = [sub.value]
                elif isinstance(sub, ast.Dict):
                    held = [v for v in sub.values if v is not None]
                for value in held:
                    for name in _value_refs(value, local) & reach - calls.get(node.name, frozenset()):
                        found.add((rel, node.name, name))
    return found
