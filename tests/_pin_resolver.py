# Copyright 2026 STARGA, Inc.
"""The name resolver of the store pins: where the package refers to one pinned object, by any name.

A name is resolved by module and name: ``from X import a as b`` binds ``b`` in
this module only when ``a`` is pinned in the module ``X`` (each import is
followed to its source module in the package). A module-level binding of a
pinned value (an assignment, also inside a conditional expression, a tuple, a
dict or list value; a star import; a re-export; a subclass) pins the bound name
in that module, to a fixpoint. A hit is any other use of a pinned name: a call,
a use as a value (also a default argument), an import of it, a local ``def`` or
``class`` with the pinned name, and a string constant equal to it (so
``getattr(m, "X")``, ``vars(m)["X"]``, ``globals()["X"]`` and ``attrgetter("X")``).
A ``getattr`` with a computed name, ``vars()``, ``__dict__`` and
``import_module`` with a computed name are hits when the receiver is a module
that binds a pinned name. A module receiver is: a name bound to a module by an
import, or by an assignment anywhere in the module whose value is a module
receiver (plain, in a conditional, a ``BoolOp``, a tuple, list, set or dict
value; to a fixpoint, and through ``from X import m`` of such a name); a
subscript of such a name (``D["k"]`` after ``D = {"k": block_parser}``);
``import_module("X")`` (the module ``X``); ``__import__("X.y")`` (the top
package ``X``, as Python returns it, or ``X.y`` with a non-empty ``fromlist``);
``sys.modules[...]`` and ``sys.modules.get(...)`` with a constant name; and an
attribute chain of a module receiver that names a submodule (``mind_mem.block_parser``
after ``import mind_mem``, ``pk = mind_mem`` or ``__import__("mind_mem.block_parser")``;
also inside a function). ``type(e)(...)`` and ``e.__class__(...)`` are found
everywhere (see :func:`reflective_calls`). Not followed: a module stored in an
attribute (``self.m = block_parser``) or returned by a function. No AST walk sees
every form; the run-time pins of the entry sweep cover the rest.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterable
from pathlib import Path

_CHECKS = frozenset({"isinstance", "issubclass"})


def module_name(src: Path, path: Path) -> str:
    parts = path.relative_to(src).with_suffix("").parts
    return ".".join(("mind_mem", *(parts[:-1] if parts[-1] == "__init__" else parts)))


def _source_module(mod: str, is_pkg: bool, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


class Resolver:
    """The pinned names of one object (*module*, *name*) across the package under *src*."""

    def __init__(self, src: Path, module: str, name: str, *, exempt_checks: bool = False) -> None:
        self.src = src
        self.paths = {module_name(src, p): p for p in sorted(src.rglob("*.py")) if "__pycache__" not in p.parts}
        self.trees = {m: ast.parse(p.read_text(encoding="utf-8")) for m, p in self.paths.items()}
        self.root_name = name
        self.exempt_checks = exempt_checks
        self.root_module = module
        self.pinned: set[tuple[str, str]] = {(module, name)}
        self._refs: dict[str, dict[str, frozenset[str]]] = {}
        self._nodes = {m: list(ast.walk(t)) for m, t in self.trees.items()}
        self._assign = {m: [pair for node in nodes for pair in _assignments(node)] for m, nodes in self._nodes.items()}
        self._from = {m: [n for n in nodes if isinstance(n, ast.ImportFrom)] for m, nodes in self._nodes.items()}
        self._classes = {m: [n for n in nodes if isinstance(n, ast.ClassDef) and n.bases] for m, nodes in self._nodes.items()}
        self._dynamic = {m: any(_dynamic_lookup(n, m) for n in nodes) for m, nodes in self._nodes.items()}
        self._fixpoint()

    def pinning(self, module: str, name: str) -> Resolver:
        """A resolver of another object (*module*, *name*) on the same parsed package (no second parse)."""
        other = object.__new__(Resolver)
        other.__dict__.update(self.__dict__)
        other.root_module, other.root_name = module, name
        other.pinned, other._refs = {(module, name)}, {}
        other._fixpoint()
        return other

    # -- binding -------------------------------------------------------
    def _is_pkg(self, mod: str) -> bool:
        return self.paths[mod].name == "__init__.py" if mod in self.paths else False

    def module_refs(self, mod: str) -> dict[str, frozenset[str]]:
        """Local names of *mod* bound to modules of the package: ``import X as y``, ``from P import sub``, and an
        assignment of a module receiver (``m = block_parser``, ``m = a if x else b``, ``D = {"k": block_parser}``)."""
        if mod in self._refs:
            return self._refs[mod]
        refs: dict[str, frozenset[str]] = self._refs.setdefault(mod, {})  # set first: an import cycle ends here
        for node in self._nodes[mod]:
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in self.paths:
                        _bind(refs, a.asname or a.name.split(".")[0], {a.name if a.asname else a.name.split(".")[0]})
            elif isinstance(node, ast.ImportFrom):
                base = _source_module(mod, self._is_pkg(mod), node)
                for a in node.names:
                    if f"{base}.{a.name}" in self.paths:
                        _bind(refs, a.asname or a.name, {f"{base}.{a.name}"})
                    elif base in self.paths and base != mod and (exported := self.module_refs(base).get(a.name)):
                        _bind(refs, a.asname or a.name, exported)  # a module alias of another module of the package
        grown = True
        while grown:  # assignment aliases of a module, to a fixpoint (``n = m`` after ``m = block_parser``)
            grown = False
            for target, value in self._assign[mod]:
                found = _value_modules(value, refs, mod, self.paths)
                if found and not found <= refs.get(target, frozenset()):
                    _bind(refs, target, found)
                    grown = True
        return refs

    def binds(self, mod: str) -> set[str]:
        return {n for m, n in self.pinned if m == mod}

    def local_names(self, mod: str) -> set[str]:
        """Every name of *mod* bound to the pinned object (imports, aliases anywhere in the module)."""
        names = set(self.binds(mod))
        for node in self._from[mod]:
            base = _source_module(mod, self._is_pkg(mod), node)
            for a in node.names:
                if a.name == "*":
                    names |= self.binds(base)
                elif (base, a.name) in self.pinned:
                    names.add(a.asname or a.name)
        refs = self.module_refs(mod)
        if not names and not self._dynamic[mod] and not _reaches((t for ts in refs.values() for t in ts), self.binds_any):
            return names  # nothing of this module can refer to the object
        grown = True
        while grown:
            grown = False
            for target, value in self._assign[mod]:
                if target not in names and self.refers(mod, value, names):
                    names.add(target)
                    grown = True
            for node in self._classes[mod]:
                if node.name not in names and any(self.refers(mod, b, names) for b in node.bases):
                    names.add(node.name)
                    grown = True
        return names

    @property
    def binds_any(self) -> set[str]:
        return {m for m, _n in self.pinned}

    def _fixpoint(self) -> None:
        while True:
            before = set(self.pinned)
            for mod, tree in self.trees.items():
                names = self.local_names(mod)
                for node in tree.body:  # module-level bindings re-export the object
                    bound = {t for t, _v in _assignments(node)} | ({node.name} if isinstance(node, ast.ClassDef) else set())
                    if isinstance(node, ast.ImportFrom):
                        bound |= {a.asname or a.name for a in node.names}
                    self.pinned |= {(mod, n) for n in bound & names}
            if self.pinned == before:
                return

    def refers(self, mod: str, node: ast.AST, names: set[str]) -> bool:
        """True when *node* contains a reference to the pinned object."""
        refs = self.module_refs(mod)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in names:
                return True
            if isinstance(sub, ast.Attribute) and (targets := _receiver_module(sub.value, refs, mod, self.paths)):
                if any((t, sub.attr) in self.pinned for t in targets):
                    return True
        return False

    # -- hits ----------------------------------------------------------
    def hits(self, mod: str) -> list[tuple[int, str]]:
        """``(line, enclosing function)`` of each use of the pinned object in *mod*."""
        tree, names, refs = self.trees[mod], self.local_names(mod), self.module_refs(mod)
        strings = {self.root_name}  # an alias name (``read``) as a string is not the object
        binding_mods = {m for m, _n in self.pinned}
        exempt = _exempt(tree) if self.exempt_checks else set()
        home = mod == self.root_module  # the module that defines the object: its definition and its __all__ are not uses
        out: set[tuple[int, str]] = set()
        for fn, node in _walk_with_function(tree):
            if id(node) in exempt:
                continue
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Name) and node.id in names:
                out.add((line, fn))
            elif isinstance(node, ast.Attribute) and (targets := _receiver_module(node.value, refs, mod, self.paths)):
                if any((t, node.attr) in self.pinned for t in targets) or (node.attr == "__dict__" and targets & binding_mods):
                    out.add((line, fn))
            elif isinstance(node, ast.ImportFrom) and not self.exempt_checks and any((a.asname or a.name) in names for a in node.names):
                out.add((line, fn))  # an import of the reader binds it for a use; a check of the class needs its import
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == self.root_name and not home:
                out.add((line, fn))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in strings and not home:
                out.add((line, fn))
            elif isinstance(node, ast.Call) and self._computed_lookup(node, refs, binding_mods, mod):
                out.add((line, fn))
        return sorted(out)

    def _computed_lookup(self, node: ast.Call, refs: dict[str, frozenset[str]], binding_mods: set[str], mod: str) -> bool:
        func = node.func
        fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if fname == "import_module":
            return bool(node.args) and not isinstance(node.args[0], ast.Constant)
        if fname in ("vars", "globals") and not node.args:
            return mod in binding_mods
        if fname in ("getattr", "vars") and node.args:
            is_module = bool(_receiver_module(node.args[0], refs, mod, self.paths) & binding_mods)
            computed = fname == "vars" or (len(node.args) > 1 and not isinstance(node.args[1], ast.Constant))
            return is_module and computed
        return False


def _bind(refs: dict[str, frozenset[str]], name: str, modules: Iterable[str]) -> None:
    refs[name] = refs.get(name, frozenset()) | frozenset(modules)


def _value_modules(node: ast.AST, refs: dict[str, frozenset[str]], mod: str, modules: Collection[str]) -> frozenset[str]:
    """The package modules that a value can be: a module receiver, or one inside a conditional, a ``BoolOp``,
    a tuple, list or set, a dict value, a starred item or a walrus. A call result (other than an import) is not one."""
    if isinstance(node, ast.IfExp):
        return _value_modules(node.body, refs, mod, modules) | _value_modules(node.orelse, refs, mod, modules)
    if isinstance(node, (ast.BoolOp, ast.Dict, ast.Tuple, ast.List, ast.Set)):
        items = node.values if isinstance(node, (ast.BoolOp, ast.Dict)) else node.elts
        return frozenset(t for item in items if item is not None for t in _value_modules(item, refs, mod, modules))
    if isinstance(node, (ast.Starred, ast.NamedExpr)):
        return _value_modules(node.value, refs, mod, modules)
    return _receiver_module(node, refs, mod, modules)


def _receiver_module(node: ast.AST, refs: dict[str, frozenset[str]], mod: str, modules: Collection[str]) -> frozenset[str]:
    """The package modules that *node* can be: a name bound to a module (see :meth:`Resolver.module_refs`), a
    subscript of one (a module in a dict or list), an attribute of a module that names one of its *modules*
    (``mind_mem.block_parser`` after ``import mind_mem``), ``sys.modules[...]``, ``import_module("X")`` (``X``; a
    relative name is taken from *mod*'s package) or ``__import__`` with a constant name (see :func:`_dunder_import`).
    Empty otherwise."""
    if isinstance(node, ast.Name):
        return refs.get(node.id, frozenset())
    if isinstance(node, ast.Attribute):
        bases = _receiver_module(node.value, refs, mod, modules)
        return frozenset(f"{b}.{node.attr}" for b in bases if f"{b}.{node.attr}" in modules)
    if key := _modules_lookup(node):
        return frozenset({key})
    if isinstance(node, ast.Subscript):
        return _receiver_module(node.value, refs, mod, modules)
    if not (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)):
        return frozenset()
    func = node.func
    fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    name = node.args[0].value
    if not isinstance(name, str) or fname not in ("import_module", "__import__"):
        return frozenset()
    if fname == "__import__":
        return frozenset({_dunder_import(node, name, mod)})
    if name.startswith("."):
        base = mod.split(".")[:-1]
        dots = len(name) - len(name.lstrip("."))
        name = ".".join([*base[: len(base) - (dots - 1)], name.lstrip(".")])
    return frozenset({name})


def _dunder_import(node: ast.Call, name: str, mod: str) -> str:
    """The module that ``__import__(name, globals, locals, fromlist, level)`` returns: with an empty ``fromlist``
    the top package of *name* (``mind_mem`` for ``"mind_mem.block_parser"``), else the named module itself.
    A ``level`` above 0 is taken from *mod*'s package. A ``fromlist`` that is not a constant counts as non-empty."""
    kw = {k.arg: k.value for k in node.keywords if k.arg}
    fromlist = node.args[3] if len(node.args) > 3 else kw.get("fromlist")
    level = node.args[4] if len(node.args) > 4 else kw.get("level")
    empty = fromlist is None or (isinstance(fromlist, (ast.List, ast.Tuple)) and not fromlist.elts)
    empty = empty or (isinstance(fromlist, ast.Constant) and not fromlist.value)
    depth = level.value if isinstance(level, ast.Constant) and isinstance(level.value, int) else 0
    base = mod.split(".")[: len(mod.split(".")) - depth] if depth else []
    return ".".join([*base, name.split(".")[0] if empty else name]) if name or not base else ".".join(base)


def _reaches(targets: Iterable[str], binding_mods: set[str]) -> bool:
    """True when a module name of *targets* is a module that binds the object or a package above one."""
    return any(b == t or b.startswith(t + ".") for t in targets for b in binding_mods)


def _dynamic_lookup(node: ast.AST, mod: str) -> bool:
    """True for ``sys.modules[...]``, ``sys.modules.get(...)``, ``import_module`` or ``__import__`` with a constant name."""
    return bool(_modules_lookup(node) or (isinstance(node, ast.Call) and _receiver_module(node, {}, mod, ())))


def _is_modules(node: ast.AST) -> bool:
    """``sys.modules`` (any receiver's ``.modules``) or a bare ``modules`` (``from sys import modules``)."""
    return (isinstance(node, ast.Attribute) and node.attr == "modules") or (isinstance(node, ast.Name) and node.id == "modules")


def _modules_lookup(node: ast.AST) -> str:
    """The module name of ``sys.modules["X"]`` or ``sys.modules.get("X")`` with a constant name; empty otherwise."""
    if isinstance(node, ast.Subscript) and _is_modules(node.value):
        key = node.slice
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
        key = node.args[0] if _is_modules(node.func.value) else None
    else:
        return ""
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else ""


def _assignments(node: ast.AST) -> Iterable[tuple[str, ast.AST]]:
    """``(bound name, value)`` of an assignment, each name of a tuple target, and each default argument."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    yield sub.id, node.value
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        for arg, default in zip(positional[len(positional) - len(args.defaults) :], args.defaults):
            yield arg.arg, default
        for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
            if kw_default is not None:
                yield arg.arg, kw_default


def _exempt(tree: ast.AST) -> set[int]:
    """ids of the nodes inside an isinstance/issubclass check or a type annotation."""
    out: set[int] = set()
    for node in ast.walk(tree):
        roots: list[ast.AST] = []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CHECKS:
            roots = node.args[1:]
        elif isinstance(node, ast.AnnAssign):
            roots = [node.annotation]
        elif isinstance(node, ast.arg) and node.annotation is not None:
            roots = [node.annotation]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            roots = [node.returns]
        for root in roots:
            out.update(id(sub) for sub in ast.walk(root))
    return out


def _walk_with_function(tree: ast.AST, fn: str = "<module>") -> Iterable[tuple[str, ast.AST]]:
    for child in ast.iter_child_nodes(tree):
        yield fn, child
        inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
        yield from _walk_with_function(child, inner)


def reflective_calls(src: Path) -> set[tuple[str, str, str]]:
    """``(file, function, call text)`` of every ``type(e)(...)`` and ``e.__class__(...)`` call under *src*."""
    out = set()
    for path in sorted(src.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for fn, node in _walk_with_function(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            by_type = isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == "type" and len(func.args) == 1
            if by_type or (isinstance(func, ast.Attribute) and func.attr == "__class__"):
                out.add((path.relative_to(src).as_posix(), fn, ast.unparse(func)))
    return out


def violations(src: Path, module: str, name: str, allowed_files: frozenset[str], allowed_rows: frozenset[tuple[str, str]], **kw) -> dict:
    """``{file: [(line, function), ...]}`` of each hit outside the allowed files and ``(file, function)`` rows."""
    resolver = Resolver(src, module, name, **kw)
    found = {}
    for mod, path in resolver.paths.items():
        rel = path.relative_to(src).as_posix()
        if rel in allowed_files:
            continue
        hits = [(line, fn) for line, fn in resolver.hits(mod) if (rel, fn) not in allowed_rows]
        if hits:
            found[rel] = hits
    return found
