#!/usr/bin/env python3
"""The source scan of the package surface gate (:mod:`package_surface`).

Reads shipped Python modules and reports what they reach at run time: network
hosts in string literals, programs they start, code they execute from computed
text, encoded blobs and shell lines. It judges the forms that
``docs/supply-chain-security.md`` lists. A spawn module counts under a second
name however it is bound (assignment, annotation, walrus, tuple, default
parameter, loop variable), and a spawn module object that is used for anything
but an attribute read (stored, passed, returned) is listed as a ``dynamic@``
site. A shell line (``os.system``, ``os.popen``, ``shell=True``, ``sh -ec``, the ``*_shell`` calls) is listed by
its exact text, or as ``shell@<site>`` when the text is computed or a ``**`` mapping hides the shell flag, which no
entry can allow. A star import from a module of the table is
listed as ``star@<site>``, which no entry can allow either. The MCP tools are
read by :mod:`package_surface_tools`.
"""

from __future__ import annotations

import ast
import hashlib
import re

from package_surface_programs import STARTS, SYSTEM_SHELL, shell_line, shell_program

BLOB_LIMIT = 1024
_URL = re.compile(r"\b(?:https?|wss?|ftp)://([A-Za-z0-9.-]+)")
_BLOB = re.compile(r"[A-Za-z0-9+/=_-]+")
#: The start functions of the standard library: the one table that the run-time leg reads too.
_SUBPROCESS = {module: set(functions) for module, functions in STARTS.items() if module != "loop"}
#: Calls that reach a module by a name computed at run time.
_DYNAMIC_IMPORTS = {"__import__", "importlib.import_module", "importlib.__import__", "builtins.__import__", "__builtins__.__import__"}
#: Names whose import ``from`` a module is a second name of a computed import or of the module table.
_FROM_NAMES = {"importlib": {"import_module", "__import__"}, "builtins": {"__import__"}, "sys": {"modules"}}
#: Methods that read one entry of a mapping: ``sys.modules.get(name)``, ``globals().pop(name)``.
_MAP_READS = {"get", "pop", "setdefault", "__getitem__"}
#: Modules that start a process with no audit event (multiprocessing spawn and forkserver, fork_exec).
_SILENT = {"multiprocessing", "_posixsubprocess", "concurrent.futures.ProcessPoolExecutor", "concurrent.futures.process"}
#: Names that are the process pool however its module is reached.
_POOL = {"concurrent.futures.ProcessPoolExecutor", "concurrent.futures.process.ProcessPoolExecutor"}
#: Packages whose ``from`` imports bind a second name of a submodule or member: ``from concurrent import futures``.
_PACKAGES = {"concurrent", "concurrent.futures", "multiprocessing", "asyncio"}
#: Modules whose object, reached by a computed name, is a ``dynamic@`` site: the spawn modules and the silent ones.
_REACHED = {*_SUBPROCESS, "multiprocessing", "_posixsubprocess", "concurrent.futures", "concurrent.futures.process"}
#: Modules whose ``from`` imports bind the full dotted name: ``from ctypes import CDLL`` is ``ctypes.CDLL``.
_BOUND_FROM = {*_PACKAGES, "ctypes", "_ctypes"}
#: A star import from one of these is red: it binds names the scan cannot see.
_TABLE = {
    *_SUBPROCESS,
    "multiprocessing",
    "_posixsubprocess",
    "concurrent.futures",
    "concurrent.futures.process",
    "ctypes",
    "builtins",
    "importlib",
}
#: Calls whose result is a namespace that can hold a spawn module.
_NAMESPACES = {"globals", "locals", "vars"}
#: Native library loaders: a loaded library can start a program with no Python call at all.
_NATIVE = (
    "ctypes.CDLL",
    "ctypes.PyDLL",
    "ctypes.WinDLL",
    "ctypes.OleDLL",
    "ctypes.cdll.",
    "ctypes.pydll.",
    "ctypes.windll.",
    "_ctypes.dlopen",
)


class Scan(ast.NodeVisitor):
    """One module's network hosts, subprocess targets, dynamic exec sites and blobs."""

    def __init__(self, module: str) -> None:
        self.module, self.stack = module, [module]
        self.hosts: set[str] = set()
        self.targets: set[str] = set()
        self.dynamic: set[str] = set()
        self.blobs: set[str] = set()
        self.shells: set[str] = set()  # exact shell lines, or ``shell@<site>`` for a computed one
        self.stars: set[str] = set()
        self.from_imports: dict[str, str] = {}
        self.from_names: dict[str, str] = {}  # a name imported from a spawn module: its full dotted name
        self.modules: dict[str, str] = {}
        self.called: set[int] = set()
        self.docstrings: set[int] = set()
        self.bases: set[int] = set()  # names read as the base of an attribute
        self.bound: set[int] = set()  # names consumed by a binding to a second name

    def site(self) -> str:
        return ":".join([self.stack[0], ".".join(self.stack[1:]) or "<module>"])

    def _scope(self, node: ast.AST, name: str) -> None:
        body = getattr(node, "body", [])
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            self.docstrings.add(id(body[0].value))
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            self.docstrings.add(id(node.body[0].value))
        self.generic_visit(node)

    def _defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        """A parameter whose default is a spawn module is that module under a second name."""
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        for arg, default in zip(positional[len(positional) - len(args.defaults) :], args.defaults):
            self._bind(ast.Name(arg.arg), default)
        for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
            if kw_default is not None:
                self._bind(ast.Name(arg.arg), kw_default)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._defaults(node)
        self._scope(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._defaults(node)
        self._scope(node, node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._defaults(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope(node, node.name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] in _SILENT or alias.name in _SILENT:
                self.targets.add(f"process@{self.site()}")
            if alias.asname:
                self.modules[alias.asname] = alias.name
            else:
                head = alias.name.split(".")[0]
                self.modules[head] = head

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            full = f"{node.module}.{alias.name}"
            if str(node.module).split(".")[0] in _SILENT or full in _SILENT or str(node.module) in _SILENT or full in _POOL:
                self.targets.add(f"process@{self.site()}")
            if alias.name == "*" and str(node.module) in _TABLE:
                self.stars.add(f"star@{self.site()}")  # binds names the scan cannot see: red, whatever the list holds
            if node.module in _SUBPROCESS and alias.name == "*":
                self.from_imports.update(dict.fromkeys(_SUBPROCESS[node.module], node.module))
            elif node.module in _SUBPROCESS and alias.name in _SUBPROCESS[node.module]:
                self.from_imports[alias.asname or alias.name] = node.module
                self.from_names[alias.asname or alias.name] = full
            elif full in _SUBPROCESS or alias.name in _FROM_NAMES.get(str(node.module), ()) or node.module in _BOUND_FROM:
                self.modules[alias.asname or alias.name] = full

    def _dotted(self, node: ast.AST) -> str | None:
        """``a.b.c`` for a name or attribute chain, its head resolved through the imports."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.NamedExpr):
            head = self._dotted(node.value)
            return None if head is None else ".".join([head, *reversed(parts)])
        if not isinstance(node, ast.Name):
            return None
        parts.append(self.modules.get(node.id, node.id))
        return ".".join(reversed(parts))

    def _spawn_module(self, node: ast.AST) -> str | None:
        """The spawn module *node* evaluates to, if it is one."""
        dotted = self._dotted(node) if isinstance(node, (ast.Name, ast.Attribute, ast.NamedExpr)) else None
        return dotted if dotted in _SUBPROCESS else None

    def _bind(self, target: ast.AST, value: ast.AST) -> None:
        """Record *target* as a second name of the spawn module *value* evaluates to."""
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
            for sub_target, sub_value in zip(target.elts, value.elts):
                self._bind(sub_target, sub_value)
            return
        module = self._spawn_module(value)
        if isinstance(target, ast.Name) and module is not None:
            self.modules[target.id] = module
            self.bound.add(id(value.value if isinstance(value, ast.NamedExpr) else value))

    def _is_spawn(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in self.from_imports:
            return True
        dotted = self._dotted(node) if isinstance(node, ast.Attribute) else None
        if dotted is None:
            return False
        module, _, attr = dotted.rpartition(".")
        return attr in _SUBPROCESS.get(module, set())

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._bind(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._bind(node.target, node.value)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._bind(node.target, node.value)
        self.generic_visit(node)

    def _loop(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> None:
        if isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)):
            for element in node.iter.elts:
                self._bind(node.target, element)

    def visit_For(self, node: ast.For) -> None:
        self._loop(node)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._loop(node)
        self.generic_visit(node)

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp) -> None:
        for generator in node.generators:  # bind the loop variables before the element is read
            self._loop(generator)
        self.generic_visit(node)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.bases.add(id(node.value))
        dotted = self._dotted(node)
        if dotted in _POOL or (dotted or "").startswith("concurrent.futures.process."):
            self.targets.add(f"process@{self.site()}")  # the process pool, however its module is named
        if id(node) not in self.called and self._is_spawn(node):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn function kept for a later call
        if node.attr == "__dict__" and self._dotted(node.value) in _SUBPROCESS:
            self.targets.add(f"dynamic@{self.site()}")  # the spawn module's namespace, indexed later
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if self._is_table(node.value) and (key is None or key in _REACHED):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn module fetched from the module table or a namespace
        self.generic_visit(node)

    def _is_table(self, node: ast.AST) -> bool:
        """The module table or a namespace: ``sys.modules``, ``globals()``, ``locals()``, ``vars()``, or a copy of one."""
        if self._dotted(node) == "sys.modules":
            return True
        if isinstance(node, ast.Dict):  # {**globals()}: a copy of a namespace
            return any(k is None and self._is_table(v) for k, v in zip(node.keys, node.values))
        if not isinstance(node, ast.Call):
            return False
        if isinstance(node.func, ast.Name) and node.func.id in _NAMESPACES and not node.args:
            return True
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and len(node.args) == 1:
            return self._is_table(node.args[0])
        return isinstance(node.func, ast.Attribute) and node.func.attr == "copy" and self._is_table(node.func.value)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) not in self.called and self._is_spawn(node):
            self.targets.add(f"dynamic@{self.site()}")
        escapes = isinstance(node.ctx, ast.Load) and id(node) not in self.bases and id(node) not in self.bound
        if escapes and self.modules.get(node.id) in _SUBPROCESS:
            self.targets.add(f"dynamic@{self.site()}")  # the spawn module itself, stored, passed or returned

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        if isinstance(value, bytes) and len(value) >= BLOB_LIMIT:
            self.blobs.add(f"{self.site()}:{hashlib.sha256(value).hexdigest()[:16]}")
        if not isinstance(value, str) or id(node) in self.docstrings:
            return
        self.hosts.update(h.lower().rstrip(".") for h in _URL.findall(value))
        if len(value) >= BLOB_LIMIT and _BLOB.fullmatch(value):
            self.blobs.add(f"{self.site()}:{hashlib.sha256(value.encode()).hexdigest()[:16]}")

    def _start(self, node: ast.Call, name: str | None) -> tuple[str, ast.expr | None, list[ast.expr | None]] | None:
        """``(kind, program, argument list)`` of a call of :data:`STARTS`, None for a word that it cannot see."""
        func, args, kw = node.func, list(node.args), {k.arg: k.value for k in node.keywords if k.arg}
        if isinstance(func, ast.Attribute) and func.attr in STARTS["loop"]:
            module, attr, args = "loop", func.attr, args[1:]  # loop.subprocess_exec(protocol_factory, program, ...)
        elif self._is_spawn(func):
            full = name if not isinstance(func, ast.Name) else self.from_names.get(func.id) or f"{self.from_imports[func.id]}.{func.id}"
            module, _, attr = str(full).rpartition(".")
        else:
            return None
        kind = STARTS.get(module, {}).get(attr, "search")
        listed = lambda n: [None if isinstance(e, ast.Starred) else e for e in n.elts] if isinstance(n, (ast.List, ast.Tuple)) else [n]  # noqa: E731
        plain = [None if isinstance(a, ast.Starred) else a for a in args]
        args = args[1:] if module == "os" and attr.startswith("spawn") else args  # the mode
        first = args[0] if args else next(iter(v for k, v in kw.items() if k in {"args", "cmd", "command", "path", "argv"}), None)
        if module == "subprocess" and kind == "search":
            shell = kw.get("shell")
            for mapping in (k.value for k in node.keywords if k.arg is None):  # **{"shell": True}, or a mapping it cannot read
                if not isinstance(mapping, ast.Dict) or None in mapping.keys:
                    return "shell", ast.Constant(SYSTEM_SHELL), [None]
                shell = next((v for k, v in zip(mapping.keys, mapping.values) if isinstance(k, ast.Constant) and k.value == "shell"), shell)
            if shell is not None and not (isinstance(shell, ast.Constant) and not shell.value):
                kind = "shell"
            elif "executable" in kw:
                return "exact", kw["executable"], listed(first)
        if kind == "shell":
            return kind, ast.Constant(SYSTEM_SHELL), [ast.Constant(SYSTEM_SHELL), ast.Constant("-c"), *listed(first)]
        if module in {"asyncio", "asyncio.subprocess", "loop"}:
            return kind, plain[0] if plain else None, plain
        if module in {"subprocess", "pty"} or attr == "startfile":
            return kind, listed(first)[0], listed(first)
        rest, words = args[1:], []  # type: list[ast.expr], list[ast.expr | None]
        if attr.startswith("posix_spawn") or "v" in attr.removeprefix("exec").removeprefix("spawn"):
            words = listed(rest[0]) if rest else [None]
        else:
            words = [None if isinstance(a, ast.Starred) else a for a in (rest[:-1] if attr.endswith("e") else rest)]
        return kind, first, words

    def _words(self, nodes: list[ast.expr | None]) -> list[str | None]:
        out: list[str | None] = []
        for item in nodes:
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                out.append(item.value)
            elif (
                isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) and (item.value.id, item.attr) == ("sys", "executable")
            ):
                out.append("sys.executable")
            else:
                out.append(None)
        return out

    def _record_start(self, kind: str, given: ast.expr | None, nodes: list[ast.expr | None]) -> None:
        """A shell start by its whole argument list, a computed one as ``shell@`` or ``dynamic@``, else its program."""
        words = self._words(nodes)
        program = self._words([given])[0]
        if program is not None and kind != "shell" and len(words) == 1 and program.strip():
            program = program.split()[0]  # a command given as one string: its first word is the program
        if not program or not program.strip():
            self.targets.add(f"dynamic@{self.site()}")  # a computed start: no entry but its own site allows it
            return
        is_shell = kind == "shell" or shell_program(words, program)
        line = shell_line(words) if is_shell else None
        if is_shell is None or (is_shell and line is None):
            self.shells.add(f"shell@{self.site()}")  # computed: no entry can allow it
        elif is_shell:
            self.shells.add(str(line))
        else:
            self.targets.add(program)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        self.called.add(id(func))
        name = self._dotted(func) if isinstance(func, (ast.Name, ast.Attribute)) else None
        start = self._start(node, name)
        if start is not None:
            self._record_start(*start)
        first = node.args[0] if node.args else None
        named = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        if name is not None and any(name == n or (n.endswith(".") and name.startswith(n)) for n in _NATIVE):
            self.targets.add(f"native@{self.site()}")
        if name == "vars" and first is not None and self._dotted(first) in _SUBPROCESS:
            self.targets.add(f"dynamic@{self.site()}")
        if name in _DYNAMIC_IMPORTS and (named is None or named in _REACHED):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn module reached by a computed import
        if isinstance(func, ast.Attribute) and func.attr in _MAP_READS and self._is_table(func.value):
            if named is None or named in _REACHED:
                self.targets.add(f"dynamic@{self.site()}")  # one entry of the module table or a namespace
        if isinstance(func, ast.Attribute) and func.attr in {"__getattribute__", "__getattr__"} and self._spawn_module(func.value):
            self.targets.add(f"dynamic@{self.site()}")  # an attribute of a spawn module read by name
        if name in {"getattr", "hasattr"} and first is not None:
            self.bases.add(id(first))  # an attribute read by name: judged by the getattr rule below
        if name == "getattr" and first is not None and (self._dotted(first) or "").startswith("concurrent.futures"):
            attr = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(attr, ast.Constant) and attr.value not in {"ProcessPoolExecutor", "process"}):
                self.targets.add(f"process@{self.site()}")  # the process pool read by name
        if name == "getattr" and first is not None and self._dotted(first) in _SUBPROCESS:
            attr = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(attr, ast.Constant) and attr.value not in _SUBPROCESS[str(self._dotted(first))]):
                self.targets.add(f"dynamic@{self.site()}")
        attr = node.args[1] if name == "getattr" and len(node.args) > 1 else None
        if first is not None and attr is not None and self._dotted(first) in {"builtins", "__builtins__"}:  # an import read by name
            if not (isinstance(attr, ast.Constant) and attr.value not in {"__import__", "eval", "exec", "compile"}):
                self.targets.add(f"dynamic@{self.site()}")
        computed = bool(node.args) and not isinstance(node.args[0], ast.Constant)
        if isinstance(func, ast.Name) and func.id in {"eval", "exec", "compile"} and computed:
            self.dynamic.add(f"{func.id}@{self.site()}")
        self.generic_visit(node)
