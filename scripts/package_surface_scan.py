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

from package_surface_programs import literal_shell

BLOB_LIMIT = 1024
_URL = re.compile(r"\b(?:https?|wss?|ftp)://([A-Za-z0-9.-]+)")
_BLOB = re.compile(r"[A-Za-z0-9+/=_-]+")
_SUBPROCESS = {
    "subprocess": {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"},
    "os": {
        "system",
        "popen",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "posix_spawn",
        "posix_spawnp",
        "startfile",
    },
    "asyncio": {"create_subprocess_exec", "create_subprocess_shell"},
    "asyncio.subprocess": {"create_subprocess_exec", "create_subprocess_shell"},
    "pty": {"spawn"},
}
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
#: Calls whose program is a shell line, with the index of that line.
_SHELL_CALLS = {
    "os.system": 0,
    "os.popen": 0,
    "subprocess.getoutput": 0,
    "subprocess.getstatusoutput": 0,
    "asyncio.create_subprocess_shell": 0,
    "asyncio.subprocess.create_subprocess_shell": 0,
}
#: Event-loop methods that start a program; the program is the argument after the protocol factory.
_LOOP_SPAWN = {"subprocess_exec", "subprocess_shell"}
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

    def _shell(self, node: ast.Call, name: str | None) -> int | None:
        """The index of the shell line of a call that runs one, else None."""
        full = self.from_names.get(name or "", name)
        if full in _SHELL_CALLS:
            return _SHELL_CALLS[full]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "subprocess_shell":
            return 1  # loop.subprocess_shell(protocol_factory, cmd)
        if not self._is_spawn(node.func):
            return None
        shell = next((k.value for k in node.keywords if k.arg == "shell"), None)
        for mapping in (k.value for k in node.keywords if k.arg is None):  # **{"shell": True}, or a mapping it cannot read
            if not isinstance(mapping, ast.Dict) or None in mapping.keys:
                return -1
            shell = next((v for k, v in zip(mapping.keys, mapping.values) if isinstance(k, ast.Constant) and k.value == "shell"), shell)
        if shell is not None and not (isinstance(shell, ast.Constant) and not shell.value):
            return 0  # shell=True, or a shell flag the scan cannot read
        return -2 if literal_shell(self._first(node)) is not None else None  # a shell with -c, read as the run time reads it

    def _first(self, node: ast.Call) -> ast.AST | None:
        return node.args[0] if node.args else next((k.value for k in node.keywords if k.arg in {"args", "cmd"}), None)

    def _shell_line(self, node: ast.Call, index: int) -> str:
        line = literal_shell(self._first(node)) if index == -2 else None
        if index < 0:  # -1: the shell flag is hidden in a mapping; -2: the line of ``sh -c``, computed or not
            return line if isinstance(line, str) else f"shell@{self.site()}"
        arg = node.args[index] if len(node.args) > index else next((k.value for k in node.keywords if k.arg in {"args", "cmd"}), None)
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
            arg = arg.elts[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
        return f"shell@{self.site()}"  # computed: no entry can allow it

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        self.called.add(id(func))
        name = self._dotted(func) if isinstance(func, (ast.Name, ast.Attribute)) else None
        shell = self._shell(node, name)
        if shell is not None:
            self.shells.add(self._shell_line(node, shell))
        elif self._is_spawn(func):
            self.targets.add(self._program(node))
        elif isinstance(func, ast.Attribute) and func.attr in _LOOP_SPAWN:
            self.targets.add(self._program(node, skip=1))  # loop.subprocess_exec(protocol_factory, program, ...)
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

    def _program(self, node: ast.Call, skip: int = 0) -> str:
        arg = node.args[skip] if len(node.args) > skip else next((k.value for k in node.keywords if k.arg in {"args", "path", "cmd"}), None)
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
            arg = arg.elts[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
            return arg.value.split()[0]
        if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and (arg.value.id, arg.attr) == ("sys", "executable"):
            return "sys.executable"
        return f"dynamic@{self.site()}"
