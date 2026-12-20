#!/usr/bin/env python3
"""The source scan of the package surface gate (:mod:`package_surface`).

Reads shipped Python modules and reports what they reach at run time: network
hosts in string literals, programs they start, code they execute from computed
text, encoded blobs, and the MCP tools they register. Each class reads the
property, not one call shape: a module or function bound to a second name, a
computed import or attribute, and a registration through any spelling count.
"""

from __future__ import annotations

import ast
import hashlib
import re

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
_DYNAMIC_IMPORTS = {"__import__", "importlib.import_module"}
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
        self.from_imports: dict[str, str] = {}
        self.modules: dict[str, str] = {}
        self.called: set[int] = set()
        self.docstrings: set[int] = set()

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

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scope(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scope(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope(node, node.name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                self.modules[alias.asname] = alias.name
            else:
                head = alias.name.split(".")[0]
                self.modules[head] = head

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            full = f"{node.module}.{alias.name}"
            if node.module in _SUBPROCESS and alias.name == "*":
                self.from_imports.update(dict.fromkeys(_SUBPROCESS[node.module], node.module))
            elif node.module in _SUBPROCESS and alias.name in _SUBPROCESS[node.module]:
                self.from_imports[alias.asname or alias.name] = node.module
            elif full in _SUBPROCESS or alias.name == "import_module" and node.module == "importlib":
                self.modules[alias.asname or alias.name] = full

    def _dotted(self, node: ast.AST) -> str | None:
        """``a.b.c`` for a name or attribute chain, its head resolved through the imports."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        parts.append(self.modules.get(node.id, node.id))
        return ".".join(reversed(parts))

    def _is_spawn(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in self.from_imports:
            return True
        dotted = self._dotted(node) if isinstance(node, ast.Attribute) else None
        if dotted is None:
            return False
        module, _, attr = dotted.rpartition(".")
        return attr in _SUBPROCESS.get(module, set())

    def visit_Assign(self, node: ast.Assign) -> None:
        bound = self._dotted(node.value) if isinstance(node.value, (ast.Name, ast.Attribute)) else None
        for target in node.targets:
            if isinstance(target, ast.Name) and bound in _SUBPROCESS:
                self.modules[target.id] = str(bound)  # the spawn module under a second name
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if id(node) not in self.called and self._is_spawn(node):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn function kept for a later call
        if node.attr == "__dict__" and self._dotted(node.value) in _SUBPROCESS:
            self.targets.add(f"dynamic@{self.site()}")  # the spawn module's namespace, indexed later
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if self._dotted(node.value) == "sys.modules" and (key is None or key in _SUBPROCESS):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn module fetched from the module table
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) not in self.called and self._is_spawn(node):
            self.targets.add(f"dynamic@{self.site()}")

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        if isinstance(value, bytes) and len(value) >= BLOB_LIMIT:
            self.blobs.add(f"{self.site()}:{hashlib.sha256(value).hexdigest()[:16]}")
        if not isinstance(value, str) or id(node) in self.docstrings:
            return
        self.hosts.update(h.lower().rstrip(".") for h in _URL.findall(value))
        if len(value) >= BLOB_LIMIT and _BLOB.fullmatch(value):
            self.blobs.add(f"{self.site()}:{hashlib.sha256(value.encode()).hexdigest()[:16]}")

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        self.called.add(id(func))
        if self._is_spawn(func):
            self.targets.add(self._program(node))
        name = self._dotted(func) if isinstance(func, (ast.Name, ast.Attribute)) else None
        first = node.args[0] if node.args else None
        named = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        if name is not None and any(name == n or (n.endswith(".") and name.startswith(n)) for n in _NATIVE):
            self.targets.add(f"native@{self.site()}")
        if name == "vars" and first is not None and self._dotted(first) in _SUBPROCESS:
            self.targets.add(f"dynamic@{self.site()}")
        if name in _DYNAMIC_IMPORTS and (named is None or named in _SUBPROCESS):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn module reached by a computed import
        if name == "getattr" and first is not None and self._dotted(first) in _SUBPROCESS:
            attr = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(attr, ast.Constant) and attr.value not in _SUBPROCESS[str(self._dotted(first))]):
                self.targets.add(f"dynamic@{self.site()}")
        computed = bool(node.args) and not isinstance(node.args[0], ast.Constant)
        if isinstance(func, ast.Name) and func.id in {"eval", "exec", "compile"} and computed:
            self.dynamic.add(f"{func.id}@{self.site()}")
        self.generic_visit(node)

    def _program(self, node: ast.Call) -> str:
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg in {"args", "path", "cmd"}), None)
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
            arg = arg.elts[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
            return arg.value.split()[0]
        if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and (arg.value.id, arg.attr) == ("sys", "executable"):
            return "sys.executable"
        return f"dynamic@{self.site()}"


def _tool_name(arg: ast.AST | None, path: str, keywords: list[ast.keyword] | None = None) -> str:
    """The tool name a registration declares: a ``name=`` literal, else the function's name."""
    named = next((k.value.value for k in keywords or [] if k.arg == "name" and isinstance(k.value, ast.Constant)), None)
    if isinstance(named, str):
        return named
    if isinstance(arg, ast.Call):
        return _tool_name(arg.args[0] if arg.args else None, path, arg.keywords)
    if isinstance(arg, (ast.Name, ast.Attribute)):
        return arg.id if isinstance(arg, ast.Name) else arg.attr
    return f"dynamic@{path}"


def _registers(func: ast.AST, bound: set[str]) -> bool:
    """A call through a bound registration method or ``getattr(x, "tool")``."""
    if isinstance(func, ast.Name):
        return func.id in bound
    if isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == "getattr" and len(func.args) >= 2:
        attr = func.args[1]
        return isinstance(attr, ast.Constant) and attr.value in {"tool", "add_tool"}
    return False


def mcp_tools(files: dict[str, bytes]) -> list[str]:
    """Every MCP tool a shipped module registers, wherever it lives and however it registers.

    Forms: ``x.tool(fn)``, ``x.add_tool(fn_or_tool)``, ``x.tool(name=...)(fn)``, and the
    decorators ``@x.tool`` and ``@x.tool(...)``. A registration whose name cannot be read
    is listed as ``dynamic@<file>``, so it still changes the surface.
    """
    names: set[str] = set()
    for path, data in files.items():
        tree = ast.parse(data.decode("utf-8"), filename=path)
        bound = {  # names a registration method is kept under: ``_reg = mcp.tool``
            t.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) and node.value.attr in {"tool", "add_tool"}
            for t in node.targets
            if isinstance(t, ast.Name)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and _registers(node.func, bound):
                names.add(_tool_name(node.args[0], path, node.keywords))
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if isinstance(target, ast.Attribute) and target.attr == "tool":
                        names.add(_tool_name(ast.Name(node.name), path, dec.keywords if isinstance(dec, ast.Call) else None))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"tool", "add_tool"}:
                if node.args:
                    names.add(_tool_name(node.args[0], path, node.keywords))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and isinstance(node.func.func, ast.Attribute):
                if node.func.func.attr == "tool" and not node.func.args:
                    names.add(_tool_name(node.args[0] if node.args else None, path, node.func.keywords))
    return sorted(names)
