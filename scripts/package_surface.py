#!/usr/bin/env python3
"""Package surface gate: the shipped wheel and sdist may not grow unseen.

Reads a built wheel and sdist and extracts what the package declares or does at
install time and at run time:

* ``entry_points``: every console script and entry point;
* ``mcp_tools``: every MCP tool name any shipped module registers (``<x>.tool(<fn>)``,
  ``<x>.add_tool``, ``@<x>.tool`` and ``@<x>.tool(...)``);
* ``dependencies``: every runtime requirement, by name and extra;
* ``install_hooks``: the sdist's ``setup.py`` digest, its build system, any
  other top-level Python file in the sdist, ``.pth`` files and data scripts in
  the wheel;
* ``network_hosts``: every host in a URL string literal in shipped code;
* ``subprocess_targets``: every program that shipped code starts, or the call
  site when the program is not a literal;
* ``dynamic_exec``: every ``eval``/``exec``/``compile`` call site whose code is not a literal;
* ``encoded_blobs``: every base64 or hex literal of ``BLOB_LIMIT`` characters or
  more, and every bytes literal of that size;
* ``vendored``: the SHA-256 of every non-Python file shipped in the package.

The result must equal the allow-list in ``security/package-surface.json``. A
change that grows (or shrinks) the surface fails until the same change updates
the allow-list. Text files are hashed with line endings normalised, so the
result is the same on every host and checkout.

Usage::

    python3 scripts/package_surface.py --check              # build, compare, exit 1 on any difference
    python3 scripts/package_surface.py --check --dist dist  # compare already-built files
    python3 scripts/package_surface.py --write              # rewrite the allow-list
"""

from __future__ import annotations

import argparse
import ast
import configparser
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parent.parent
ALLOW_LIST = ROOT / "security" / "package-surface.json"
BLOB_LIMIT = 1024
#: Written by the release job just before the build and checked by check_built_integrity.py.
GENERATED = {"mind_mem/_integrity_manifest.json"}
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
_BUILD = (
    "import sys; sys.modules['Cython'] = None; sys.modules['Cython.Build'] = None; "
    "from setuptools import build_meta; print(build_meta.{fn}({out!r}))"
)


def _digest(data: bytes) -> str:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def build(out: Path) -> tuple[Path, Path]:
    """Build the sdist from the checkout, then the wheel from the sdist, offline."""
    run = {"check": True, "capture_output": True, "text": True, "encoding": "utf-8"}
    name = subprocess.run([sys.executable, "-c", _BUILD.format(fn="build_sdist", out=str(out))], cwd=ROOT, **run).stdout.split()[-1]  # type: ignore[call-overload]
    sdist = out / name
    unpacked = Path(tempfile.mkdtemp(dir=out))
    with tarfile.open(sdist) as tar:
        tar.extractall(unpacked, filter="data")
    top = next(p for p in unpacked.iterdir() if p.is_dir())
    name = subprocess.run([sys.executable, "-c", _BUILD.format(fn="build_wheel", out=str(out))], cwd=top, **run).stdout.split()[-1]  # type: ignore[call-overload]
    return out / name, sdist


def wheel_members(wheel: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel) as zf:
        return {n: zf.read(n) for n in zf.namelist() if not n.endswith("/")}


def sdist_members(sdist: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    with tarfile.open(sdist) as tar:
        for member in tar.getmembers():
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is not None:
                out[member.name.split("/", 1)[1] if "/" in member.name else member.name] = handle.read()
    return out


class _Scan(ast.NodeVisitor):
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
            if node.module in _SUBPROCESS and alias.name in _SUBPROCESS[node.module]:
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

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if id(node) not in self.called and self._is_spawn(node):
            self.targets.add(f"dynamic@{self.site()}")  # a spawn function kept for a later call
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


def _requirements(metadata: str) -> list[str]:
    out = set()
    for line in metadata.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        spec = line.split(":", 1)[1].strip()
        name = re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9._-]+", spec).group(0)).lower()  # type: ignore[union-attr]
        extra = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", spec)
        out.add(f"{name}[{extra.group(1)}]" if extra else name)
    return sorted(out)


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


def _mcp_tools(files: dict[str, bytes]) -> list[str]:
    """Every MCP tool a shipped module registers, wherever it lives and however it registers.

    Forms: ``x.tool(fn)``, ``x.add_tool(fn_or_tool)``, ``x.tool(name=...)(fn)``, and the
    decorators ``@x.tool`` and ``@x.tool(...)``. A registration whose name cannot be read
    is listed as ``dynamic@<file>``, so it still changes the surface.
    """
    names: set[str] = set()
    for path, data in files.items():
        for node in ast.walk(ast.parse(data.decode("utf-8"), filename=path)):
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


def surface(wheel: Path, sdist: Path) -> dict[str, Any]:
    wm, sm = wheel_members(wheel), sdist_members(sdist)
    dist_info = next(n.split("/")[0] for n in wm if n.split("/")[0].endswith(".dist-info"))
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read_string(wm.get(f"{dist_info}/entry_points.txt", b"").decode("utf-8"))
    entry_points = sorted(f"{g}:{k} = {v}" for g in parser.sections() for k, v in parser.items(g))
    code = {n: d for n, d in wm.items() if n.startswith("mind_mem/") and n.endswith(".py")}
    hosts, targets, dynamic, blobs = set(), set(), set(), set()
    for path, data in sorted(code.items()):
        scan = _Scan(path[:-3].replace("/", "."))
        scan.visit(ast.parse(data.decode("utf-8"), filename=path))
        hosts |= scan.hosts
        targets |= scan.targets
        dynamic |= scan.dynamic
        blobs |= scan.blobs
    pyproject = tomllib.loads(sm["pyproject.toml"].decode("utf-8"))
    hooks = {
        "sdist_setup_py_sha256": _digest(sm["setup.py"]) if "setup.py" in sm else None,
        "sdist_top_level_python": sorted(n for n in sm if "/" not in n and n.endswith(".py")),
        "build_system": pyproject.get("build-system", {}),
        "wheel_pth_files": sorted(n for n in wm if n.endswith(".pth")),
        "wheel_data_scripts": sorted(n for n in wm if ".data/scripts/" in n),
    }
    vendored = {n: _digest(d) for n, d in sorted(wm.items()) if n.startswith("mind_mem/") and not n.endswith(".py") and n not in GENERATED}
    return {
        "entry_points": entry_points,
        "mcp_tools": _mcp_tools(code),
        "dependencies": _requirements(wm[f"{dist_info}/METADATA"].decode("utf-8")),
        "install_hooks": hooks,
        "network_hosts": sorted(hosts),
        "subprocess_targets": sorted(targets),
        "dynamic_exec": sorted(dynamic),
        "encoded_blobs": sorted(blobs),
        "vendored": vendored,
    }


def compare(found: dict[str, Any], allowed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per check class, what the build has that the allow-list lacks, and the reverse."""
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(found) | set(allowed)):
        have, want = found.get(key), allowed.get(key)
        if have == want:
            continue
        if isinstance(have, list) and isinstance(want, list):
            out[key] = {"added": sorted(set(have) - set(want)), "removed": sorted(set(want) - set(have))}
        elif isinstance(have, dict) and isinstance(want, dict):
            out[key] = {"changed": sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))}
        else:
            out[key] = {"found": have, "allowed": want}
    return out


def _artifacts(dist: Path | None, tmp: Path) -> tuple[Path, Path]:
    if dist is None:
        return build(tmp)
    wheels, sdists = sorted(dist.glob("mind_mem-*.whl")), sorted(dist.glob("mind_mem-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"expected one wheel and one sdist in {dist}")
    return wheels[0], sdists[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("--dist", type=Path, help="directory holding one built wheel and one sdist")
    parser.add_argument("--allow-list", type=Path, default=ALLOW_LIST)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="package-surface-") as tmp:
        found = surface(*_artifacts(args.dist, Path(tmp)))
    if args.write:
        args.allow_list.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.allow_list}")
        return 0
    diff = compare(found, json.loads(args.allow_list.read_text(encoding="utf-8")))
    stream = io.StringIO()
    json.dump(diff, stream, indent=2, sort_keys=True)
    print(stream.getvalue() if diff else "package surface: matches the allow-list")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
