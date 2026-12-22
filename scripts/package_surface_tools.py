#!/usr/bin/env python3
"""The MCP tool scan of the package surface gate (:mod:`package_surface`).

Lists every MCP tool name that a shipped module registers, wherever the module
is and however the registration is spelled. The run-time leg also lists the
tools that a built wheel's server objects hold once every module is imported.
"""

from __future__ import annotations

import ast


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
        bound = {  # names a registration method is kept under: ``_reg = mcp.tool``, ``_reg: Any = mcp.tool``
            t.id
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Attribute)
            and node.value.attr in {"tool", "add_tool"}
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(t, ast.Name)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and _registers(node.func, bound):
                names.add(_tool_name(node.args[0], path, node.keywords))
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if isinstance(target, ast.Attribute) and target.attr == "tool" or isinstance(target, ast.Name) and target.id in bound:
                        names.add(_tool_name(ast.Name(node.name), path, dec.keywords if isinstance(dec, ast.Call) else None))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"tool", "add_tool"}:
                if node.args:
                    names.add(_tool_name(node.args[0], path, node.keywords))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and isinstance(node.func.func, ast.Attribute):
                if node.func.func.attr == "tool" and not node.func.args:
                    names.add(_tool_name(node.args[0] if node.args else None, path, node.func.keywords))
    return sorted(names)
