"""Test session plugin of the package surface gate's run-time leg.

Registered through ``pyproject.toml`` (``-p _surface_audit_plugin``), so it
loads before any test module and before the first import of ``mind_mem``. It
installs the audit hook of ``scripts/package_surface_runtime.py`` in this
process, puts the child start-up folder first on ``PYTHONPATH`` so the Python
processes the tests start install it too, and at the end of the session:

* every program start and package native load that the run executed and the
  allow-list does not declare fails the session;
* every MCP tool registered on a server object that a shipped module holds must
  be on the declared list, which catches a registration a test call made.

``MIND_MEM_SURFACE_REPORT`` names a file that receives the records seen, for
measuring which declared sites a run executes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
ALLOW_LIST = ROOT / "security" / "package-surface.json"


def _runtime() -> Any:
    loaded = sys.modules.get("package_surface_runtime")
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location("package_surface_runtime", ROOT / "scripts" / "package_surface_runtime.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["package_surface_runtime"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


runtime = _runtime()
_fd, LOG = tempfile.mkstemp(prefix="mind-mem-surface-audit-", suffix=".jsonl")
os.close(_fd)
os.environ[runtime.TESTS_ENV] = os.path.realpath(ROOT / "tests") + os.sep
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (runtime.STARTUP_DIR, os.environ.get("PYTHONPATH", "")) if p)
runtime.install(LOG)


def package_servers() -> list[Any]:
    """Every server object a loaded ``mind_mem`` module holds as a module attribute."""
    fastmcp = sys.modules.get("fastmcp")
    if fastmcp is None:
        return []
    found: dict[int, Any] = {}
    for name, module in list(sys.modules.items()):
        if not (name == "mind_mem" or name.startswith("mind_mem.")) or module is None:
            continue
        for value in list(vars(module).values()):
            if isinstance(value, fastmcp.FastMCP):
                found[id(value)] = value
    return list(found.values())


def registered_tools(servers: list[Any]) -> set[str]:
    import asyncio

    names: set[str] = set()
    for server in servers:
        try:
            tools = asyncio.run(server.list_tools(run_middleware=False))
        except TypeError:
            tools = asyncio.run(server.list_tools())
        names.update(tool.name for tool in tools)
    return names


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    records = runtime.read_log(LOG)
    allowed = json.loads(ALLOW_LIST.read_text(encoding="utf-8"))
    report = os.environ.get("MIND_MEM_SURFACE_REPORT")
    if report:
        Path(report).write_text(json.dumps(records, sort_keys=True), encoding="utf-8")
    starts = runtime.unmatched(records, allowed)
    tools = sorted(registered_tools(package_servers()) - set(allowed["mcp_tools"]))
    os.unlink(LOG)
    if not starts and not tools:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    lines = ["package surface run-time leg: undeclared program starts or tools"]
    lines += [f"  start: {entry}" for entry in starts] + [f"  tool: {name}" for name in tools]
    if reporter is not None:
        reporter.write_line("\n".join(lines), red=True)
    else:
        print("\n".join(lines), file=sys.stderr)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
