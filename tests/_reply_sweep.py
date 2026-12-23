# Copyright 2026 STARGA, Inc.
"""Call every registered tool and resource through the server, in a workspace that a named state changed.

The names come from the registry and the arguments from the schema of each tool, so a new tool is covered with no
edit. ``test_mcp_reply_edge.py`` reads the replies for a server path, ``test_config_value_replies.py`` for a value of
the configuration.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator

from fastmcp.exceptions import FastMCPError
from pydantic import ValidationError

from mind_mem.mcp.infra import rate_limit, reply_edge

BLOCK_ID = "D-20261221-001"


def _malformed_config(ws: str) -> None:
    config = Path(ws, "mind-mem.json")
    config.write_text(config.read_text(encoding="utf-8").rstrip().rstrip("}").rstrip() + ",\n}\n", encoding="utf-8")


def _unreadable_corpus(ws: str) -> None:
    for name in ("decisions/DECISIONS.md", "tasks/TASKS.md", "intelligence/SIGNALS.md"):
        path = Path(ws, name)
        path.unlink(missing_ok=True)
        path.mkdir()


def _damaged_binding(ws: str) -> None:
    Path(ws, ".spec_binding.json").write_text("{not json", encoding="utf-8")


def _mode_000(*names: str) -> Callable[[str], None]:
    def close(ws: str) -> None:
        for name in names:
            os.chmod(os.path.join(ws, name), 0)

    return close


#: The states that need file modes: root reads any file, and Windows has no such mode.
MODE_STATES = frozenset({"mode_000_decisions", "mode_000_signals"})
FILE_MODES_COUNT = os.name == "posix" and os.geteuid() != 0

STATES: dict[str, Callable[[str], None]] = {
    "normal": lambda ws: None,
    "malformed_config": _malformed_config,
    "unreadable_corpus": _unreadable_corpus,
    "damaged_binding": _damaged_binding,
    "missing_snapshot": lambda ws: Path(ws, "intelligence", "applied", "20260101-000000").mkdir(parents=True),
    "mode_000_decisions": _mode_000("decisions/DECISIONS.md"),
    "mode_000_signals": _mode_000("intelligence/SIGNALS.md"),
}

#: A value per argument name; any other gets one by its type.
ARGUMENTS = {
    "proposal_id": "P-20261221-001",
    "receipt_ts": "20260101-000000",
    "reason": "a probe reason",
    "rationale": "a probe rationale",
    "entity": "alpha",
    "limit": 3,
    "mode": "report",
    "metric": "modularity_q16",
    "agent": "generic",
}
PATH_WORDS = ("path", "file", "root", "repo", "fixture", "rules", "dir")


def _argument(name: str, schema: dict[str, Any]) -> Any:
    if name in ARGUMENTS:
        return ARGUMENTS[name]
    kinds = [schema.get("type")] + [part.get("type") for part in schema.get("anyOf", [])]
    if "string" in kinds:
        if any(word in name for word in PATH_WORDS):
            return "absent/probe.md"
        return BLOCK_ID if name.endswith("id") else "probe"
    for kind, value in (("integer", 1), ("number", 0.5), ("boolean", False), ("array", [BLOCK_ID]), ("object", {})):
        if kind in kinds:
            return value
    return "probe"


def replies_of(ws: str) -> Iterator[tuple[str, str]]:
    """``(name, reply text)`` of every registered tool and resource; a raised error gives its text."""
    from mind_mem.mcp.server import mcp

    async def _text(call: Any) -> list[str]:
        try:
            result = await call
        except (FastMCPError, ValidationError) as exc:  # a refusal; any other error is a fault of the server
            return [f"Error: {exc}"]
        parts = getattr(result, "contents", None) or result.content
        shown = [getattr(part, "text", None) or getattr(part, "content", "") for part in parts]
        data = getattr(result, "structured_content", None)
        return [
            *shown,
            *([json.dumps(data)] if data and list(data) != ["result"] else []),
            *([data["result"]] if data and "result" in data else []),
        ]

    for tool in asyncio.run(mcp.list_tools()):
        rate_limit._rate_limiters.clear()
        schema = tool.parameters
        needed = {name: _argument(name, schema["properties"][name]) for name in schema.get("required", [])}
        given = {name: _argument(name, found) for name, found in schema["properties"].items()}
        for arguments in (needed, needed | {"reason": given["reason"]} if "reason" in given else given):
            for text in asyncio.run(_text(mcp.call_tool(tool.name, arguments))):
                yield f"tool {tool.name}", str(text)
    uris = [str(found.uri) for found in asyncio.run(mcp.list_resources())]
    uris += [str(found.uri_template).format(entity_type="projects", query="probe") for found in asyncio.run(mcp.list_resource_templates())]
    for uri in uris:
        rate_limit._rate_limiters.clear()
        for text in asyncio.run(_text(mcp.read_resource(uri))):
            yield f"resource {uri}", str(text)


def strings_of(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from strings_of(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_of(item)


def _below_diagnostic_keys(value: Any) -> Iterator[str]:
    """Every string below a diagnostic key, at any depth: a nested ``error`` is a diagnostic value too."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from strings_of(item) if key in reply_edge.DIAGNOSTIC_KEYS else _below_diagnostic_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _below_diagnostic_keys(item)


def diagnostics_of(text: str) -> list[str]:
    """The diagnostic values of the reply *text*: a plain text that starts as an error is one."""
    try:
        reply = json.loads(text)
    except ValueError:
        return [text] if text.lstrip().lower().startswith(("error", "failed")) else []
    return list(_below_diagnostic_keys(reply))
