# Copyright 2026 STARGA, Inc.
"""MCP behaviour hints on every tool, derived from the ACL classification.

The four hints (``readOnlyHint``, ``destructiveHint``, ``idempotentHint``,
``openWorldHint``) are computed from the same sets the ACL gate enforces, so
the two cannot disagree:

* an admin-scope tool (``ADMIN_TOOLS``) changes shared state: not read-only,
  destructive, not idempotent;
* a user-scope tool with a write mode or a staging write
  (``WRITE_GATED_TOOLS``) writes: not read-only, not destructive (its write is
  staged or gated), not idempotent;
* every other user-scope tool (``USER_TOOLS``) reads: read-only, idempotent;
* no tool is open-world: every tool acts on the local workspace, and a model
  backend a tool may call is one the operator configured.

The hints ride on ``tools/list`` only while ``v4.agent_ergonomics`` is on
(see :mod:`mind_mem.ergonomics.hooks`); off, the listing is the one this build
had without them.
"""

from __future__ import annotations

from typing import Any


def hints_for(name: str) -> dict[str, bool]:
    """The four hints for tool *name*. Raises ``KeyError`` for a tool the ACL does not classify."""
    from ..mcp.infra.acl import ADMIN_TOOLS, USER_TOOLS, WRITE_GATED_TOOLS

    if name in ADMIN_TOOLS:
        return {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False}
    if name not in USER_TOOLS:
        raise KeyError(f"tool {name!r} has no ACL class")
    if name in WRITE_GATED_TOOLS:
        return {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}
    return {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def annotate(tools: list[Any]) -> list[Any]:
    """Copies of *tools* carrying their hints; a tool with no ACL class is left as it is."""
    from mcp.types import ToolAnnotations

    out = []
    for tool in tools:
        try:
            hints = hints_for(tool.name)
        except KeyError:
            out.append(tool)
            continue
        base = tool.annotations.model_dump(exclude_none=True, by_alias=True) if tool.annotations else {}
        out.append(tool.model_copy(update={"annotations": ToolAnnotations(**{**base, **hints})}))
    return out
