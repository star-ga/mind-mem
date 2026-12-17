"""Tier-filtered ``consolidate`` MCP tool (dry run).

Wraps :func:`plan_consolidation` and keeps only the blocks of one memory
tier. Read-only: it never creates or writes ``intelligence/tiers.db``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from ..infra.observability import mcp_tool_observe
from ..infra.workspace import _workspace
from ._helpers import get_logger
from .consolidation import plan_consolidation

_log = get_logger("mcp_server")

_PLAN_LISTS = ("mark", "archive", "forget")
#: A block with no tier record is a fresh one: WORKING.
_UNTRACKED_TIER = 1


def _stored_tier(raw: object) -> int:
    """A stored tier value; anything but an integer makes the whole store unreadable (no partial filter)."""
    if not isinstance(raw, int):  # sqlite3 gives int, float, str, bytes or None, never bool
        raise ValueError(f"tier value {raw!r} is not an integer")
    return raw


def _tier_of_blocks(ws: str) -> dict[str, int]:
    """Tier value per tracked block, read-only; ``{}`` when no tier store exists."""
    path = os.path.join(ws, "intelligence", "tiers.db")
    if not os.path.isfile(path):
        return {}
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30.0)
        try:
            return {row[0]: _stored_tier(row[1]) for row in conn.execute("SELECT id, tier FROM block_tiers")}
        finally:
            conn.close()
    except (sqlite3.Error, ValueError) as exc:
        _log.warning("consolidation_tiers_unreadable", path=path, error=str(exc))
        return {}


def _parse_tier(tier: str) -> int | None:
    from mind_mem.memory_tiers import MemoryTier

    try:
        return int(MemoryTier[tier.strip().upper()])
    except KeyError:
        return None


def _filter_plan(plan: dict[str, Any], tiers: dict[str, int], wanted: int) -> dict[str, Any]:
    kept = {key: [bid for bid in plan[key] if tiers.get(bid, _UNTRACKED_TIER) == wanted] for key in _PLAN_LISTS}
    return {**kept, "total": sum(len(ids) for ids in kept.values())}


@mcp_tool_observe
def consolidate(
    tier: str = "",
    importance_threshold: float = 0.25,
    stale_days: int = 14,
    archive_after_days: int = 60,
    grace_days: int = 30,
) -> str:
    """Dry-run consolidation limited to one memory tier.

    ``tier`` is ``working``, ``shared``, ``long_term`` or ``verified``; a block
    with no tier record counts as ``working``. Empty means no filter: the JSON
    is byte-for-byte what ``plan_consolidation`` returns.
    """
    base: str = plan_consolidation(
        importance_threshold=importance_threshold,
        stale_days=stale_days,
        archive_after_days=archive_after_days,
        grace_days=grace_days,
    )
    if not tier:
        return base
    from mind_mem.memory_tiers import MemoryTier

    wanted = _parse_tier(tier)
    if wanted is None:
        return json.dumps({"error": f"unknown tier {tier!r}; expected one of {[t.name.lower() for t in MemoryTier]}"})
    payload = json.loads(base)
    if payload.get("plan") is None:
        return base
    payload["plan"] = _filter_plan(payload["plan"], _tier_of_blocks(_workspace()), wanted)
    payload["config"] = {**payload["config"], "tier": tier.strip().lower()}
    return json.dumps(payload, indent=2)


def register(mcp) -> None:
    """Wire the tier-filtered consolidate tool onto *mcp*."""
    mcp.tool(consolidate)
