"""``consolidate(tier=...)`` restricts the dry-run plan to one memory tier.

Default (no ``tier``) must be byte-identical to ``plan_consolidation``.
"""

from __future__ import annotations

import json
import os

from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.memory_tiers import MemoryTier, TierManager
from tests.test_consolidation_index_path import BLOCK_A, BLOCK_B, indexed_workspace  # noqa: F401

# Re-exported fixture; BLOCK_B is not asserted on here.
_ = BLOCK_B


def _tier_a(ws, tier: MemoryTier) -> None:
    db = os.path.join(str(ws), "intelligence", "tiers.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    mgr = TierManager(db)
    try:
        mgr._register_block(BLOCK_A, tier)
    finally:
        mgr.close()


def _plan(ws, **kwargs) -> str:
    from mind_mem.mcp.tools.consolidation import plan_consolidation  # noqa: F401
    from mind_mem.mcp.tools.consolidation_tier import consolidate

    with use_workspace(str(ws)):
        return consolidate(**kwargs)


def test_tier_filter_keeps_only_blocks_of_that_tier(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    assert BLOCK_A in json.loads(_plan(indexed_workspace))["plan"]["mark"]
    assert BLOCK_A in json.loads(_plan(indexed_workspace, tier="long_term"))["plan"]["mark"]
    assert BLOCK_A not in json.loads(_plan(indexed_workspace, tier="working"))["plan"]["mark"]


def test_untracked_blocks_count_as_working(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    plan = json.loads(_plan(indexed_workspace, tier="working", stale_days=0))["plan"]
    assert BLOCK_A not in plan["mark"]
    assert plan["mark"], plan  # the untracked stale blocks are WORKING


def test_unknown_tier_is_an_error(indexed_workspace) -> None:  # noqa: F811
    assert "error" in json.loads(_plan(indexed_workspace, tier="bogus"))


def test_tier_off_is_byte_identical(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    from mind_mem.mcp.tools.consolidation import plan_consolidation

    with use_workspace(str(indexed_workspace)):
        assert _plan(indexed_workspace, tier="") == plan_consolidation()
    assert "tier" not in json.loads(_plan(indexed_workspace))["config"]


def test_tier_filter_writes_no_tier_store(indexed_workspace) -> None:  # noqa: F811
    # The folder exists, so a read-write open of tiers.db could create the file (a missing folder hides that).
    os.makedirs(os.path.join(str(indexed_workspace), "intelligence"))
    plan = json.loads(_plan(indexed_workspace, tier="working"))["plan"]
    assert plan["mark"], plan  # positive control: the tier read ran on a real plan
    assert not os.path.exists(os.path.join(str(indexed_workspace), "intelligence", "tiers.db"))


def test_consolidate_is_a_registered_tool() -> None:
    import asyncio

    from mind_mem.mcp.server import mcp

    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert "consolidate" in names
