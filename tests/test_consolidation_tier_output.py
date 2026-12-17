"""``consolidate(tier=...)``: the filtered total, the echoed tier, errors passed through, and an unreadable tier store."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

from mind_mem.memory_tiers import MemoryTier
from tests.test_consolidation_index_path import BLOCK_A, indexed_workspace  # noqa: F401
from tests.test_consolidation_tier_filter import _plan, _tier_a


def _ids(plan: dict) -> list[str]:
    return [bid for key in ("mark", "archive", "forget") for bid in plan[key]]


def test_the_total_counts_only_the_kept_blocks(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    whole = json.loads(_plan(indexed_workspace, stale_days=0))["plan"]
    kept = json.loads(_plan(indexed_workspace, tier="long_term", stale_days=0))["plan"]
    assert _ids(kept) == [BLOCK_A] and len(_ids(whole)) > 1
    assert kept["total"] == len(_ids(kept)) < whole["total"]


def test_the_working_total_leaves_out_the_long_term_block(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    kept = json.loads(_plan(indexed_workspace, tier="working", stale_days=0))["plan"]
    assert BLOCK_A not in _ids(kept) and _ids(kept)
    assert kept["total"] == len(_ids(kept))


@pytest.mark.parametrize(("given", "echoed"), [("long_term", "long_term"), ("  Long_Term ", "long_term"), ("VERIFIED", "verified")])
def test_the_config_echoes_the_normalised_tier(indexed_workspace, given, echoed) -> None:  # noqa: F811
    payload = json.loads(_plan(indexed_workspace, tier=given))
    assert payload["config"]["tier"] == echoed
    assert payload["config"]["stale_days"] == 14  # the plan settings are kept beside it


def test_a_tier_name_with_spaces_selects_that_tier(indexed_workspace) -> None:  # noqa: F811
    _tier_a(indexed_workspace, MemoryTier.LONG_TERM)
    plan = json.loads(_plan(indexed_workspace, tier=" long_term "))["plan"]
    assert BLOCK_A in _ids(plan)


def test_an_error_of_the_plan_is_returned_unchanged_with_a_tier(indexed_workspace) -> None:  # noqa: F811
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.consolidation import plan_consolidation

    with use_workspace(str(indexed_workspace)):
        expected = plan_consolidation(stale_days=-1)
    assert "error" in json.loads(expected)
    assert _plan(indexed_workspace, tier="working", stale_days=-1) == expected


def _tier_store(ws) -> str:
    path = os.path.join(str(ws), "intelligence", "tiers.db")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def test_a_tier_store_that_is_not_a_database_counts_every_block_as_working(indexed_workspace) -> None:  # noqa: F811
    with open(_tier_store(indexed_workspace), "wb") as handle:
        handle.write(b"not a sqlite file" * 64)
    payload = json.loads(_plan(indexed_workspace, tier="working", stale_days=0))
    assert "error" not in payload, payload
    assert BLOCK_A in _ids(payload["plan"]) and len(_ids(payload["plan"])) > 1


@pytest.mark.parametrize("bad", ["high", None, "1.5"])
def test_a_tier_row_whose_value_is_not_an_integer_counts_the_store_as_unreadable(indexed_workspace, bad) -> None:  # noqa: F811
    conn = sqlite3.connect(_tier_store(indexed_workspace))
    try:
        conn.execute("CREATE TABLE block_tiers (id TEXT PRIMARY KEY, tier)")
        conn.execute("INSERT INTO block_tiers VALUES (?, ?)", (BLOCK_A, bad))
        conn.commit()
    finally:
        conn.close()
    payload = json.loads(_plan(indexed_workspace, tier="working"))
    assert "error" not in payload, payload
    assert BLOCK_A in _ids(payload["plan"])
