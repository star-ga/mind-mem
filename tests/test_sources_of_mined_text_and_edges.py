# Copyright 2026 STARGA, Inc.
"""What an erase cannot reach is said: a mined entity with no source block is logged, and an old edge has a remedy."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from test_derivation_closure import _chain
from test_derivation_producers import LOG, _blocks, _daily_log
from test_derivation_producers import ws as mined_ws  # noqa: F401
from test_erase_reaches_derived_blocks import S, _status, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

EVENT = "entity_without_source_block"
OLD = "IMP-D6R-OLD"
POLICY = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 7}}}


def _warnings(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[dict[str, Any]]:
    """The data of each record that *module* logs for a mined entity with no source block."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(module._log, "warning", lambda event, **data: seen.append(data) if event == EVENT else None)
    return seen


def test_a_stub_of_text_outside_every_block_is_logged(mined_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from mind_mem import dream_cycle

    name, seen = _daily_log(mined_ws, LOG), _warnings(monkeypatch, dream_cycle)
    found = {proposal.slug: proposal for proposal in dream_cycle.pass_entity_discovery(mined_ws)}
    stub, _other = (dream_cycle._create_entity_block(mined_ws, found[slug]) for slug in ("prosetool", "widgetlib"))
    assert stub and seen == [{"entity": stub, "source": name}], "each entity with no source is logged, and only that one"


def test_a_signal_of_text_outside_every_block_is_logged(mined_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from mind_mem import entity_ingest

    name, seen = _daily_log(mined_ws, LOG), _warnings(monkeypatch, entity_ingest)
    monkeypatch.setattr(sys, "argv", ["entity_ingest", mined_ws])
    entity_ingest.main()
    assert seen == [{"entity": "prosetool", "source": name}], "each entity with no source is logged, and only that one"


@pytest.mark.parametrize("inside", [True, False], ids=["inside", "outside"])
def test_a_source_file_outside_the_workspace_is_not_mined_with_the_content_policy_on(
    mined_ws: str,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inside: bool,
) -> None:
    """The policy judges a block by its corpus file, and a file outside the workspace is none: it fails closed."""
    from mind_mem import entity_ingest

    config = Path(mined_ws, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data.setdefault("recall", {})["validity_gate"] = POLICY
    config.write_text(json.dumps(data), encoding="utf-8")
    source = Path(mined_ws, "memory", "notes.md") if inside else tmp_path / "notes.md"
    source.write_text(LOG.split("\n\n", 1)[1], encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["entity_ingest", mined_ws, "--source", str(source)])
    entity_ingest.main()
    mined = [block for block in _blocks(mined_ws, "intelligence/SIGNALS.md") if "widgetlib" in str(block)]
    assert len(mined) == int(inside), mined


def test_the_edges_of_the_shared_reader_are_not_changed(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from mind_mem import lineage_kinds
    from mind_mem.block_lineage import add_block_edge
    from mind_mem.derivation_closure import _edge_index

    add_block_edge(str(ws), OLD, S, "derived_from")
    for held in ([("X-1", S)], (("X-1", S),)):
        monkeypatch.setattr(lineage_kinds, "kind_pairs", lambda _conn, _kind, held=held: held)
        assert _edge_index(str(ws)) == {S: {"X-1", OLD}}
        assert len(held) == 1, "the caller's list grew"


@pytest.mark.parametrize("again", [False, True], ids=["old-edge", "recorded-again"])
def test_an_edge_that_no_table_kept_is_reached_when_it_is_recorded_again(ws: Path, again: bool) -> None:  # noqa: F811
    """The limit of docs/GOVERNED_WRITES.md and its remedy: the first kind of the pair stays, the derivation is kept."""
    from mind_mem.block_lineage import add_block_edge

    _w(ws, "decisions/DECISIONS.md", _blk(S, "zqR10SRC"))
    _w(ws, "memory/IMPORTED.md", _blk(OLD, "zqR10OLD"))
    for kind in ("supports", "derived_from"):
        add_block_edge(str(ws), OLD, S, kind)
    db = Path(ws, ".mind-mem-index", "recall.db")
    with sqlite3.connect(db) as con:  # what a derived_from call left before either table kept it: the first kind only
        con.execute("UPDATE co_retrieval SET derives = 0")
        con.execute("DELETE FROM lineage_kinds WHERE kind = 'derived_from'")
    if again:
        add_block_edge(str(ws), OLD, S, "derived_from")
    assert '"status": "deleted"' in erase(ws)
    assert _status(ws, OLD) == ("tombstoned" if again else "active")
    named = [row["metadata"]["closure_ids"] for row in _chain(str(ws)) if row["metadata"].get("delete_phase") == "admitted"][-1]
    assert named == ([OLD] if again else [])
