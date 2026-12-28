# Copyright 2026 STARGA, Inc.
"""An erase reaches a released derived block whose ``Status`` is a list, and a second erase changes nothing.

The derived inbox block has ``Status: pending`` and a ``- x`` line below it, so
its status parses to ``['pending', 'x']``, and an active decision releases its
id. An erase of its source through the MCP door completes, writes the tombstone
on the derived block, and after it no leg serves the block: not the scan leg,
not the index leg. A second erase of the same source leaves every file as it is.
Positive control: before the erase the released block is served.
"""

from __future__ import annotations

import os
from pathlib import Path

from mind_mem.block_parser import parse_file
from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init

SOURCE, DERIVED = "D-20260101-501", "INBOX-20260101-001"
TERM = "zqtomberase"


def _seed(tmp_path: Path) -> str:
    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    source = {"_id": SOURCE, "Statement": "source", "Date": "2026-01-01", "Status": "active", "Type": "decision"}
    release = {"_id": "D-20260102-901", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
    release["Releases"] = [DERIVED]
    Path(ws, "decisions", "DECISIONS.md").write_text(_render_block(source) + "\n" + _render_block(release), encoding="utf-8")
    derived = f"[{DERIVED}]\nStatement: {TERM} derived text\nDate: 2026-01-01\nStatus: pending\n- x\nType: inbox\nDerivedFrom: {SOURCE}\n"
    Path(ws, "memory", "INBOX.md").write_text(derived, encoding="utf-8")
    return ws


def _erase(ws: str) -> str:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    previous = os.environ.get("MIND_MEM_SCOPE")
    os.environ["MIND_MEM_SCOPE"] = "admin"
    try:
        with use_workspace(ws):
            return delete_memory_item(SOURCE, rationale="erase the source")
    finally:
        os.environ["MIND_MEM_SCOPE"] = previous or "user"


def _derived_status(ws: str) -> object:
    blocks = [b for b in parse_file(os.path.join(ws, "memory", "INBOX.md")) if b.get("_id") == DERIVED]
    return blocks[0].get("Status") if blocks else None


def _scan_served(ws: str) -> bool:
    from mind_mem.recall import recall

    return DERIVED in [hit.get("_id") for hit in recall(ws, TERM, limit=5)]


def _index_served(ws: str) -> bool:
    from mind_mem.sqlite_index import build_index, query_index

    build_index(ws, incremental=False)
    return DERIVED in [hit.get("_id") for hit in query_index(ws, TERM, limit=10, rerank=False)]


def _files(ws: str) -> dict[str, bytes]:
    root = Path(ws)
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*.md"))}


def test_control_the_released_list_status_block_is_derived_and_released(tmp_path: Path) -> None:
    ws = _seed(tmp_path)
    assert _derived_status(ws) == ["pending", "x"], "premise: the status parses to a list"
    from mind_mem.admissibility import admissible
    from mind_mem.storage import iter_blocks

    assert DERIVED in admissible(list(iter_blocks(ws, active_only=False))), "positive control: released, so served"


def test_an_erase_tombstones_a_released_list_status_block_on_every_leg(tmp_path: Path) -> None:
    ws = _seed(tmp_path)
    reply = _erase(ws)
    assert '"status": "deleted"' in reply, reply
    status = _derived_status(ws)
    from mind_mem.derivation_closure import is_tombstoned

    assert is_tombstoned(status), f"the erase left the derived status {status!r} ({reply})"
    assert _scan_served(ws) is False
    assert _index_served(ws) is False


def test_a_second_erase_of_the_source_changes_nothing(tmp_path: Path) -> None:
    ws = _seed(tmp_path)
    _erase(ws)
    before = _files(ws)
    _erase(ws)
    assert _files(ws) == before
