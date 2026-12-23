# Copyright 2026 STARGA, Inc.
"""Every field of an entity proposal and of the stub it becomes, on the daily-log path and on the store path."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest

from mind_mem.init_workspace import init

LONG = "w" * 40
D1, D2 = "D-20260102-001", "D-20260102-002"


def _blk(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-02\nStatement: {statement}\nStatus: active\n\n"


TEXT_1 = f"we adopted https://github.com/acme/{LONG} for parsing and for several other long reasons that run on"
TEXT_2 = "we also adopted https://github.com/acme/ringlib for the ring and for many other long reasons here"
TEXT_3 = "the tracked https://github.com/acme/trackedlib is already an entity of this workspace"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _store_path(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import dream_cycle

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk(D1, TEXT_1) + _blk(D2, TEXT_2) + _blk("TOOL-trackedlib", TEXT_3))
    monkeypatch.setattr(dream_cycle, "_is_markdown_backend", lambda _ws: False)


def _check_store_proposals(found: dict) -> None:
    assert "trackedlib" not in found, "a tracked entity was proposed again"
    long, ring = found[LONG], found["ringlib"]
    assert (long.entity_type, long.source_pattern, long.source_ids) == ("project", "github_repo", (D1,))
    assert (ring.entity_type, ring.source_pattern, ring.source_ids) == ("project", "github_repo", (D2,))
    assert long.source_file == ring.source_file == "decisions/DECISIONS.md"
    assert long.excerpt == ("ecision\n2026-01-02\n" + TEXT_1)[:120]  # 30 characters before the match, cut at 120
    assert "github.com/acme/ringlib" in ring.excerpt


def test_store_path_proposals_carry_every_field(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import dream_cycle

    _store_path(ws, monkeypatch)
    _check_store_proposals({p.slug: p for p in dream_cycle.pass_entity_discovery(ws)})


def test_store_path_reads_an_empty_workspace_name_as_the_current_directory(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import dream_cycle

    _store_path(ws, monkeypatch)
    monkeypatch.chdir(ws)
    _check_store_proposals({p.slug: p for p in dream_cycle.pass_entity_discovery("")})


def test_daily_log_path_cuts_the_excerpt_at_120_characters(ws: str) -> None:
    from mind_mem import dream_cycle

    name = f"{datetime.now().strftime('%Y-%m-%d')}.md"
    with open(os.path.join(ws, "memory", name), "w", encoding="utf-8") as handle:
        handle.write(_blk(D1, TEXT_1))
    found = {p.slug: p for p in dream_cycle.pass_entity_discovery(ws)}
    assert len(found[LONG].excerpt) == 120 and found[LONG].source_ids == (D1,) and found[LONG].source_file == name


def test_the_stub_holds_every_field_of_its_proposal(ws: str) -> None:
    from mind_mem import dream_cycle
    from mind_mem.storage import get_block_store

    proposal = dream_cycle.EntityProposal(
        entity_type="tool",
        slug="ringlib",
        source_pattern="github_repo",
        excerpt="uses\nringlib  here",
        source_file="2026-01-02.md",
        source_ids=(D1, D2),
    )
    entity_id = dream_cycle._create_entity_block(ws, proposal)
    assert entity_id == "TOOL-ringlib"
    stub = get_block_store(ws).get_by_id("TOOL-ringlib")
    assert stub is not None
    assert stub["Statement"] == "Tool ringlib — auto-discovered by the dream cycle; review and enrich."
    assert stub["Date"] == datetime.now().strftime("%Y-%m-%d")
    assert stub["Type"] == "tool"
    assert stub["Source"] == "2026-01-02.md (github_repo)"
    assert stub["Excerpt"] == "uses ringlib here"
    assert [part.strip() for part in str(stub["DerivedFrom"]).split(",")] == [D1, D2]
