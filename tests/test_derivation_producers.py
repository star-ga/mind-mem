# Copyright 2026 STARGA, Inc.
"""Every derivation producer names its sources in ``DerivedFrom``, inside the governed write.

The erase closure (``tests/test_derivation_closure.py``) reaches a derived
block only through that field or a typed edge. These tests pin the field on
each producer that writes a block from corpus text: relation signals,
contradiction and drift findings, dream-cycle entity stubs and entity-ingest
signals. A producer that mines raw Markdown reads admitted blocks only, so a
tombstoned block's text is never derived again under a new id.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

D1, D2 = "D-20260101-001", "D-20260101-002"


def _blk(block_id: str, statement: str, status: str = "active") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: {statement}\nStatus: {status}\n\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk(D1, "deploy must use the canary ring") + _blk(D2, "deploy must not use the canary ring"))
    return root


def _blocks(ws: str, rel: str) -> list[dict[str, Any]]:
    path = os.path.join(ws, rel)
    return parse_file(path) if os.path.isfile(path) else []


def _derived_from(block: dict[str, Any]) -> list[str]:
    return [item.strip() for item in str(block.get("DerivedFrom", "")).split(",") if item.strip()]


# --- the shared helpers ---------------------------------------------------------------


def test_an_excerpt_names_every_block_it_overlaps_and_prose_names_none() -> None:
    from mind_mem.derivation_sources import excerpt_sources

    text = "free prose shared-term\n\n" + _blk("D-20260101-010", "one shared-term here") + _blk("D-20260101-011", "two shared-term")
    assert excerpt_sources(text, "shared-term") == ("D-20260101-010", "D-20260101-011")
    assert excerpt_sources(text, "free prose") == ()
    assert excerpt_sources(text, "two shared") == ("D-20260101-011",)
    assert excerpt_sources(text, "") == () and excerpt_sources("no blocks shared-term", "shared-term") == ()
    spanning = "here\nStatus: active\n\n[D-20260101-011]"
    assert excerpt_sources(text, spanning) == ("D-20260101-010", "D-20260101-011"), "an excerpt over a boundary names both blocks"


def test_the_field_keeps_first_seen_order_and_is_absent_with_no_source() -> None:
    from mind_mem.derivation_sources import derived_from_field

    assert derived_from_field([D2, " ", D1, D2]) == {"DerivedFrom": f"{D2}, {D1}"}
    assert derived_from_field(()) == {} and derived_from_field([" "]) == {}


# --- producers ---------------------------------------------------------------------------


def test_a_relation_signal_names_its_source_block(ws: str) -> None:
    from mind_mem.graph_ingest import RelationTriple, stage_relation_signals

    assert stage_relation_signals(ws, [RelationTriple("canary ring", "depends_on", "deploy", D1)]) == 1
    signals = [b for b in _blocks(ws, "intelligence/SIGNALS.md") if "canary ring" in str(b.get("Excerpt"))]
    assert [_derived_from(b) for b in signals] == [[D1]]


def test_a_signal_names_both_its_own_sources_and_the_open_derivation(ws: str) -> None:
    from mind_mem.capture_block import _signal_block
    from mind_mem.derivation_closure import deriving_from

    sig = {"type": "decision", "line": 0, "text": "t", "derived_from": [D2, D1]}
    with deriving_from([D1, "D-20260101-003"]):
        block = _signal_block(sig, "SIG-20260101-001", "2026-01-01")
    assert _derived_from(block) == [D1, "D-20260101-003", D2]
    assert "DerivedFrom" not in _signal_block({**sig, "derived_from": ()}, "SIG-20260101-002", "2026-01-01")


def _contradiction() -> dict[str, Any]:
    return {
        "sig1": {"decision": D1, "sig": {"id": "SIG-20260101-011", "domain": "deploy", "modality": "must"}},
        "sig2": {"decision": D2, "sig": {"id": "SIG-20260101-012", "domain": "deploy", "modality": "must_not"}},
        "severity": "critical",
        "reason": "modality conflict: must vs must_not on axis=deploy",
    }


def test_contradiction_and_drift_findings_name_the_blocks_they_came_from(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions, write_drift

    write_contradictions([_contradiction()], ws, IntelReport())
    drift = {"severity": "medium", "signal": "stale_decisions", "summary": "2 stale", "evidence": [D2, D1, {"not": "an id"}]}
    write_drift([drift], ws, IntelReport())
    assert [_derived_from(b) for b in _blocks(ws, "intelligence/CONTRADICTIONS.md")] == [[D1, D2]]
    assert [_derived_from(b) for b in _blocks(ws, "intelligence/DRIFT.md")] == [[D2, D1]]


def test_an_erase_of_a_decision_tombstones_the_contradiction_derived_from_it(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item
    from mind_mem.storage import get_block_store

    write_contradictions([_contradiction()], ws, IntelReport())
    (finding,) = [b["_id"] for b in _blocks(ws, "intelligence/CONTRADICTIONS.md")]
    with use_workspace(ws):
        assert json.loads(delete_memory_item(D2, rationale="erase one side"))["status"] == "deleted"
    block = get_block_store(ws).get_by_id(finding)
    assert block is not None and block.get("Status") == "tombstoned"


def _daily_log(ws: str, text: str) -> str:
    name = f"{datetime.now().strftime('%Y-%m-%d')}.md"
    with open(os.path.join(ws, "memory", name), "w", encoding="utf-8") as handle:
        handle.write(text)
    return name


LOG = (
    "prose that names https://github.com/acme/prosetool and then runs on for well over fifty more characters\n\n"
    + _blk("D-20260102-001", "we adopted https://github.com/acme/widgetlib for parsing and for several other long reasons")
    + _blk("D-20260102-002", "the erased note used https://github.com/acme/secretlib", status="tombstoned")
)


def test_a_dream_cycle_entity_stub_names_its_source_block_and_skips_a_tombstone(ws: str) -> None:
    from mind_mem import dream_cycle

    _daily_log(ws, LOG)
    found = {p.slug: p for p in dream_cycle.pass_entity_discovery(ws)}
    assert "secretlib" not in found, "a tombstoned block's text was mined again"
    assert found["widgetlib"].source_ids == ("D-20260102-001",)
    assert found["prosetool"].source_ids == ()
    entity_id = dream_cycle._create_entity_block(ws, found["widgetlib"])
    from mind_mem.storage import get_block_store

    stub = get_block_store(ws).get_by_id(str(entity_id))
    assert stub is not None and _derived_from(stub) == ["D-20260102-001"]
    assert "\n" not in str(stub["Excerpt"]) and "widgetlib" in str(stub["Excerpt"]), "a mined newline opened a field in the stub"


def test_a_dream_cycle_entity_from_a_store_block_names_that_block(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import dream_cycle

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(LOG.split("\n\n", 1)[1])
    monkeypatch.setattr(dream_cycle, "_is_markdown_backend", lambda _ws: False)
    found = {p.slug: p for p in dream_cycle.pass_entity_discovery(ws)}
    assert "secretlib" not in found and found["widgetlib"].source_ids == ("D-20260102-001",)


def test_entity_ingest_names_the_source_block_and_skips_a_tombstone(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import entity_ingest

    _daily_log(ws, LOG)
    monkeypatch.setattr(sys, "argv", ["entity_ingest", ws])
    entity_ingest.main()
    excerpts = {str(b.get("Excerpt")): b for b in _blocks(ws, "intelligence/SIGNALS.md")}
    assert not [text for text in excerpts if "secretlib" in text], "a tombstoned block's text was mined again"
    (widget,) = [b for text, b in excerpts.items() if "widgetlib" in text]
    assert _derived_from(widget) == ["D-20260102-001"]
    (prose,) = [b for text, b in excerpts.items() if "prosetool" in text]
    assert "DerivedFrom" not in prose


def test_the_intel_scan_does_not_mine_a_tombstoned_block(ws: str) -> None:
    from mind_mem.intel_scan import load_all

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk("D-20260101-003", "an erased derivation", status="tombstoned"))
    ids = [b["_id"] for b in load_all(ws)["decisions"]]
    assert D1 in ids and "D-20260101-003" not in ids
