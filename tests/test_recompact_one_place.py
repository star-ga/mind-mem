# Copyright 2026 STARGA, Inc.
"""A recompaction joins blocks of one scope and one namespace, and its proposal names the scope."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import recompact_cli
from mind_mem.recompact_place import of_one_place, place_of
from mind_mem.recompaction import RecompactionConfig

FACT = "fact with enough retained context to be recompacted"


def _blocks() -> list[dict[str, Any]]:
    rows = [
        ("DEC-001", "project:alpha", "decisions/DECISIONS.md"),
        ("DEC-002", "project:alpha", "tasks/TASKS.md"),
        ("DEC-003", "project:beta", "decisions/DECISIONS.md"),
        ("DEC-004", "project:alpha", "agents/writer/decisions/DECISIONS.md"),
        ("DEC-005", "", "decisions/DECISIONS.md"),
        ("DEC-006", "global", "decisions/DECISIONS.md"),
    ]
    return [{"_id": i, "Statement": f"{i} {FACT}", **({"Scope": s} if s else {}), "_source_file": f, "_line": 1} for i, s, f in rows]


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    import mind_mem.storage as storage

    for block in _blocks():
        path = tmp_path / block["_source_file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("text\n", encoding="utf-8")
    monkeypatch.setattr(storage, "iter_active_blocks", lambda _workspace: _blocks())
    return str(tmp_path)


def _all_others(block_id: str, _limit: int) -> dict[str, Any]:
    return {"similar": [b["_id"] for b in _blocks() if b["_id"] != block_id]}


@pytest.mark.parametrize(
    ("target", "joined"),
    [("DEC-001", ["DEC-001", "DEC-002"]), ("DEC-002", ["DEC-002", "DEC-001"]), ("DEC-005", ["DEC-005", "DEC-006"])],
)
def test_only_blocks_of_the_place_of_the_target_are_joined(ws: str, target: str, joined: list[str]) -> None:
    cluster = recompact_cli.resolve_similarity_cluster(ws, target, limit=10, finder=_all_others)
    assert [b["_id"] for b in cluster] == joined


@pytest.mark.parametrize("target", ["DEC-003", "DEC-004"])
def test_similar_blocks_of_other_places_make_no_proposal(ws: str, target: str) -> None:
    with pytest.raises(recompact_cli.RecompactError, match="of the same scope and namespace is required.*5 similar outside"):
        recompact_cli.resolve_similarity_cluster(ws, target, limit=10, finder=_all_others)


def _payload(ws: str) -> dict[str, Any]:
    return recompact_cli.make_recompact_proposal(
        ws,
        "DEC-001",
        limit=10,
        compressor=lambda _text, _blocks: "two facts of one project",
        config=RecompactionConfig(min_retention_ratio=0),
        finder=_all_others,
    )


def test_the_proposal_names_the_scope(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import mind_mem.mcp.tools.governance as governance

    asked: list[str] = []

    def propose(_kind: str, _text: str, **fields: Any) -> str:
        asked.append(fields["rationale"])
        return json.dumps({"status": "proposed"})

    monkeypatch.setattr(governance, "propose_update", propose)
    payload = _payload(ws)
    assert payload["scope"] == "project:alpha"
    assert recompact_cli.stage_recompact_proposal(ws, payload)["write"] == "staged"
    assert "scope=project:alpha;" in asked[0]


def test_a_payload_with_blocks_of_two_places_is_not_staged(ws: str) -> None:
    payload = _payload(ws)
    cluster, sources = recompact_cli._active_cluster(ws, ["DEC-001", "DEC-003"])
    mixed = {**payload, "source_ids": ["DEC-001", "DEC-003"], "sources": sources, "input_digest": recompact_cli.cluster_digest(cluster)}
    with pytest.raises(recompact_cli.RecompactError, match="more than one scope"):
        recompact_cli.stage_recompact_proposal(ws, mixed)


def test_a_place_reads_a_list_and_a_row_with_no_file() -> None:
    two = {"Scope": ["project:a", "project:b"], "_source_file": "tasks/TASKS.md"}
    assert place_of({"Scope": ["project:b", "project:a"]}) == place_of(two)
    assert [b["n"] for b in of_one_place([{"n": 1}, {"n": 2, "Scope": "global"}, {"n": 3, "_source_file": "shared/x.md"}])] == [1, 2]
