"""The entities that only a moved row names move with it: a staged proposal
names its entities by lookup, and an entity moves whole, with its observations
and every alias. A refused edge is reported, not moved."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sealed_graph_helpers import SHARED, _approve, graph_files_holding, graph_tables, graph_workspace
from _sealed_workspace import PASSPHRASE, SEALED_ID

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.knowledge_graph import KnowledgeGraph
from mind_mem.sealed_graph_rows import read_records

PROPOSAL_TOKEN = "cobaltwherrytoken"
OBSERVED_TOKEN = "saffronquaytoken"
SECOND_ALIAS = "saffron quay second name"
REFUSED_TOKEN = "umberlatchtoken"


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _graph(ws: Path) -> KnowledgeGraph:
    return KnowledgeGraph(str(ws / "memory" / "knowledge_graph.db"))


def _record_rows(ws: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for record in read_records(str(ws), PASSPHRASE):
        for table, rows in record["rows"].items():
            out.setdefault(table, []).extend(rows)
    return out


def test_a_staged_proposal_takes_the_entities_only_it_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools.graph import propose_edge

    ws = graph_workspace(tmp_path, monkeypatch)
    with _graph(ws) as kg:
        entity_id = kg.entities.resolve(PROPOSAL_TOKEN)
    staged = json.loads(propose_edge(PROPOSAL_TOKEN.upper(), "supports", "lanternquay", f"{SEALED_ID}::F2", 0.5))
    assert staged["status"] == "staged", staged
    entity = [row for row in graph_tables(ws)["entities"] if row["id"] == entity_id]
    assert entity and graph_files_holding(ws, PROPOSAL_TOKEN)
    encrypt_workspace(str(ws))
    assert graph_files_holding(ws, PROPOSAL_TOKEN) == []
    moved = _record_rows(ws)
    assert any(row["subject"] == PROPOSAL_TOKEN.upper() for row in moved["edge_proposals"])
    assert entity[0] in moved["entities"]
    assert {"alias": PROPOSAL_TOKEN, "entity_id": entity_id} in moved["aliases"]


def test_an_entity_moves_whole_with_its_observations_and_every_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.v4 import feature_flags

    ws = graph_workspace(tmp_path, monkeypatch)
    _approve(OBSERVED_TOKEN, SHARED, SEALED_ID, monkeypatch)
    monkeypatch.setattr(feature_flags, "is_enabled", lambda flag, *a, **k: flag == "entity_observations")
    with _graph(ws) as kg:
        entity_id = kg.entities.lookup(OBSERVED_TOKEN)
        assert entity_id is not None
        kg.entities.add_observation(OBSERVED_TOKEN, "keeps the harbour ledger")
        kg.entities.add_alias(SECOND_ALIAS, entity_id)
    before = graph_tables(ws)
    entity = [row for row in before["entities"] if row["id"] == entity_id]
    aliases = [row for row in before["aliases"] if row["entity_id"] == entity_id]
    assert entity and entity[0].get("observations") and len(aliases) == 2
    encrypt_workspace(str(ws))
    assert graph_files_holding(ws, OBSERVED_TOKEN) == [] and graph_files_holding(ws, SECOND_ALIAS) == []
    moved = _record_rows(ws)
    assert [row for row in moved["entities"] if row["id"] == entity_id] == entity
    assert sorted((r for r in moved["aliases"] if r["entity_id"] == entity_id), key=lambda r: r["alias"]) == sorted(
        aliases, key=lambda r: r["alias"]
    )


@pytest.mark.xfail(strict=True, reason="residual: a refused edge leaves its subject in the graph file")
def test_a_refused_edge_leaves_no_text_in_the_graph_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools.graph import graph_add_edge

    ws = graph_workspace(tmp_path, monkeypatch)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    refused = json.loads(graph_add_edge(REFUSED_TOKEN, "supports", SHARED, SEALED_ID, 2.0))
    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)
    assert "confidence" in refused.get("error", ""), refused
    encrypt_workspace(str(ws))
    assert graph_files_holding(ws, REFUSED_TOKEN) == []
