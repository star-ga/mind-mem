# Copyright 2026 STARGA, Inc.
"""Inline observation and relation lines (``v4.agent_ergonomics``): relations become edge proposals, through ``mm inline``."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, run_mm, set_flag, tree_digest, workspace_env

from mind_mem.ergonomics.inline_syntax import Observation, Relation, parse

D1, D2, DQ = "D-20261201-001", "D-20261201-002", "D-20261201-003"

DECISIONS = f"""# Decisions

[{D1}]
Date: 2026-12-01
Statement: Use PostgreSQL for the billing ledger.
Status: active
Tags: billing
Notes:
- depends_on [[{D2}]]
- [risk] Ledger growth is unbounded #billing #ops
- teleports_to [[{D2}]]

[{D2}]
Date: 2026-12-01
Statement: Billing ledger rows are append-only.
Status: active
Tags: billing

[{DQ}]
Date: 2026-12-01
Statement: Quarantined import says drop the ledger.
Status: quarantined
Tags: import
Notes:
- contradicts [[{D1}]]
"""


@pytest.fixture
def ws(tmp_path: Path) -> str:
    workspace = make_workspace(tmp_path, blocks=())
    Path(workspace, "decisions", "DECISIONS.md").write_text(DECISIONS, encoding="utf-8")
    return workspace


def _staged(workspace: str) -> list[dict]:
    from mind_mem.mcp.tools.graph import list_edge_proposals

    with workspace_env(workspace):
        body = json.loads(list_edge_proposals(status="all"))
    return body["proposals"]


def _committed_edges(workspace: str) -> int:
    path = Path(workspace, "memory", "knowledge_graph.db")
    if not path.is_file():
        return 0
    with sqlite3.connect(path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])


def test_parse_reads_observations_and_relations() -> None:
    parsed = parse(
        "Intro line\n- [decision] Keep rows forever #billing #audit\n"
        "- supports [[D-1|the first]]\n* refines [[Target Note]]\n- not a [[link\n"
    )
    assert parsed.observations == [Observation("decision", "Keep rows forever", ("billing", "audit"))]
    assert parsed.relations == [Relation("supports", "D-1"), Relation("refines", "Target Note")]


def test_block_relations_become_staged_edge_proposals_and_never_edges(ws: str) -> None:
    code, out, err = run_mm(ws, "inline")
    assert code == 0, err
    report = json.loads(out)
    assert [(p["subject"], p["predicate"], p["target"]) for p in report["proposed"]] == [(D1, "depends_on", D2)]
    assert report["unknown"] == [{"subject": D1, "relation": "teleports_to", "target": D2}]
    assert report["observations"] == [{"subject": D1, "category": "risk", "text": "Ledger growth is unbounded", "tags": ["billing", "ops"]}]
    staged = _staged(ws)
    assert [(p["subject"], p["predicate"], p["object"], p["status"]) for p in staged] == [(D1, "depends_on", D2, "staged")]
    assert _committed_edges(ws) == 0


def test_a_withheld_block_proposes_nothing(ws: str) -> None:
    run_mm(ws, "inline")
    assert all(p["subject"] != DQ for p in _staged(ws))


def test_a_rerun_stages_no_second_proposal(ws: str) -> None:
    run_mm(ws, "inline")
    code, out, _ = run_mm(ws, "inline")
    assert code == 0
    report = json.loads(out)
    assert report["proposed"] == [] and report["duplicates"] == 1
    assert len(_staged(ws)) == 1


def test_a_note_edited_in_the_markdown_view_proposes_the_same_way(ws: str, tmp_path: Path) -> None:
    view = tmp_path / "view"
    assert run_mm(ws, "export", "--markdown", str(view))[0] == 0
    note = view / f"{D2}.md"
    note.write_text(note.read_text(encoding="utf-8") + f"\n- supports [[{D1}]]\n", encoding="utf-8")
    code, out, err = run_mm(ws, "inline", "--vault", str(view))
    assert code == 0, err
    proposed = {(p["subject"], p["predicate"], p["target"]) for p in json.loads(out)["proposed"]}
    assert (D2, "supports", D1) in proposed
    assert _committed_edges(ws) == 0


def test_off_inline_refuses_and_stages_nothing(ws: str) -> None:
    set_flag(ws, False)
    before = tree_digest(ws)
    code, _, err = run_mm(ws, "inline")
    assert code == 2 and "agent ergonomics are off" in err
    assert tree_digest(ws) == before


def test_a_missing_vault_folder_is_refused(ws: str, tmp_path: Path) -> None:
    assert run_mm(ws, "inline", "--vault", str(tmp_path / "nowhere"))[0] == 3
