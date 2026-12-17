"""A stale index row that claims the shared namespace: a bound caller gets it with the shared file's lifecycle.

The ranked recall core takes the caller from its ``agent_id`` argument; the MCP
door (``_recall_impl``) fills that argument from the authenticated agent. A
caller with no agent is unbound and never reaches ``shared/``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mind_mem.mcp.infra import acl
from tests.test_mcp_content_lifecycle import NOW, _db_path, _workspace, build_index, recall_tool

ROW = "D-20260901-001"


@pytest.fixture
def stale_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    workspace = _workspace(tmp_path)
    shared = Path(workspace) / "shared" / "decisions"
    shared.mkdir(parents=True)
    shared.joinpath("DECISIONS.md").write_text(
        f"[{ROW}]\nStatus: active\nStatement: orchid shared duplicate\nContentCategory: status\nContentValidFrom: 2026-09-01\n\n",
        encoding="utf-8",
    )
    build_index(workspace)
    with sqlite3.connect(_db_path(workspace)) as conn:  # an old index row: root content, shared source claim
        conn.execute("UPDATE blocks SET file = ? WHERE id = ?", ("shared/decisions/DECISIONS.md", ROW))
        conn.commit()
    monkeypatch.setattr(recall_tool, "_workspace", lambda: workspace)
    return workspace


def _door(monkeypatch: pytest.MonkeyPatch, agent: str | None) -> dict:
    monkeypatch.setattr(acl, "authenticated_agent_id", lambda: agent)
    envelope = json.loads(recall_tool._recall_impl(query="orchid", limit=10, scoring_instant=NOW))
    return {row["_id"]: row for row in envelope["results"]}


def test_a_bound_caller_gets_the_row_with_the_lifecycle_of_the_claimed_shared_file(stale_claim, monkeypatch) -> None:
    row = _door(monkeypatch, "alice")[ROW]
    assert row["file"] == "shared/decisions/DECISIONS.md"
    lifecycle = row["validity"]["content_lifecycle"]
    # The shared bytes say 2026-09-01; the root row of the same id says 2026-09-12.
    assert (lifecycle["state"], lifecycle["valid_from"], lifecycle["age_days"]) == ("stale", "2026-09-01", 13)
    assert row["_validity_demoted"] is True


def test_an_unbound_caller_through_the_door_never_gets_the_shared_claim(stale_claim, monkeypatch) -> None:
    by_id = _door(monkeypatch, None)
    assert ROW not in by_id
    assert "D-20260901-002" in by_id  # positive control: the root corpus is served


def test_the_ranked_core_takes_the_caller_from_its_argument_only(stale_claim, monkeypatch) -> None:
    monkeypatch.setattr(acl, "authenticated_agent_id", lambda: "alice")
    unbound = json.loads(recall_tool._recall_impl_ranked("orchid", limit=10, scoring_instant=NOW))
    bound = json.loads(recall_tool._recall_impl_ranked("orchid", limit=10, scoring_instant=NOW, agent_id="alice"))
    assert ROW not in {row["_id"] for row in unbound["results"]}
    assert [row["_id"] for row in bound["results"]] == [ROW]
