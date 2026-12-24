"""A remote vector search sends no status filter, and dead rows do not take the slots of a reply.

The status in a Qdrant or Pinecone row is a copy made at the build. With
``active_only`` the current block decides, so an active block whose row says
``superseded`` is served. A row that does not bind leaves its slot: the fetch
widens in steps up to one named limit, and a reply that still has fewer rows says so
(its marker and ``rows_withheld``), at ``recall()`` too.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_remote_vector_admission import SENT, _install_pinecone, _install_qdrant, _workspace

from mind_mem.recall_vector import VectorBackend

PROVIDERS = ["qdrant", "pinecone"]


def _search(workspace: Path, monkeypatch: pytest.MonkeyPatch, provider: str, rows: list[dict], limit: int):
    (_install_qdrant if provider == "qdrant" else _install_pinecone)(monkeypatch, rows)
    monkeypatch.setattr(VectorBackend, "embed", lambda self, texts: [[0.1, 0.2] for _ in texts])
    SENT.clear()
    return VectorBackend({"provider": provider}).search(str(workspace), "canonical source", limit=limit, active_only=True)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_active_block_whose_row_says_superseded_is_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    workspace, row = _workspace(tmp_path, provider=provider)
    found = _search(workspace, monkeypatch, provider, [{**row, "status": "superseded"}], 5)
    assert [r["_id"] for r in found] == ["D-REMOTE-1"] and found[0]["status"] == "active"
    assert SENT and all(sent["filter"] is None for sent in SENT)  # the request carries no status filter


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_superseded_block_whose_row_says_active_is_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    workspace, row = _workspace(tmp_path, status="superseded", provider=provider)
    row["source_digest"] = _workspace_digest(workspace)
    assert list(_search(workspace, monkeypatch, provider, [{**row, "status": "active"}], 5)) == []


def _workspace_digest(workspace: Path) -> str:
    from mind_mem.block_parser import parse_file
    from mind_mem.recall_vector import source_content_digest

    return source_content_digest(parse_file(str(workspace / "decisions" / "DECISIONS.md"))[0])


def _dead(row: dict, n: int) -> list[dict]:
    """*n* rows that name an id the file does not hold now (a block erased since the build): each is withheld."""
    return [{**row, "_id": f"D-GONE-{i}", "score": 0.99, "source_digest": f"{i:064x}"} for i in range(n)]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_dead_rows_before_a_live_one_do_not_take_its_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    workspace, row = _workspace(tmp_path, provider=provider)
    found = _search(workspace, monkeypatch, provider, [*_dead(row, 7), row], 2)
    assert [r["_id"] for r in found] == ["D-REMOTE-1"]
    assert [sent["limit"] for sent in SENT] == [2, 8, 32]  # widened in steps of four until the store had no more rows
    assert not getattr(found, "rows_withheld", 0)  # the store ran out: nothing is left unread
    assert getattr(found, "degraded", None) is None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_reply_short_at_the_named_limit_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    from mind_mem import vector_remote_rows

    monkeypatch.setattr(vector_remote_rows, "REMOTE_FETCH_LIMIT", 40)
    workspace, row = _workspace(tmp_path, provider=provider)
    found = _search(workspace, monkeypatch, provider, [*_dead(row, 60), row], 2)
    assert list(found) == []
    assert [sent["limit"] for sent in SENT] == [2, 8, 32, 40]  # never past the named limit
    assert getattr(found, "rows_withheld", 0) == 40
    marker = getattr(found, "degraded", None) or {}
    assert marker.get("reason") == "remote_fetch_limit" and "first 40 rows" in str(marker.get("message"))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_recall_carries_the_count_and_the_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    from mind_mem import vector_remote_rows
    from mind_mem._recall_core import recall

    monkeypatch.setattr(vector_remote_rows, "REMOTE_FETCH_LIMIT", 40)
    workspace, row = _workspace(tmp_path, provider=provider)
    _search(workspace, monkeypatch, provider, [*_dead(row, 60), row], 2)
    found = recall(str(workspace), "canonical source", limit=2, active_only=True)
    assert list(found) == [] and getattr(found, "rows_withheld", 0) == 40
    assert (getattr(found, "degraded", None) or {}).get("reason") == "remote_fetch_limit"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_public_recall_carries_the_count_and_the_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    """``mind_mem.recall.recall``, the recall that MCP, REST and gRPC serve, keeps the count of the core's answer."""
    from mind_mem import vector_remote_rows
    from mind_mem.recall import recall as public_recall

    monkeypatch.setattr(vector_remote_rows, "REMOTE_FETCH_LIMIT", 40)
    workspace, row = _workspace(tmp_path, provider=provider)
    _search(workspace, monkeypatch, provider, [*_dead(row, 60), row], 2)
    found = public_recall(str(workspace), "canonical source", limit=2, active_only=True)
    assert list(found) == [] and getattr(found, "rows_withheld", 0) == 40
    assert (getattr(found, "degraded", None) or {}).get("reason") == "remote_fetch_limit"


def test_remote_bound_keeps_the_count_of_the_rows_that_did_not_bind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import vector_remote_rows

    monkeypatch.setattr(vector_remote_rows, "REMOTE_FETCH_LIMIT", 8)
    workspace, row = _workspace(tmp_path)
    dead = [{**r, "_source_file": r["file"], "_source_digest": r["source_digest"], "_remote_vector": True} for r in _dead(row, 20)]
    found = vector_remote_rows.remote_bound(str(workspace), lambda k: dead[:k], 2, "vector", active_only=True)
    assert list(found) == [] and getattr(found, "rows_withheld", 0) == 8
