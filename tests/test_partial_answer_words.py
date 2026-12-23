# Copyright 2026 STARGA, Inc.
"""A partial answer says in words what it left out, in the sentence of its own marker, at MCP, REST and the CLI.

The warning of a degraded answer once said that a leg "was not used" also when the leg ran and only some of its rows
were held back, and ``mm recall`` printed nothing for it. The sentence is the marker's own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _search_exits import CHANGES, QUERY, make

from mind_mem import partial_answer, store_unavailable, vector_row_source

NOT_USED = "was not used"


def _edited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A hybrid workspace with one block edited after the vector build: the vector leg holds that row back."""
    root = make(tmp_path, monkeypatch, "hybrid")
    CHANGES["edit"](root)
    return root


def _said(warnings: Any) -> None:
    assert isinstance(warnings, list) and any(str(w).startswith(vector_row_source.CHANGED_SENTENCE) for w in warnings), warnings
    assert not any(NOT_USED in str(w) for w in warnings), warnings  # the leg ran: only some of its rows are held back


def test_mcp_says_the_marker_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    root = _edited(tmp_path, monkeypatch)
    with use_workspace(root):
        envelope = json.loads(_recall_impl(QUERY, backend="hybrid"))
    assert vector_row_source.CHANGED in str((envelope.get("degraded") or {}).get("reason", "")).split(","), envelope
    _said(envelope.get("warnings"))


def test_rest_says_the_marker_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    root = _edited(tmp_path, monkeypatch)
    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    app = rest.create_app(root, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=False) as client:
        got = client.post("/v1/recall", json={"query": QUERY, "backend": "hybrid"})
    assert got.status_code == 200, got.text
    _said(got.json().get("warnings"))


def test_mm_recall_prints_the_marker_sentence_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mind_mem import mm_cli

    root = make(tmp_path, monkeypatch, "local")  # the recall of the command runs the configured vector backend
    CHANGES["edit"](root)
    capsys.readouterr()
    assert mm_cli.main(["recall", QUERY]) == 0
    out = capsys.readouterr()
    assert vector_row_source.CHANGED_SENTENCE in out.err, out.err
    assert vector_row_source.CHANGED_SENTENCE not in out.out  # stdout stays the JSON of the rows
    json.loads(out.out)


def test_the_store_marker_reads_as_a_sentence() -> None:
    """The marker of rows held back from a store that cannot be read: its words, as one sentence, and nothing more."""
    marked = store_unavailable.judge("/ws", [{"_id": "D-20261223-001"}], {"unreadable": True})
    said = partial_answer.sentence(getattr(marked, "degraded", None))
    assert said == "The store of this workspace cannot be read now: no row of it was checked, so none is served.", said


@pytest.mark.parametrize("marker", [None, {}, {"leg": "vector", "reason": "unavailable"}, {"message": ""}, {"message": 3}])
def test_a_marker_with_no_sentence_gives_none(marker: Any) -> None:
    assert partial_answer.sentence(marker) is None
