# Copyright 2026 STARGA, Inc.
"""What the answer says about ``recall.backend``: the vector leg that the setting turns off, an unknown word, and a
workspace that the real init made, with only vector recall switched on, at every door.

The embedder is the fixed stub of the search exit tests: no model is loaded and no network is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _search_exits import _stub
from test_one_backend_setting import DOORS, _legs, _open_doors, _workspace

from mind_mem.init_workspace import init
from mind_mem.recall_vector import VectorBackend

OFF = "recall.vector_enabled is false, so the vector leg of the hybrid search is off"
UNKNOWN = "recall.backend 'hybird' is not a known backend, so it is read as not set"
#: Words that no block holds: only the vector leg can find a block for them.
MEANING = "orbital tangerine"


def _said(root: str, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """What each door says, beside its rows: the markers of ``recall()``, the stderr of a command, or the warnings."""
    from mind_mem.api import rest
    from mind_mem.api.grpc_server import RecallRequest, handle_recall
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl
    from mind_mem.recall import recall

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    found = recall(root, "zebra launch", limit=5)
    said = {"python": json.dumps(getattr(found, "degraded", None))}
    for door in ("mm recall", "recall command"):
        DOORS[door](root)
        said[door] = capsys.readouterr().err
    with use_workspace(root):
        said["mcp"] = json.dumps(json.loads(_recall_impl("zebra launch")).get("warnings"))
        said["grpc"] = json.dumps(json.loads(handle_recall(RecallRequest(query="zebra launch")).payload).get("warnings"))
    app = rest.create_app(root, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    with TestClient(app, raise_server_exceptions=True) as client:
        said["rest"] = json.dumps(client.post("/v1/recall", json={"query": "zebra launch"}).json().get("warnings"))
    return said


@pytest.mark.parametrize(("value", "enabled", "sentence"), [("hybrid", False, OFF), ("hybird", True, UNKNOWN)], ids=["off", "unknown"])
def test_every_door_says_why_its_legs_differ_from_the_word(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
    enabled: bool,
    sentence: str,
) -> None:
    _open_doors(monkeypatch)
    said = _said(_workspace(tmp_path, monkeypatch, value, enabled), capsys)
    missing = {door: text[:400] for door, text in said.items() if sentence.lower() not in text.lower()}  # a sentence may start upper case
    assert not missing, missing


def test_the_plain_settings_say_nothing_about_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _open_doors(monkeypatch)
    said = _said(_workspace(tmp_path, monkeypatch, "bm25", None), capsys)
    assert not any("recall.backend" in text or "recall.vector_enabled" in text for text in said.values()), said


@pytest.mark.parametrize("door", list(DOORS))
def test_a_workspace_from_init_with_vector_recall_on_finds_a_block_by_its_meaning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], door: str
) -> None:
    """``mind-mem-init`` writes ``backend: bm25``; switching on ``vector_enabled`` alone brings the vector search."""
    import test_one_backend_setting as doors

    _open_doors(monkeypatch)
    root = str(tmp_path / "ws")
    init(root)
    path = Path(root, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["recall"]["backend"] == "bm25"
    config["recall"]["vector_enabled"] = True
    path.write_text(json.dumps(config), encoding="utf-8")
    Path(root, "decisions/DECISIONS.md").write_text(
        "[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: The launch of the comet probe moved to spring.\n\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(VectorBackend, "embed", _stub)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", _stub)
    VectorBackend(config["recall"]).index(root)
    monkeypatch.setattr(doors, "QUERY", MEANING)  # each door must answer with rows: only the vector leg has any
    ran: set[str] = _legs(monkeypatch, lambda: DOORS[door](root))
    capsys.readouterr()
    assert "vector" in ran, f"{door}: {sorted(ran)}"
