# Copyright 2026 STARGA, Inc.
"""A search finds the memories of sealed files, serves only what may be served, and writes none of their words down."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.sqlite_index import build_index
from mind_mem.storage.refusal import StoreRefused

PASSPHRASE = "made for this test only"


def _block(number: int, statement: str, status: str = "active") -> str:
    return (
        f"\n[D-20260101-{number:03d}]\nDate: 2026-01-0{number}\nStatus: {status}\nScope: global\nStatement: {statement}\n"
        "Rationale: made\nSupersedes: none\nTags: none\nSources: none\n"
    )


@pytest.fixture(params=["scan", "sqlite", "hybrid"])
def sealed(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A workspace that was sealed before the first search, with one more decision in a plain file."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    ws = str(tmp_path / "ws")
    init(ws)
    path = Path(ws, "mind-mem.json")
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("block_store", {})["backend"] = "encrypted"
    config.setdefault("recall", {})["backend"] = request.param
    path.write_text(json.dumps(config), encoding="utf-8")
    with Path(ws, "decisions", "DECISIONS.md").open("a", encoding="utf-8") as handle:
        handle.write(_block(1, "The quartz lamp is repaired in winter.") + _block(2, "The quartz lamp was sold.", "revoked"))
        handle.write(_block(4, "The quartz lamp was never here.", "quarantined"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    shutil.copytree(ws, ws + "-plain")
    encrypt_workspace(ws)
    assert Path(ws, "decisions", "DECISIONS.md").read_bytes().startswith(b"MMENC1")
    return ws


def _ids(ws: str, words: str) -> list[str]:
    return [hit["_id"] for hit in recall(ws, words, limit=10)]


def _holds(ws: str, word: bytes) -> list[str]:
    found = []
    for folder, _dirs, names in os.walk(ws):
        found += [os.path.join(folder, name) for name in names if word in Path(folder, name).read_bytes()]
    return found


def test_a_search_finds_a_sealed_memory_and_leaves_no_word_of_it(sealed: str) -> None:
    before = _ids(sealed + "-plain", "quartz lamp")
    assert "D-20260101-001" in before and "D-20260101-004" not in before, "the control: the same files, not sealed"
    assert _ids(sealed, "quartz lamp") == before
    build_index(sealed, incremental=False)
    assert _ids(sealed, "quartz lamp") == before, "also with an index, which holds no word of a sealed file"
    assert _holds(sealed, b"quartz") == []


def test_a_plain_file_beside_the_sealed_ones_is_found_too(sealed: str) -> None:
    Path(sealed, "memory", "INGEST.md").write_text("# made\n" + _block(3, "The granite table is new."), encoding="utf-8")
    build_index(sealed, incremental=False)
    assert _ids(sealed, "granite table") == ["D-20260101-003"]
    assert "D-20260101-001" in _ids(sealed, "quartz lamp")


@pytest.mark.parametrize("passphrase", ["another passphrase", ""])
def test_without_the_right_passphrase_a_search_refuses_and_is_not_empty(
    sealed: str, monkeypatch: pytest.MonkeyPatch, passphrase: str
) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=10)


def test_a_sealed_file_that_somebody_changed_stops_the_search(sealed: str) -> None:
    path = Path(sealed, "decisions", "DECISIONS.md")
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=10)


@pytest.mark.parametrize("door", ["mm", "mcp", "served"])
def test_no_door_of_the_search_writes_the_text_or_the_question_down(
    sealed: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], door: str
) -> None:
    """The question stands beside the ids of its hits, so its words would say what the sealed file holds."""
    monkeypatch.setenv("MIND_MEM_WORKSPACE", sealed)
    question = "quartz lamp"
    if door == "mm":
        from mind_mem import mm_cli

        assert mm_cli.main(["recall", question]) == 0
        answer = capsys.readouterr().out
    elif door == "mcp":
        pytest.importorskip("fastmcp")
        from mind_mem.mcp.tools.recall import recall as tool

        answer = str(tool(question))
    else:
        from mind_mem.http_transport import _handle_query

        answer = json.dumps(_handle_query(sealed, {"query": question})[1])
    assert "D-20260101-001" in answer, "the control: the door serves the memory"
    assert _holds(sealed, b"quartz") == []
