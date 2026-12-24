"""The admin tool that seals one file seals a corpus file the way the seal run does.

`encrypt_file` sealed the file and left the text of its blocks in the recall
index, its write-ahead log, the vector index and the knowledge graph. For a
corpus file it now calls the one function that the seal run calls for each
file: the key is checked, the derived rows go, the file is sealed, the sealed
bytes must open to the text that was read, and the index is counted and
scrubbed. A file outside the corpus is refused (see test_sealed_set.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sealed_graph_helpers import GRAPH_TOKEN, graph_files_holding, graph_workspace
from _sealed_purge_helpers import JSON_TOKEN, SEALED_REL, files_holding, rows_of
from _sealed_workspace import PASSPHRASE, SEALED_SECRET

from mind_mem.encryption import EncryptionManager, has_magic


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _tool(path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    from mind_mem.mcp.tools.encryption import encrypt_file

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")  # an admin-scope tool
    return json.loads(encrypt_file(str(path)))


def test_the_tool_removes_every_derived_copy_of_a_corpus_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch)
    assert files_holding(ws, SEALED_SECRET) and graph_files_holding(ws, GRAPH_TOKEN)  # the copies are there first
    reply = _tool(ws / SEALED_REL, monkeypatch)
    assert reply.get("encrypted") is True, reply
    assert has_magic((ws / SEALED_REL).read_bytes())
    assert files_holding(ws, SEALED_SECRET) == [] and files_holding(ws, JSON_TOKEN) == []
    assert graph_files_holding(ws, GRAPH_TOKEN) == []
    assert rows_of(ws) == {}


def test_a_file_renamed_after_the_build_and_sealed_by_the_tool_keeps_no_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    renamed = ws / "tasks" / "RENAMED.md"
    (ws / SEALED_REL).rename(renamed)
    assert _tool(renamed, monkeypatch).get("encrypted") is True
    assert rows_of(ws, SEALED_REL) == {}  # the ids parsed from the file find the rows that its old path left


def test_a_file_outside_the_corpus_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    other = ws / "notes.txt"
    other.write_text("a note outside the corpus\n", encoding="utf-8")
    reply = _tool(other, monkeypatch)
    assert "encrypted" not in reply and "'notes.txt' is not one" in str(reply["error"])
    assert other.read_bytes() == b"a note outside the corpus\n"


def test_a_seal_whose_bytes_do_not_open_to_the_text_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_purge import seal_one

    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    real = EncryptionManager.decrypt_file
    monkeypatch.setattr(EncryptionManager, "decrypt_file", lambda self, p: real(self, p) + b"other")
    with pytest.raises(ValueError, match="changed while it was sealed"):
        seal_one(str(ws), EncryptionManager(str(ws), PASSPHRASE), str(ws / SEALED_REL), SEALED_REL)


def test_a_manager_without_the_workspace_key_seals_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.key_check import WorkspaceKeyError
    from mind_mem.sealed_purge import seal_one

    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    before = (ws / SEALED_REL).read_bytes()
    with pytest.raises(WorkspaceKeyError):
        seal_one(str(ws), EncryptionManager(str(ws), "not-the-passphrase-of-it"), str(ws / SEALED_REL), SEALED_REL)
    assert (ws / SEALED_REL).read_bytes() == before
    assert rows_of(ws) != {}  # the key is checked before any derived row goes: a refused seal removes nothing


def test_a_recall_file_with_side_tables_only_is_left_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    from _sealed_workspace import make_workspace

    ws = make_workspace(tmp_path, backend="encrypted")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    index = ws / ".mind-mem-index" / "recall.db"
    index.parent.mkdir(exist_ok=True)
    with sqlite3.connect(index) as conn:  # a calibration log and nothing of the index: no index was built here
        conn.execute("CREATE TABLE calibration (query TEXT, score REAL)")
        conn.execute("INSERT INTO calibration VALUES ('q', 0.5)")
    before = index.read_bytes()
    reply = _tool(ws / SEALED_REL, monkeypatch)
    assert reply.get("encrypted") is True, reply
    assert has_magic((ws / SEALED_REL).read_bytes())
    assert index.read_bytes() == before  # no table made, no row written, no count stored
