# Copyright 2026 STARGA, Inc.
"""More reads of shared files: each waits for the replace, and a refusal that does not end is no "absent".

The rows are run like those of ``test_file_share_state_files.py``: the open is
refused three times, and the reader gives the true state. The last tests hold
the readers that used to turn a refusal into another answer: a good feedback
file was moved away as corrupt, and a chain seal was reported as absent.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import types
import uuid
from pathlib import Path
from typing import Callable
from unittest import mock

import pytest
from test_file_share import BLOCK, PASSPHRASE, _refuse_open, _refuse_replace, _workspace, clock  # noqa: F401 - a fixture
from test_file_share_state_files import RECORD, _put, _text, _w_sealed

from mind_mem import (
    block_store,
    block_store_encrypted,
    category_distiller,
    derivation_closure,
    encryption,
    extraction_feedback,
    hash_chain_v2,
    memory_index,
    recall_vector,
    served_ledger,
    vector_sqlite_generation,
    write_ahead_log,
)
from mind_mem.agent_bridge import VaultBridge


def _r_vault_note_with_a_bad_byte(ws):
    path = os.path.join(ws, "n.md")
    Path(path).write_bytes(b"---\nid: D-1\n---\nbo\xffdy\n")
    return path, lambda: ["bo\ufffddy" in b.body for b in VaultBridge(vault_root=ws).scan()] == [True]


def _r_salt(ws):
    salt = encryption.EncryptionManager(ws, PASSPHRASE)._get_or_create_salt()
    path = os.path.join(encryption.EncryptionManager(ws, PASSPHRASE)._keys_dir, "salt")
    manager = encryption.EncryptionManager(ws, PASSPHRASE)
    return path, lambda: manager._get_or_create_salt() == salt


def _r_previous_salt(ws):
    manager = encryption.EncryptionManager(ws, PASSPHRASE)
    path = os.path.join(manager._keys_dir, "salt.previous")
    Path(path).write_bytes(b"s" * encryption._SALT_SIZE)
    keys = manager._previous_keys()
    return path, lambda: keys is not None and manager._previous_keys() == keys


def _r_wal_replay(ws):
    """The entry that replay reads reaches the rollback, and replay counts it as closed."""
    path = _put(os.path.join(ws, ".mind-mem-wal", "e.json"), {"status": "pending", "id": "the-entry"})
    closed: list[str] = []

    class _Log(write_ahead_log.WAL):
        def rollback(self, entry_id: str) -> bool:
            closed.append(entry_id)
            return True

    return path, lambda: _Log(ws).replay() == 1 and closed == ["e"]  # by the name of its file


def _r_mark_sealed(ws):
    path, write, landed = _w_sealed(ws)
    return path, lambda: write() is None and landed()


def _r_index_page(ws):
    path = _put(os.path.join(ws, "INDEX.md"), "the page")
    return path, lambda: memory_index._write_if_changed(path, "the page") is False


def _r_manifest_print(ws):
    out = io.StringIO()

    def printed() -> bool:
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "argv", ["category_distiller", ws, "--json"]):
            category_distiller.main()
        return isinstance(json.loads(out.getvalue()), dict)

    return os.path.join(ws, "categories", "_manifest.json"), printed


def _r_closure_ceiling(ws):
    path = os.path.join(ws, "mind-mem.json")
    _put(path, {"derivation_closure": {"max_closure": 7}})
    return path, lambda: derivation_closure.closure_ceiling(ws) == 7


def _r_chain_seal(ws):
    db = os.path.join(ws, "chain.db")
    hash_chain_v2.write_head(db, "ab")
    return hash_chain_v2.head_path(db), lambda: hash_chain_v2.verify_head(db).recorded == "ab"


READERS: list[Callable] = [value for name, value in sorted(globals().items()) if name.startswith("_r_")]


@pytest.mark.parametrize("site", READERS, ids=lambda f: f.__name__[3:])
def test_a_read_waits_for_the_replace_of_its_file(site, tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    path, reads_true_state = site(_workspace(tmp_path))
    refused = _refuse_open(monkeypatch, path, 3)
    assert reads_true_state()
    assert len(refused) == 3 and clock.sleeps == 3


class _VectorTable:
    """A connection to the vector tables: it takes each write, keeps the metadata rows and answers a search with one row."""

    def __init__(self, meta: dict) -> None:
        self.meta = meta

    def execute(self, sql: str, params: tuple = ()) -> _VectorTable:
        self.sql = sql
        if "INTO vec_meta_info" in sql:
            self.meta[params[0]] = params[1]
        return self

    def fetchall(self) -> list[tuple]:
        if "MATCH" in self.sql:
            return [("D-20261221-001", 0.0)]
        return list(self.meta.items()) if "FROM vec_meta_info" in self.sql else []

    commit = close = lambda self: None  # noqa: E731


def test_the_vector_metadata_is_written_and_read_while_the_other_side_has_it_open(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    """The real index build and the real search; only the vector extension and the embedder are stood in for."""
    ws = _workspace(tmp_path)
    monkeypatch.setitem(sys.modules, "sqlite_vec", types.SimpleNamespace(serialize_float32=lambda _vector: b""))
    monkeypatch.setattr(vector_sqlite_generation, "uuid4", lambda: uuid.UUID(int=1))  # the name of the metadata file
    backend = recall_vector.VectorBackend({"provider": "sqlite_vec"})
    meta_rows: dict = {}
    stand_ins = {
        "_connect_sqlite_vec": lambda *_a, **_k: _VectorTable(meta_rows),
        "_ensure_cache_tables": lambda _conn: None,
        "_get_cached_embedding": lambda *_a: [1.0],
        "_invalidate_cache_for_model": lambda *_a: 0,
        "_embed_for_provider": lambda texts: [[1.0] for _text in texts],
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(backend, name, stand_in)
    path = _put(vector_sqlite_generation.meta_path(ws, uuid.UUID(int=1).hex), {})
    replaced = _refuse_replace(monkeypatch, path, 3)
    backend._index_sqlite_vec(ws, [{**RECORD, "excerpt": "the kept block", "status": "active"}], ["text"])
    assert len(replaced) == 3 and clock.sleeps == 3
    opened = _refuse_open(monkeypatch, path, 3)
    assert [hit["excerpt"] for hit in backend._search_sqlite_vec(ws, "q", 5, True)] == ["the kept block"]
    assert len(opened) == 3 and clock.sleeps == 6


def test_a_feedback_file_that_stays_refused_is_neither_moved_nor_overwritten(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    stats = {"m:facts:general": {"total": 3, "empty": 1, "total_output": 2, "total_latency_ms": 3.0}}
    path = _put(str(tmp_path / "feedback.json"), {"records": [{"n": 1}], "stats": stats})
    kept = _text(path)
    with monkeypatch.context() as patch:
        _refuse_open(patch, path, 10**6)
        store = extraction_feedback.ExtractionFeedback(path=path)
        store.record("m", "facts", 1, 0, 2.0)
        store.flush()
    assert _text(path) == kept and os.listdir(tmp_path) == ["feedback.json"]
    store.flush()  # the file opens again: its history comes first, then the record that waited
    saved = json.loads(_text(path))
    assert [row.get("n") for row in saved["records"]] == [1, None]
    assert saved["stats"]["m:facts:general"] == {"total": 4, "empty": 2, "total_output": 2, "total_latency_ms": 5.0}


@pytest.mark.parametrize("then", ["gone", "bad byte"])
def test_a_feedback_file_that_goes_away_after_a_refused_open_is_saved_again(tmp_path, clock, monkeypatch, then) -> None:  # noqa: F811
    path = _put(str(tmp_path / "feedback.json"), {"records": [], "stats": {}})
    with monkeypatch.context() as patch:
        _refuse_open(patch, path, 10**6)
        store = extraction_feedback.ExtractionFeedback(path=path)
        store.record("m", "facts", 1, 0, 2.0)
    os.unlink(path) if then == "gone" else Path(path).write_bytes(b"\xff")
    store.flush()
    assert json.loads(_text(path))["stats"]["m:facts:general"]["total"] == 1


def test_a_corpus_file_that_stays_refused_is_not_an_unsealed_corpus(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = _workspace(tmp_path)
    store = block_store_encrypted.EncryptedBlockStore(ws, passphrase=PASSPHRASE)
    sealed = _put(os.path.join(ws, "decisions", "DECISIONS.md"), "[D-20261221-001]\nStatement: one\n")
    assert not store._corpus_is_sealed(), "control: no sealed file yet"
    encryption.EncryptionManager(ws, PASSPHRASE).encrypt_file(sealed)
    assert store._corpus_is_sealed()
    _refuse_open(monkeypatch, sealed, 10**6)
    with pytest.raises(PermissionError):
        store._corpus_is_sealed()


def test_a_corpus_file_that_went_away_has_no_vote(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path)
    store = block_store_encrypted.EncryptedBlockStore(ws, passphrase=PASSPHRASE)
    monkeypatch.setattr(store, "list_blocks", lambda: [os.path.join(ws, "decisions", "GONE.md")])
    assert store._corpus_is_sealed() is False


def test_a_chain_seal_that_stays_refused_is_not_an_absent_seal(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    db = str(tmp_path / "chain.db")
    assert hash_chain_v2.read_head(db) is None and hash_chain_v2.verify_head(db).ok, "control: no seal at all"
    hash_chain_v2.HashChainV2(db).append("D-1", "create", "content")
    assert hash_chain_v2.verify_head(db).sealed
    _refuse_open(monkeypatch, hash_chain_v2.head_path(db), 10**6)
    with pytest.raises(PermissionError):
        hash_chain_v2.read_head(db)
    verdict = hash_chain_v2.verify_head(db)
    assert not verdict.ok and "chain.head is unreadable (PermissionError)" in verdict.reason, verdict


def test_a_served_seal_that_stays_refused_is_not_an_absent_seal(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    ws = str(tmp_path)
    assert served_ledger.verify_served_chain(ws).ok, "control: no ledger at all"
    os.makedirs(os.path.dirname(served_ledger._head_path(ws)))
    served_ledger._write_head(ws, served_ledger.GENESIS_ROW_HASH)
    _refuse_open(monkeypatch, str(served_ledger._head_path(ws)), 10**6)
    verdict = served_ledger.verify_served_chain(ws)
    assert not verdict.ok and "unreadable (PermissionError)" in verdict.reason, verdict


#: Reads its file in a loop until the parent closes the pipe, as a recall does while a write lands.
LOOP = """import sys, threading
stop = threading.Event()
threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
print('reads', flush=True)
while not stop.is_set():
    try:
        open(sys.argv[1], 'rb').read()
    except PermissionError:
        pass
"""


def test_each_write_lands_while_three_readers_loop(tmp_path) -> None:
    """The measurement of the changelog, shorter: with a plain ``os.replace`` most of these writes are refused on Windows."""
    path = os.path.join(_workspace(tmp_path), "decisions", "DECISIONS.md")
    Path(path).write_text("old\n", encoding="utf-8")
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True, "encoding": "utf-8"}
    readers = [subprocess.Popen([sys.executable, "-c", LOOP, path], **pipes) for _number in range(3)]
    try:
        assert [reader.stdout.readline().strip() for reader in readers] == ["reads"] * 3
        for number in range(40):
            block_store._atomic_write(path, f"{BLOCK}{number}\n")
    finally:
        for reader in readers:
            reader.communicate(timeout=30)
    assert Path(path).read_text(encoding="utf-8") == f"{BLOCK}39\n"
