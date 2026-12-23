"""The sqlite-vec copies of a sealed file go, and a vector index with no block left is emptied.

The sqlite-vec provider keeps each block's vector, its cached embedding (with
the SHA-256 of its text) and its fields, the excerpt among them, beside the
recall index. The seal run removes them for each file it seals, and the
builder drops the cached embedding of a block that is no longer indexed. When
no block is left to index, as when each file is sealed, the local and the
sqlite-vec index are emptied instead of being left as they were.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, SEALED_ID, SEALED_SECRET, make_workspace, seal

sqlite_vec = pytest.importorskip("sqlite_vec")


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _backend(ws: Path, monkeypatch: pytest.MonkeyPatch, provider: str):  # type: ignore[no-untyped-def]
    from mind_mem.recall_vector import VectorBackend

    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["recall"] = {"backend": "bm25", "provider": provider, "index_path": ".mind-mem-vectors"}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    backend = VectorBackend(config["recall"])
    monkeypatch.setattr(backend, "_embed_for_provider", lambda texts: [[1.0, 0.0, 0.5] for _ in texts])
    return backend


def _vec_rows(ws: Path) -> dict[str, int]:
    conn = sqlite3.connect(ws / ".mind-mem-index" / "recall.db")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    try:
        return {
            t: conn.execute(f"SELECT COUNT(*) FROM {t} WHERE block_id = ?", (SEALED_ID,)).fetchone()[0]
            for t in ("embedding_cache", "vec_blocks")
        }  # noqa: S608
    finally:
        conn.close()


def _meta(ws: Path) -> str:
    return (ws / ".mind-mem-index" / "vec_meta.json").read_text(encoding="utf-8")


def test_the_seal_run_removes_the_sqlite_vec_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = make_workspace(tmp_path)
    _backend(ws, monkeypatch, "sqlite_vec").index(str(ws))
    assert _vec_rows(ws) == {"embedding_cache": 1, "vec_blocks": 1} and SEALED_SECRET in _meta(ws)
    assert encrypt_workspace(str(ws))["failed"] == 0
    assert _vec_rows(ws) == {"embedding_cache": 0, "vec_blocks": 0}
    assert SEALED_SECRET not in _meta(ws) and SEALED_ID not in _meta(ws)


def test_the_builder_drops_the_cached_embedding_of_a_sealed_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = make_workspace(tmp_path)
    backend = _backend(ws, monkeypatch, "sqlite_vec")
    backend.index(str(ws))
    seal(ws)  # sealed outside the seal run: the next build is what removes its copies
    backend.index(str(ws))
    assert _vec_rows(ws) == {"embedding_cache": 0, "vec_blocks": 0} and SEALED_SECRET not in _meta(ws)


@pytest.mark.parametrize("provider", ["local", "sqlite_vec"])
def test_with_no_block_left_the_index_is_emptied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    ws = make_workspace(tmp_path)
    backend = _backend(ws, monkeypatch, provider)
    backend.index(str(ws))
    seal(ws)
    seal(ws, "decisions/DECISIONS.md")  # each file sealed one by one: no block is left to index
    backend.index(str(ws))
    for path in [p for p in (ws / ".mind-mem-vectors").rglob("*") if p.is_file()] + [ws / ".mind-mem-index" / "vec_meta.json"]:
        if path.exists():
            assert SEALED_SECRET.encode() not in path.read_bytes(), path
    if provider == "sqlite_vec":
        assert _vec_rows(ws) == {"embedding_cache": 0, "vec_blocks": 0}


def _local_index(ws: Path) -> Path:
    path = ws / ".mind-mem-vectors" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_a_list_shaped_index_is_written_again_even_when_no_record_is_of_the_file(tmp_path: Path) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = make_workspace(tmp_path)
    legacy = [{"_id": "X-20260601-009", "text": f"a record with no vector {SEALED_SECRET}"}]  # no usable record: none of the file
    _local_index(ws).write_text(json.dumps(legacy), encoding="utf-8")
    assert encrypt_workspace(str(ws))["failed"] == 0
    assert SEALED_SECRET not in _local_index(ws).read_text(encoding="utf-8")


def test_a_list_shaped_vector_index_is_rewritten_without_the_sealed_block(tmp_path: Path) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = make_workspace(tmp_path)
    legacy = [
        {"_id": SEALED_ID, "embedding": [1.0, 0.0], "text": f"the task is private {SEALED_SECRET}"},
        {"_id": "D-20260601-001", "embedding": [0.0, 1.0], "text": "the decision stands"},
    ]
    _local_index(ws).write_text(json.dumps(legacy), encoding="utf-8")
    assert encrypt_workspace(str(ws))["failed"] == 0
    payload = json.loads(_local_index(ws).read_text(encoding="utf-8"))
    assert isinstance(payload, dict) and SEALED_SECRET not in json.dumps(payload)
    assert payload["blocks"] == [] and payload["embeddings"] == []  # each file was sealed: no legacy record stays


@pytest.mark.parametrize("body", ['{"blocks": [', '"a string"'], ids=["unreadable", "invalid-shape"])
def test_a_vector_index_that_cannot_be_read_fails_the_seal_of_each_file(tmp_path: Path, body: str) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace
    from mind_mem.encryption import has_magic

    ws = make_workspace(tmp_path)
    _local_index(ws).write_text(body + SEALED_SECRET, encoding="utf-8")
    report = encrypt_workspace(str(ws))
    assert report["failed"] == 2 and report["encrypted"] == 0, report
    assert not has_magic((ws / "tasks" / "TASKS.md").read_bytes())  # nothing is sealed over a copy that may stay
