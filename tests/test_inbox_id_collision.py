# Copyright 2026 STARGA, Inc.
"""Two inbox drops that mint one id keep two records; a drop sent twice keeps one.

An inbox id is the UTC second plus the file name, so two ``notes.txt`` files
from two folders dropped in one second mint the same id. The second drop
takes the next free id and the first record keeps its text.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from mind_mem import inbox
from mind_mem.block_create import block_digest
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

_FROZEN = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return _FROZEN


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(inbox, "datetime", _FrozenClock)
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


def _drop(tmp_path, folder: str, text: str) -> str:
    path = tmp_path / folder / "notes.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_two_drops_with_one_name_in_one_second_keep_both_records(workspace, tmp_path) -> None:
    first = inbox.ingest_text_file(workspace, _drop(tmp_path, "one", "Alpha notes: the first drop."))
    second = inbox.ingest_text_file(workspace, _drop(tmp_path, "two", "Bravo notes: the second drop."))
    assert first == "INBOX-20261204T120000Z-notes" and second == first + "-2"
    store = get_block_store(workspace)
    assert store.get_by_id(first)["Statement"] == "Alpha notes: the first drop."
    assert store.get_by_id(second)["Statement"] == "Bravo notes: the second drop."


def test_the_same_drop_sent_twice_is_one_record(workspace, tmp_path) -> None:
    path = _drop(tmp_path, "one", "Alpha notes: sent twice.")
    assert inbox.ingest_text_file(workspace, path) == inbox.ingest_text_file(workspace, path)
    ids = [b["_id"] for b in get_block_store(workspace).get_all(active_only=False) if str(b["_id"]).startswith("INBOX-")]
    assert ids == ["INBOX-20261204T120000Z-notes"]


def test_a_multi_line_drop_lands_and_reads_back(workspace, tmp_path) -> None:
    text = "Line one of the notes.\nLine two of the notes.\n\nA last paragraph."
    block_id = inbox.ingest_text_file(workspace, _drop(tmp_path, "one", text))
    stored = get_block_store(workspace).get_by_id(block_id)
    held = [str(stored["Statement"])] + [str(line) for line in stored.get("_unparsed", ())]
    assert all(line in held for line in text.splitlines() if line)  # every line is in the record
    assert len(block_digest(stored)) == 16


def test_an_exhausted_id_space_fails_loudly_and_replaces_nothing(workspace, tmp_path, monkeypatch) -> None:
    from mind_mem import inbox_write
    from mind_mem.block_create import BlockStoreError

    monkeypatch.setattr(inbox_write, "MAX_INBOX_IDS", 2)
    inbox.ingest_text_file(workspace, _drop(tmp_path, "one", "Alpha notes."))
    inbox.ingest_text_file(workspace, _drop(tmp_path, "two", "Bravo notes."))
    with pytest.raises(BlockStoreError, match="all taken"):
        inbox.ingest_text_file(workspace, _drop(tmp_path, "three", "Charlie notes."))
    assert get_block_store(workspace).get_by_id("INBOX-20261204T120000Z-notes")["Statement"] == "Alpha notes."


def test_a_retry_whose_store_listed_files_before_the_inbox_existed_returns_the_held_id(workspace, tmp_path, monkeypatch) -> None:
    from mind_mem import storage

    path = _drop(tmp_path, "one", "Alpha notes: one drop, retried by a process that looked early.")
    early = get_block_store(workspace)
    assert early.get_by_id("INBOX-none") is None  # lists the corpus files while memory/INBOX.md does not exist
    first = inbox.ingest_text_file(workspace, path)
    assert early.get_by_id(first) is None, "control: the early store must not see the landed record"
    monkeypatch.setattr(storage, "get_block_store", lambda _ws: early)
    assert inbox.ingest_text_file(workspace, path) == first
    monkeypatch.undo()
    ids = [b["_id"] for b in get_block_store(workspace).get_all(active_only=False) if str(b["_id"]).startswith("INBOX-")]
    assert ids == [first], "the retry stored the drop a second time"


def test_six_processes_sending_the_same_drop_store_it_once(tmp_path, monkeypatch) -> None:
    import multiprocessing

    from _write_workers import inbox_drop_worker

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace = str(tmp_path / "ws")
    os.makedirs(workspace)
    init(workspace)
    path = _drop(tmp_path, "one", "ONE document, sent by six retries at once.")
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        barrier = manager.Barrier(6)
        with ctx.Pool(6) as pool:
            returned = pool.map(inbox_drop_worker, [(workspace, path, barrier)] * 6)
    ids = [b["_id"] for b in get_block_store(workspace).get_all(active_only=False) if str(b["_id"]).startswith("INBOX-")]
    assert set(returned) == {"INBOX-20261204T120000Z-notes"} and ids == ["INBOX-20261204T120000Z-notes"], (returned, ids)
