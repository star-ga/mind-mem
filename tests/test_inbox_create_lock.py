# Copyright 2026 STARGA, Inc.
"""Two drops that mint one inbox id at the same time keep two records: the create-only check and its write hold one lock.

``MarkdownCreateMixin.create_block`` checks that the id is free and writes
under ``FileLock(<file>.create)``. Without that lock two drops both find the
id free, and the second ``write_block`` replaces the first record while both
calls report success (5 of 6 drops were lost in a measurement with the lock
removed). The test widens the window between the check and the write, so the
lock is the only thing that keeps both records.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone

import pytest

from mind_mem import block_store, inbox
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


def test_two_drops_racing_for_one_id_keep_both_records(workspace, tmp_path, monkeypatch) -> None:
    real = block_store._locate_block_in_text

    def slow_locate(text, block_id):  # every look-up of a record takes long, so two creators overlap
        time.sleep(0.2)
        return real(text, block_id)

    monkeypatch.setattr(block_store, "_locate_block_in_text", slow_locate)
    texts = [f"Drop number {i}: the content of sender {i}." for i in range(2)]
    files = []
    for i, text in enumerate(texts):
        folder = tmp_path / f"sender{i}"
        folder.mkdir()
        (folder / "notes.txt").write_text(text, encoding="utf-8")
        files.append(str(folder / "notes.txt"))
    start, results = threading.Barrier(2), {}

    def drop(i: int) -> None:
        start.wait()
        try:
            results[i] = inbox.ingest_text_file(workspace, files[i])
        except Exception as exc:  # a loud refusal is reported, never a pass
            results[i] = exc

    threads = [threading.Thread(target=drop, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert all(isinstance(r, str) for r in results.values()) and len(results) == 2, results
    blocks = get_block_store(workspace).get_all(active_only=False)
    statements = [str(b.get("Statement")) for b in blocks if str(b["_id"]).startswith("INBOX-")]
    for text in texts:
        assert statements.count(text) == 1, f"a drop was replaced by the other one: {statements}"
