# Copyright 2026 STARGA, Inc.
"""The inbox archive never replaces an earlier original, and a retry racing a drop lands one record.

``_move_to_staging`` moved a processed drop to ``<staging>/<UTC second>/<name>``
with ``shutil.move``, which replaces on POSIX: two drops with one name in one
second kept only the second original (the source of a PDF, image or audio
record). A retry of a drop whose first copy landed between the retry's probe
and its create took the next id and stored the drop twice.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from mind_mem import inbox, inbox_archive, storage
from mind_mem.init_workspace import init

_FROZEN = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return _FROZEN


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(inbox, "datetime", _FrozenClock)
    monkeypatch.setattr(inbox_archive, "datetime", _FrozenClock)
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


def _drop(folder, text: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "notes.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def test_two_originals_with_one_name_in_one_second_are_both_archived(workspace, tmp_path) -> None:
    processed, failed = str(tmp_path / "processed"), str(tmp_path / "failed")
    first = inbox.process_file(workspace, _drop(tmp_path / "in", "Alpha notes."), processed_dir=processed, failed_dir=failed)
    second = inbox.process_file(workspace, _drop(tmp_path / "in", "Bravo notes."), processed_dir=processed, failed_dir=failed)
    assert first.block_id != second.block_id
    archived = sorted(os.listdir(os.path.join(processed, "20261204T120000Z")))
    assert archived == ["notes-2.txt", "notes.txt"]
    texts = {_read(os.path.join(processed, "20261204T120000Z", name)) for name in archived}
    assert texts == {"Alpha notes.", "Bravo notes."}, "an archived original was replaced"


def test_an_error_note_never_replaces_another_file(workspace, tmp_path) -> None:
    staging = str(tmp_path / "failed")
    one = inbox._move_to_staging(_drop(tmp_path / "a", "one"), staging, error_text="first error")
    two = inbox._move_to_staging(_drop(tmp_path / "b", "two"), staging, error_text="second error")
    assert {_read(one), _read(two)} == {"one", "two"}
    assert {_read(one + ".error.txt"), _read(two + ".error.txt")} == {"first error", "second error"}


def test_a_retry_racing_the_first_landing_of_a_drop_is_one_record(workspace, tmp_path, monkeypatch) -> None:
    path = _drop(tmp_path / "in", "Charlie notes: one drop, two senders.")
    block_id = inbox.ingest_text_file(workspace, path)
    real = storage.get_block_store(workspace)

    class ProbeMisses:  # the retry's probe ran before the first copy landed; its create then finds the id taken
        def __init__(self) -> None:
            self.missed = False

        def get_by_id(self, bid):
            if bid == block_id and not self.missed:
                self.missed = True
                return None
            return real.get_by_id(bid)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(storage, "get_block_store", lambda _ws: ProbeMisses())
    assert inbox.ingest_text_file(workspace, path) == block_id
    monkeypatch.undo()
    stored = [b["_id"] for b in storage.get_block_store(workspace).get_all(active_only=False) if str(b["_id"]).startswith(block_id)]
    assert stored == [block_id], f"the drop was stored twice: {stored}"
