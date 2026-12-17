# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A WAL entry file that cannot be read never stops the replay: it is counted, logged and named, and the good entries settle.

The replay runs at the start of each apply and in ``mm wal-replay``. An
entry that is not UTF-8 text, or that nests too deep for the JSON reader,
counts as failed, logs ``wal_entry_unreadable`` with its file name, and the
replay settles the pending entry beside it. ``mm wal-replay`` then reports
the entry as unreadable instead of raising.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from test_wal_replay_per_record import _legacy_entry, ws  # noqa: F401  (ws is a fixture)

from mind_mem import wal_resolve, write_ahead_log

BAD = {
    "not-utf8.json": b'{"id": "not-utf8", "status": "pending", "note": "\xff\xfe"}',
    "too-deep.json": b"[" * 200_000 + b"]" * 200_000,
}


class _Spy:
    """A logger that records each error and info event with its fields."""

    def __init__(self) -> None:
        self.errors: list[tuple[str, dict[str, Any]]] = []
        self.infos: list[tuple[str, dict[str, Any]]] = []

    def error(self, event: str, **fields: Any) -> None:
        self.errors.append((event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self.infos.append((event, fields))


def _plant(ws: str, name: str) -> str:
    """One good pending 5.0.3 entry (its file equals its copy, so it closes) and one entry file that cannot be read."""
    wal, entry_id, _target = _legacy_entry(ws, change=False)
    with open(os.path.join(wal.wal_dir, name), "wb") as handle:
        handle.write(BAD[name])
    return entry_id


@pytest.mark.parametrize("name", sorted(BAD))
def test_the_replay_counts_an_unreadable_entry_as_failed_and_settles_the_good_one(ws, monkeypatch, name) -> None:
    entry_id = _plant(ws, name)
    spy = _Spy()
    monkeypatch.setattr(write_ahead_log, "_log", spy)
    wal = write_ahead_log.WAL(ws)
    assert wal.replay() == 1, "the good pending entry was not settled"
    assert not os.path.exists(os.path.join(wal.wal_dir, entry_id + ".json"))
    assert ("wal_entry_unreadable", name) in [(event, fields.get("entry")) for event, fields in spy.errors], spy.errors
    assert ("wal_replay_complete", {"entries": 1, "failed": 1}) in spy.infos, spy.infos
    assert (wal.pending_count(), wal.unreadable_count()) == (0, 1)


@pytest.mark.parametrize("name", sorted(BAD))
def test_mm_wal_replay_names_an_unreadable_entry_and_settles_the_good_one(ws, name) -> None:
    entry_id = _plant(ws, name)
    ok, message = wal_resolve.wal_replay(ws)
    assert not ok, message
    assert message.startswith("settled 1") and "still pending: 0 entry(ies)" in message and "1 unreadable" in message, message
    assert not os.path.exists(os.path.join(ws, ".mind-mem-wal", entry_id + ".json"))
