# Copyright 2026 STARGA, Inc.
"""The refusal and the failure paths of the recall call stores.

* ``close_with_call`` outside a running call refuses, and closes the store it
  was handed, so a wiring error neither passes nor leaks.
* After a call returns, its stack is gone: a later store is refused, not put
  on a stack that will never close.
* ``open_block_meta`` outside a running call raises the refusal and builds no
  store; it is not logged away as an init failure.
* A store that cannot be opened (``.mind-mem`` is a regular file) gives None,
  and recall still serves.
* The check for a stale index closes its connection when it fails.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem import recall_call_stores, sqlite_index
from mind_mem.block_metadata import BlockMetadataManager
from mind_mem.init_workspace import init


class _Store:
    def __init__(self, path: str = "") -> None:
        self.path = path
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Log:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, event: str, **_: Any) -> None:
        self.warnings.append(event)


def _workspace(tmp_path: Path) -> str:
    ws = tmp_path / "ws"
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as f:
        f.write("[D-20261201-001]\nType: Decision\nStatement: plan about the harbour\nStatus: active\n\n")
    return str(ws)


def test_outside_a_call_the_store_is_refused_and_closed() -> None:
    store = _Store()
    with pytest.raises(RuntimeError, match="outside a call"):
        recall_call_stores.close_with_call(store)
    assert store.closed


def test_after_a_call_returns_its_stack_is_gone() -> None:
    inner = _Store()

    @recall_call_stores.closes_call_stores
    def call() -> None:
        recall_call_stores.close_with_call(inner)

    call()
    assert inner.closed
    later = _Store()
    with pytest.raises(RuntimeError, match="outside a call"):
        recall_call_stores.close_with_call(later)
    assert later.closed


def test_open_block_meta_outside_a_call_raises_and_builds_nothing(tmp_path: Path) -> None:
    built: list[_Store] = []
    log = _Log()

    def manager(path: str) -> _Store:
        built.append(_Store(path))
        return built[-1]

    with pytest.raises(RuntimeError, match="outside a call"):
        recall_call_stores.open_block_meta(str(tmp_path), manager, log)
    assert built == [] and log.warnings == []


def test_a_store_that_cannot_be_opened_gives_none(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    blocked = os.path.join(ws, ".mind-mem")
    if os.path.isdir(blocked):
        os.rename(blocked, blocked + ".moved")
    Path(blocked).write_text("not a directory", encoding="utf-8")
    log = _Log()

    @recall_call_stores.closes_call_stores
    def call() -> Any:
        return recall_call_stores.open_block_meta(ws, BlockMetadataManager, log)

    assert call() is None
    assert log.warnings == ["block_metadata_init_failed"]


def test_recall_still_serves_when_the_store_cannot_be_opened(tmp_path: Path) -> None:
    from mind_mem._recall_core import recall

    ws = _workspace(tmp_path)
    blocked = os.path.join(ws, ".mind-mem")
    if os.path.isdir(blocked):
        os.rename(blocked, blocked + ".moved")
    Path(blocked).write_text("not a directory", encoding="utf-8")
    assert [h.get("_id") for h in recall(ws, "harbour plan", limit=5)] == ["D-20261201-001"]


@pytest.mark.parametrize("error", [None, OSError("the disk"), sqlite3.OperationalError("the index")])
def test_the_check_for_a_stale_index_closes_its_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    ws = _workspace(tmp_path)
    sqlite_index.build_index(ws, incremental=False)
    opened: list[sqlite3.Connection] = []
    connect = sqlite_index._connect

    def kept(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        opened.append(connect(*args, **kwargs))
        return opened[-1]

    def changed(*_: Any, **__: Any) -> list[str]:
        if error is not None:
            raise error
        return []

    monkeypatch.setattr(sqlite_index, "_connect", kept)
    monkeypatch.setattr(sqlite_index, "_get_changed_files", changed)
    assert sqlite_index.is_stale(ws) is (error is not None)
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")
