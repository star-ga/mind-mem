# Copyright 2026 STARGA, Inc.
"""The record an erase logs, and the retire allow-list that later code cannot change."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

S, D1, D2 = "D-20260101-801", "D-20260101-802", "D-20260101-803"


def _blk(block_id: str, extra: str = "") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}{extra}\nStatus: active\n\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk(S) + _blk(D1, f"\nDerivedFrom: {S}") + _blk(D2, f"\nDerivedFrom: {D1}"))
    return root


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_an_erase_logs_one_record_of_its_counts_under_the_closure_component(ws: str) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    handler = _Records()
    logger = logging.getLogger("mind-mem.derivation_closure")
    logger.addHandler(handler)
    try:
        with use_workspace(ws):
            reply: dict[str, Any] = json.loads(delete_memory_item(S, rationale="erase the source block"))
    finally:
        logger.removeHandler(handler)
    assert reply.get("status") == "deleted", reply
    done = [r for r in handler.records if r.getMessage() == "derived_blocks_tombstoned"]
    assert len(done) == 1, [r.getMessage() for r in handler.records]
    assert getattr(done[0], "component", None) == "derivation_closure"
    assert getattr(done[0], "data", None) == {"sources": 1, "tombstoned": 2}
    assert done[0].levelno == logging.INFO


def test_the_retire_allow_list_cannot_be_extended_at_run_time() -> None:
    from mind_mem.derivation_closure import RETIRE_DOORS

    assert RETIRE_DOORS == frozenset({"mind_mem.compaction:compact_signals"})
    with pytest.raises(AttributeError):
        RETIRE_DOORS.add("mind_mem.plugin:my_delete")  # type: ignore[attr-defined]


def test_rebinding_the_compaction_door_later_does_not_change_which_code_retires(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    from mind_mem import compaction
    from mind_mem.derivation_closure import ERASE, RETIRE, door_class

    door = inspect.unwrap(compaction.compact_signals).__code__
    assert door_class(door) == RETIRE

    def impostor(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(compaction, "compact_signals", impostor)
    assert door_class(impostor.__code__) == ERASE, "a function bound later under the door's name does not retire"
    assert door_class(door) == RETIRE, "the door's own code keeps its class"
