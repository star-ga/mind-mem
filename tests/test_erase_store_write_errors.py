# Copyright 2026 STARGA, Inc.
"""A store that refuses the tombstone write, and the counts an erase of more than one source logs.

A refusal of the store (its own error type, or a plain value error of a row it rejects) becomes the erase
refusal with the store's text, and the derived copy stays as it was. The log record counts every source.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_create import BlockStoreError
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_closure import ClosureRefused, plan_delete, tombstone_closure
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

S, T, X = "D-20260101-961", "D-20260101-962", "D-20260101-963"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n{1}\n"


class _Gate:
    def admit_batch(self, **_: Any) -> Any:
        return nullcontext()


class _Refusing(MarkdownBlockStore):
    """The workspace store, except that each write raises the given error."""

    def __init__(self, workspace: str, error: Exception) -> None:
        super().__init__(workspace)
        self.error = error

    def write_block(self, block: dict[str, Any]) -> str:
        raise self.error


def _workspace(tmp_path: Path, derived_from: str) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S, "") + BLOCK.format(T, "") + BLOCK.format(X, f"DerivedFrom: {derived_from}\n"))
    return ws


@pytest.mark.parametrize(
    "error",
    [BlockStoreError("the store refused the write"), ValueError("the row was rejected")],
    ids=["store-error", "value-error"],
)
def test_a_store_that_refuses_the_tombstone_write_refuses_the_erase(tmp_path: Path, error: Exception) -> None:
    ws = _workspace(tmp_path, S)
    plan = plan_delete(ws, [S])
    assert set(plan.reached) == {X}
    store = _Refusing(ws, error)
    copies = {bid: tuple(replace(copy, corpus=replace(copy.corpus, store=store)) for copy in held) for bid, held in plan.copies.items()}
    before = (Path(ws) / "decisions" / "DECISIONS.md").read_text(encoding="utf-8")
    with pytest.raises(ClosureRefused) as caught:
        tombstone_closure(_Gate(), replace(plan, copies=copies), "ops", "decisions/DECISIONS.md")
    assert caught.value.__cause__ is error
    assert str(caught.value) == (
        f"refusing the erase: derived block {X} in the workspace root cannot be tombstoned ({error}); the source was not removed"
    )
    assert (Path(ws) / "decisions" / "DECISIONS.md").read_text(encoding="utf-8") == before


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_the_log_record_counts_each_source_of_a_batch(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, f"{S}, {T}")
    plan = plan_delete(ws, [S, T])
    handler = _Records()
    logger = logging.getLogger("mind-mem.derivation_closure")
    logger.addHandler(handler)
    try:
        assert tombstone_closure(get_gate(ws), plan, "ops", "decisions/DECISIONS.md") == (X,)
    finally:
        logger.removeHandler(handler)
    done = [r for r in handler.records if r.getMessage() == "derived_blocks_tombstoned"]
    assert len(done) == 1
    data = getattr(done[0], "data", None)
    assert data == {"sources": 2, "tombstoned": 1}
    assert type(data["sources"]) is int


class _RowStore:
    """A row store with no replica list (the attribute is set, to None), as a store with replication off can hold."""

    _replicas = None

    def get_all(self, active_only: bool = False) -> list[dict[str, Any]]:
        return [{"_id": X, "Status": "active", "DerivedFrom": S}]


def test_a_row_store_whose_replica_list_is_none_is_read() -> None:
    from mind_mem.derivation_corpora import Corpus, corpus_copies

    corpus = Corpus("", _RowStore(), None)
    blocks, copies = corpus_copies([corpus])
    assert blocks == [{"_id": X, "Status": "active", "DerivedFrom": S}]
    assert [(copy.corpus, copy.path, copy.status) for copy in copies[X]] == [(corpus, None, "active")]
