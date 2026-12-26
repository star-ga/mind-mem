# Copyright 2026 STARGA, Inc.
"""A scope that changes more records than one evidence row lists writes more rows, so no digest is lost.

The limit of a row is set to 3 here. Each case writes, deletes or restores more
records than that in one scope and then changes a record by hand: the verifier
must find the change, in a record of the scope and in one that it did not touch.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any

import pytest
from test_landed_text_is_verified import CORPUS, OTHER, _edit, _green, _row, _text, ws  # noqa: F401  (ws: a fixture)

from mind_mem import landed_text
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.enums import IngestTier
from mind_mem.governance_gate import get_gate, unclosed_write_scopes
from mind_mem.verify_cli import verify_workspace

LIMIT = 3
IDS = [f"D-20250101-{n:03d}" for n in range(1, 9)]


@pytest.fixture(autouse=True)
def small_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(landed_text, "MAX_TEXTS", LIMIT)


def _write_many(path: str, ids: list[str]) -> None:
    from mind_mem.block_store import _atomic_write

    records = "".join(f"\n[{bid}]\nStatement: item {bid[-3:]}\nDate: 2025-01-01\nStatus: active\n" for bid in ids)
    with get_gate(path).admit_batch(action="WRITE", batch_id="many", block_ids=ids, content="many", tier=IngestTier.RESTAMP, actor="test"):
        _atomic_write(os.path.join(path, CORPUS), _text(path) + records)


def _rows(path: str) -> list[dict[str, Any]]:
    with open(os.path.join(path, "memory", "evidence_chain.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line).get("metadata") or {} for line in handle if line.strip()]


def test_a_record_that_a_big_scope_did_not_touch_is_still_compared(ws: str) -> None:  # noqa: F811
    _write_many(ws, IDS)
    _green(ws)
    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 666.")
    assert _row(ws)["changed"] == 1


@pytest.mark.parametrize("bid", [IDS[0], IDS[3], IDS[-1]])
def test_each_record_of_a_big_scope_is_compared(ws: str, bid: str) -> None:  # noqa: F811
    _write_many(ws, IDS)
    assert _row(ws)["not_compared"] == 0
    _edit(ws, f"Statement: item {bid[-3:]}", f"Statement: item 9{bid[-3:]}")
    assert _row(ws)["changed"] == 1


def test_no_row_lists_more_records_than_the_limit_and_the_scope_closes_one_time(ws: str) -> None:  # noqa: F811
    _write_many(ws, IDS)
    rows = _rows(ws)
    sizes = [sum(map(len, row["texts"].values())) for row in rows if "texts" in row]
    assert max(sizes) <= LIMIT and sum(sizes) >= len(IDS), sizes
    assert not any(row.get("texts_truncated") for row in rows)
    evidence = get_gate(ws).evidence
    assert unclosed_write_scopes(evidence) == []
    assert verify_workspace(ws).ok


def test_a_big_restore_names_every_record(ws: str, tmp_path: Any) -> None:  # noqa: F811
    _write_many(ws, IDS)
    archive = str(tmp_path / "many.tar.gz")
    backup_workspace(ws, archive)
    _write_many(ws, ["D-20250102-001"])
    restore_workspace(ws, archive, force=True)
    _green(ws)
    assert _row(ws)["not_compared"] == 0
    _edit(ws, "Statement: item 008", "Statement: item 9008")
    assert _row(ws)["changed"] == 1


def test_a_big_delete_keeps_the_digest_of_the_records_that_stay(ws: str) -> None:  # noqa: F811
    from mind_mem.storage import get_block_store

    _write_many(ws, IDS)
    store = get_block_store(ws)
    with get_gate(ws).admit_delete_batch("clear", block_ids=IDS[:6], rationale="test of a big delete", actor="test"):
        for bid in IDS[:6]:
            assert store.delete_block(bid)
    _green(ws)
    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 666.")
    assert _row(ws)["changed"] == 1


def _known(*rows: dict[str, Any]) -> dict[str, dict[str, str]]:
    closed = [SimpleNamespace(metadata={"write_phase": "closed", **row}) for row in rows]

    class Evidence:
        def __len__(self) -> int:
            return len(closed)

        def get_latest(self, n: int) -> list[Any]:
            return closed[-n:]

    return landed_text.known_texts(Evidence())


def test_a_row_that_an_older_head_cut_forgets_what_was_known_of_its_file() -> None:
    first = {"texts": {CORPUS: {OTHER: "old"}, "tasks/TASKS.md": {"T-1": "t"}}}
    cut = {"texts": {CORPUS: {"D-1": "new"}}, "texts_truncated": True}
    assert _known(first, cut) == {CORPUS: {"D-1": "new"}, "tasks/TASKS.md": {"T-1": "t"}}
