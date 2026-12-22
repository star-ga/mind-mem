"""Read-after-write for update and delete on the Markdown store.

A Markdown write that reports success but leaves the file as it was must be
refused, the same as on Postgres: an update that did not land, and a delete
that left the record, are silent lost writes.
"""

from __future__ import annotations

import os

import pytest

from mind_mem import block_store, storage
from mind_mem.block_cas import delete_unchanged, door_read, read_for_write, write_unchanged
from mind_mem.block_create import WriteVerificationError, create_block
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

BID = "D-20261207-951"


@pytest.fixture
def ws(tmp_path) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    block = {
        "_id": BID,
        "Type": "decision",
        "Statement": "Keep plan A.",
        "Date": "2026-12-07",
        "Status": "active",
        "Rationale": "seed",
        "Sources": ["seed"],
    }
    with get_gate(path).admit_proposal(proposal_id="P-SEED", content="[]", actor="seed"):
        create_block(storage.get_block_store(path), block)
    return path


def test_an_update_the_store_dropped_is_refused(ws, monkeypatch) -> None:
    store = storage.get_block_store(ws)
    block, seen = read_for_write(store, BID)
    assert block is not None
    monkeypatch.setattr(block_store.MarkdownBlockStore, "write_block", lambda self, b: str(b["_id"]))  # reports written, writes nothing
    with get_gate(ws).admit_proposal(proposal_id="P-UPD", content="[]", actor="door"):
        with pytest.raises(WriteVerificationError):
            write_unchanged(store, {**block, "Statement": "Keep plan B."}, seen)
    assert storage.get_block_store(ws).get_by_id(BID)["Statement"] == "Keep plan A."


def test_a_correct_update_is_not_refused(ws) -> None:
    store = storage.get_block_store(ws)
    block, seen = read_for_write(store, BID)
    assert block is not None
    with get_gate(ws).admit_proposal(proposal_id="P-UPD", content="[]", actor="door"):
        write_unchanged(store, {**block, "Statement": "Keep plan B."}, seen)
    assert storage.get_block_store(ws).get_by_id(BID)["Statement"] == "Keep plan B."


def test_a_delete_the_store_dropped_is_refused(ws, monkeypatch) -> None:
    store = storage.get_block_store(ws)
    seen = door_read(store, BID)
    monkeypatch.setattr(block_store.MarkdownBlockStore, "delete_block", lambda self, block_id: True)  # reports removed, keeps it
    with get_gate(ws).admit_delete(BID, rationale="unit test removal", actor="pytest"):
        with pytest.raises(WriteVerificationError, match="still in the store"):
            delete_unchanged(store, {BID: seen})
    assert storage.get_block_store(ws).get_by_id(BID) is not None


def test_a_correct_delete_is_not_refused(ws) -> None:
    store = storage.get_block_store(ws)
    seen = door_read(store, BID)
    with get_gate(ws).admit_delete(BID, rationale="unit test removal", actor="pytest"):
        out = delete_unchanged(store, {BID: seen})
    assert out.removed == (BID,) and storage.get_block_store(ws).get_by_id(BID) is None


def _second_block(ws: str) -> str:
    other = "D-20261207-952"
    block = {
        "_id": other,
        "Type": "decision",
        "Statement": "Keep plan C.",
        "Date": "2026-12-07",
        "Status": "active",
        "Rationale": "seed",
        "Sources": ["seed"],
    }
    with get_gate(ws).admit_proposal(proposal_id="P-SEED2", content="[]", actor="seed"):
        create_block(storage.get_block_store(ws), block)
    return other


_CLEAR = {"confirm": "yes-i-really-want-to-clear", "rationale": "unit test clear all"}


def test_clear_does_not_report_ok_for_a_delete_the_store_dropped(ws, monkeypatch) -> None:
    from mind_mem.http_transport import _handle_clear

    monkeypatch.setattr(block_store.MarkdownBlockStore, "delete_block", lambda self, block_id: True)  # reports removed, keeps it
    status, body = _handle_clear(ws, dict(_CLEAR), actor="alice")
    assert status == 500 and not body.get("ok") and "still in the store" in body["error"], (status, body)
    assert body["removed"] == []
    assert storage.get_block_store(ws).get_by_id(BID) is not None


def test_clear_names_the_ids_it_removed_before_a_dropped_delete(ws, monkeypatch) -> None:
    from mind_mem.http_transport import _handle_clear

    _second_block(ws)
    real = block_store.MarkdownBlockStore.delete_block
    calls: list[str] = []

    def first_real_then_lie(self, block_id):
        calls.append(block_id)
        return real(self, block_id) if len(calls) == 1 else True

    monkeypatch.setattr(block_store.MarkdownBlockStore, "delete_block", first_real_then_lie)
    status, body = _handle_clear(ws, dict(_CLEAR), actor="alice")
    assert status == 409 and body["removed"] == [calls[0]] and body["sources_left"] == [calls[1]], (status, body)
    assert body["erase_incomplete"]["source_removed"] is False and "nothing was removed" not in str(body), body
    assert storage.get_block_store(ws).get_by_id(calls[1]) is not None and storage.get_block_store(ws).get_by_id(calls[0]) is None


def test_a_dropped_restamp_is_not_counted_as_a_skip(ws, monkeypatch) -> None:
    from mind_mem import pipeline_hash

    monkeypatch.setattr(pipeline_hash, "pipeline_dirty_blocks", lambda _ws: [BID])
    monkeypatch.setattr(block_store.MarkdownBlockStore, "write_block", lambda self, b: str(b["_id"]))  # reports written, writes nothing
    monkeypatch.setattr(pipeline_hash, "stamp_transform_hash", lambda _ws, b: {**b, "Statement": "restamped"})
    with pytest.raises(WriteVerificationError, match="already re-stamped in this call: none"):
        pipeline_hash.reextract_dirty_blocks(ws)
