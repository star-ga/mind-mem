# Copyright 2026 STARGA, Inc.
"""Every door write and delete is create-only or compare-and-set, checked under the write's own lock (5.0.4 write rule).

Covers the doors the 5.0.4 census repaired: re-extract (B29), the HTTP
delete and clear routes, the MCP delete, the signal sweep, and the
``ABSENT`` expectation of a create inside both stores. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import uuid

import pytest

from mind_mem import storage
from mind_mem.block_cas import ABSENT, StaleBlockError, delete_unchanged, expecting, read_for_write
from mind_mem.block_create import BlockExistsError, BlockStoreError
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
BID = "D-20261204-101"
SEED = {"_id": BID, "Statement": "The beta service uses plan 1.", "Date": "2026-12-04", "Status": "active", "Type": "decision"}


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = str(tmp_path / "ws"), None
    os.makedirs(path)
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"wr_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    else:
        init(path)
    _write(path, SEED)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _write(path: str, block: dict) -> None:
    with get_gate(path).admit_proposal(proposal_id="OTHER", content="[]", actor="other-door"):
        storage.get_block_store(path).write_block(block)


def _stored(path: str) -> dict | None:
    return storage.get_block_store(path).get_by_id(BID)


def test_a_create_expectation_is_checked_inside_the_store_write(ws) -> None:
    store = storage.get_block_store(ws)
    with get_gate(ws).admit_proposal(proposal_id="P-ABS", content="[]", actor="t"), expecting(BID, ABSENT):
        with pytest.raises((BlockExistsError, BlockStoreError)):
            store.write_block({**SEED, "Statement": "a create that would replace"})
    assert _stored(ws)["Statement"] == SEED["Statement"]


def test_delete_unchanged_refuses_a_record_changed_after_the_read_and_names_it(ws) -> None:
    store = storage.get_block_store(ws)
    _block, seen = read_for_write(store, BID)
    _write(ws, {**SEED, "Statement": "written by another door"})
    with get_gate(ws).admit_delete(BID, rationale="test", actor="tester"):
        outcome = delete_unchanged(store, {BID: seen})
    assert outcome.refused == (BID,) and outcome.removed == ()
    assert _stored(ws)["Statement"] == "written by another door"
    with get_gate(ws).admit_delete(BID, rationale="test", actor="tester"):  # control: a fresh read deletes
        outcome = delete_unchanged(store, {BID: read_for_write(store, BID)[1]})
    assert outcome.removed == (BID,) and _stored(ws) is None


def test_reextract_refuses_a_record_another_door_changed_after_its_read(ws, monkeypatch) -> None:
    """B29: re-extract read, another door wrote, re-extract wrote the stale copy back over it."""
    from mind_mem import pipeline_hash

    monkeypatch.setattr(pipeline_hash, "pipeline_dirty_blocks", lambda _ws: [BID])
    real = pipeline_hash.stamp_transform_hash

    def stamp_then_race(workspace, block):
        _write(workspace, {**SEED, "Statement": "written by another door"})
        return real(workspace, block)

    monkeypatch.setattr(pipeline_hash, "stamp_transform_hash", stamp_then_race)
    result = pipeline_hash.reextract_dirty_blocks(ws)
    assert result["refused"] == [BID] and result["processed"] == 0, result
    assert _stored(ws)["Statement"] == "written by another door"
    monkeypatch.setattr(pipeline_hash, "stamp_transform_hash", real)  # control: no race, the stamp lands
    assert pipeline_hash.reextract_dirty_blocks(ws)["ids"] == [BID]


def test_http_delete_answers_409_and_keeps_a_record_changed_after_its_read(ws, monkeypatch) -> None:
    from mind_mem import block_cas
    from mind_mem.http_transport import _handle_delete_memory

    monkeypatch.setattr(block_cas, "door_read", lambda store, bid: "0" * 32)
    status, body = _handle_delete_memory(ws, BID, actor="alice")
    assert status == 409 and body["id"] == BID, body
    assert _stored(ws) is not None
    monkeypatch.undo()
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    status, _body = _handle_delete_memory(ws, BID, actor="alice")
    assert status == 200 and _stored(ws) is None


def test_http_clear_names_a_record_changed_after_its_read(ws, monkeypatch) -> None:
    from mind_mem import block_cas
    from mind_mem.http_transport import _handle_clear

    monkeypatch.setattr(block_cas, "door_read", lambda store, bid: "0" * 32)
    status, body = _handle_clear(ws, {"confirm": "yes-i-really-want-to-clear", "rationale": "test the refusal"}, actor="alice")
    assert status == 200 and BID in body.get("refused", []) and body["ok"] is False, body
    assert _stored(ws) is not None


def test_mcp_delete_refuses_a_record_changed_after_its_read(ws, monkeypatch) -> None:
    from mind_mem import block_cas
    from mind_mem.mcp.tools import memory_ops

    if storage.get_block_store(ws).__class__.__name__ == "MarkdownBlockStore":
        pytest.skip("the Markdown leg splices under the file lock it read under: no read-to-delete window")
    monkeypatch.setattr(block_cas, "door_read", lambda store, bid: "0" * 32)
    receipt_ctx = get_gate(ws).admit_delete(BID, rationale="test", actor="tester")
    with receipt_ctx as receipt:
        reply = memory_ops._delete_from_store(ws, BID, "postgres", receipt)
    assert "changed after it was read" in reply and _stored(ws) is not None


def test_the_signal_sweep_keeps_a_signal_changed_after_its_read(tmp_path, monkeypatch) -> None:
    from mind_mem import compaction

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "md")
    os.makedirs(path)
    init(path)
    sig = "SIG-20240101-007"
    signals = os.path.join(path, "intelligence", "SIGNALS.md")
    with open(signals, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{sig}]\nDate: 2024-01-01\nStatus: resolved\nStatement: old signal\n\n---\n")
    from mind_mem.block_parser import parse_file as real
    from mind_mem.storage import corpus_files

    def parse_then_race(p):
        blocks = real(p)
        with open(signals, encoding="utf-8") as handle:
            text = handle.read()
        with open(signals, "w", encoding="utf-8") as handle:
            handle.write(text.replace("Statement: old signal", "Statement: reopened by the operator"))
        return blocks

    monkeypatch.setattr(corpus_files, "reader_of", lambda store: parse_then_race)  # the sweep reads through its store's reader
    actions = compaction.compact_signals(path, days=30)
    assert any(sig in a and "Kept" in a for a in actions), actions
    with open(signals, encoding="utf-8") as handle:
        assert "reopened by the operator" in handle.read()


def test_write_unchanged_raises_on_a_removed_record(ws) -> None:
    from mind_mem.block_cas import write_unchanged

    store = storage.get_block_store(ws)
    block, seen = read_for_write(store, BID)
    with get_gate(ws).admit_delete(BID, rationale="test", actor="tester"):
        store.delete_block(BID)
    with get_gate(ws).admit_proposal(proposal_id="P-W", content="[]", actor="t"), pytest.raises(StaleBlockError):
        write_unchanged(store, {**block, "Statement": "stale"}, seen)
    assert _stored(ws) is None


def test_the_archive_sweep_keeps_a_record_changed_after_its_read(tmp_path, monkeypatch) -> None:
    """The archive sweep read the corpus, a door reopened a superseded decision, and the sweep archived it all the same."""
    from mind_mem import compaction

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "md")
    os.makedirs(path)
    init(path)
    old, moved = "D-20240101-007", "D-20240101-008"
    decisions = os.path.join(path, "decisions", "DECISIONS.md")
    with open(decisions, "a", encoding="utf-8") as handle:
        for bid in (old, moved):
            handle.write(f"\n[{bid}]\nDate: 2024-01-01\nStatus: superseded\nStatement: decision {bid}\n\n---\n")
    from mind_mem import block_parser

    real = block_parser.parse_file

    def parse_then_race(p):
        blocks = real(p)
        if os.path.normcase(os.path.normpath(p)) == os.path.normcase(os.path.normpath(decisions)):  # the sweep joins with "/"
            with open(p, encoding="utf-8") as handle:
                text = handle.read()
            with open(p, "w", encoding="utf-8") as handle:
                handle.write(text.replace(f"Statement: decision {old}", "Statement: reopened by the operator"))
        return blocks

    monkeypatch.setattr(block_parser, "parse_file", parse_then_race)  # the sweep reads through the seam
    actions = compaction.archive_completed_blocks(path, days=30)
    assert any(old in a and "Kept" in a for a in actions) and any(moved in a and "Archived" in a for a in actions), actions
    with open(decisions, encoding="utf-8") as handle:
        text = handle.read()
    assert "reopened by the operator" in text and f"[{moved}]" not in text


def test_two_compare_and_set_writes_of_one_row_from_one_read_cannot_both_land(ws) -> None:
    """Postgres: the check runs on the row locked FOR UPDATE, so a second writer with the same read waits and is refused."""
    import threading

    from mind_mem import _fault_points
    from mind_mem.block_cas import write_unchanged

    store = storage.get_block_store(ws)
    if type(store).__name__ != "PostgresBlockStore":
        pytest.skip("the Markdown leg serializes both writes on the file lock")
    block, seen = read_for_write(store, BID)
    in_a, go, results = threading.Event(), threading.Event(), {}

    def pause(name: str) -> None:  # writer A stops inside its transaction, after its write, holding the row
        if name == "after_row_write" and threading.current_thread().name == "A":
            in_a.set()
            go.wait(30)

    def writer(name: str) -> None:
        try:
            with get_gate(ws).admit_proposal(proposal_id=f"P-{name}", content="[]", actor=name):
                write_unchanged(store, {**block, "Statement": f"written by {name}"}, seen)
            results[name] = "ok"
        except (StaleBlockError, BlockStoreError) as exc:
            results[name] = "stale" if isinstance(exc, StaleBlockError) or isinstance(exc.__cause__, StaleBlockError) else repr(exc)

    _fault_points.arm(pause)
    try:
        a = threading.Thread(target=writer, args=("A",), name="A")
        a.start()
        assert in_a.wait(30)
        b = threading.Thread(target=writer, args=("B",), name="B")
        b.start()
        b.join(2)  # B reads for its check while A holds the row
        go.set()
        a.join(30)
        b.join(30)
    finally:
        _fault_points.arm(None)
    assert results == {"A": "ok", "B": "stale"}, results
    assert _stored(ws)["Statement"] == "written by A"
