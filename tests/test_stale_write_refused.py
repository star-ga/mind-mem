# Copyright 2026 STARGA, Inc.
"""A read-change-write door refuses to write a block that changed after its read.

``update_field``, ``append_list_item``, the anchoring re-stamp and the
relation-signal approval read a block, change it and write the whole block
back. Up to 5.0.3 a record another writer changed in between was
replaced by the stale copy and the door reported success. The Postgres legs
read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import uuid

import pytest

from mind_mem import apply_engine, storage
from mind_mem.anchoring import restamp_unanchored
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
BID = "D-20261201-001"


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = str(tmp_path / "ws"), None
    os.makedirs(path)
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"sw_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    else:
        init(path)
    block = {"_id": BID, "Statement": "The alpha service uses plan 1.", "Date": "2026-12-01", "Status": "active"}
    _write(path, {**block, "Type": "decision", "Rationale": "seed", "Sources": ["seed"]})
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _write(path: str, block: dict) -> None:
    with get_gate(path).admit_proposal(proposal_id="OTHER", content="[]", actor="other-writer"):
        storage.get_block_store(path).write_block(block)


class Racing:
    """A store whose first read is followed at once by another writer's change: the race a read-change-write door loses."""

    def __init__(self, path: str) -> None:
        self._primary = storage.get_block_store(path)
        self._workspace = getattr(self._primary, "_workspace", path)
        self._path, self._raced = path, False

    def get_by_id(self, block_id: str):
        block = self._primary.get_by_id(block_id)
        if not self._raced:
            self._raced = True
            _write(self._path, {**block, "Rationale": "written by another writer"})
        return block

    def write_block(self, block: dict) -> str:
        return self._primary.write_block(block)

    def __getattr__(self, name: str):
        return getattr(self._primary, name)


def _op(path: str, op: dict, store) -> tuple[bool, str]:
    with get_gate(path).admit_proposal(proposal_id="P-TEST", content="[]", actor="test"):
        return apply_engine.execute_op(path, {"file": "decisions/DECISIONS.md", "target": BID, **op}, store=store)


_SUCCESSOR = "[D-20261204-009]\nStatement: The alpha service uses plan 9.\nDate: 2026-12-04\nStatus: active\nType: decision\n"


@pytest.mark.parametrize(
    "op",
    [
        {"op": "update_field", "field": "Statement", "value": "plan 9"},
        {"op": "append_list_item", "list": "Sources", "item": "x"},
        {"op": "supersede_decision", "patch": _SUCCESSOR},
    ],
    ids=["update_field", "append_list_item", "supersede_decision"],
)
def test_an_apply_op_refuses_a_block_changed_after_its_read(ws, op) -> None:
    ok, message = _op(ws, op, Racing(ws))
    assert not ok and "changed after it was read" in message, message
    stored = storage.get_block_store(ws).get_by_id(BID)
    assert stored["Rationale"] == "written by another writer" and stored["Statement"] == "The alpha service uses plan 1."
    if op["op"] == "supersede_decision":
        assert storage.get_block_store(ws).get_by_id("D-20261204-009") is None, "the successor was written before the refusal"
        return
    ok, message = _op(ws, op, storage.get_block_store(ws))  # control: no race, the op writes
    assert ok, message
    assert storage.get_block_store(ws).get_by_id(BID)["Rationale"] == "written by another writer"


def test_a_supersede_refuses_a_successor_id_another_writer_holds(ws) -> None:
    taken = {"_id": "D-20261204-009", "Statement": "Another writer's record.", "Date": "2026-12-04", "Status": "active", "Type": "decision"}
    _write(ws, taken)
    ok, message = _op(ws, {"op": "supersede_decision", "patch": _SUCCESSOR}, storage.get_block_store(ws))
    assert not ok and "already taken" in message, message
    old = storage.get_block_store(ws).get_by_id(BID)
    assert old["Status"] == "active" and not old.get("SupersededBy"), "the old record was marked superseded by another writer's record"
    assert storage.get_block_store(ws).get_by_id("D-20261204-009")["Statement"] == "Another writer's record."


def test_a_restamp_skips_a_block_changed_after_its_read(ws, monkeypatch) -> None:
    racing = Racing(ws)
    monkeypatch.setattr(storage, "get_block_store", lambda _path: racing)
    result = restamp_unanchored(ws, ids=[BID])
    assert result.anchored == () and result.skipped == (BID,)
    monkeypatch.undo()
    assert storage.get_block_store(ws).get_by_id(BID)["Rationale"] == "written by another writer"


def test_a_relation_approval_refuses_a_signal_changed_after_its_read(tmp_path, monkeypatch) -> None:
    from mind_mem import graph_ingest
    from mind_mem.graph_ingest import RelationTriple, approve_relation_signals, pending_relation_signals, stage_relation_signals

    path = str(tmp_path / "md")
    os.makedirs(path)
    init(path)
    triple = RelationTriple(subject="starga", predicate="depends_on", object="mindc", source_block_id=BID, confidence=0.7)
    stage_relation_signals(path, [triple], "2026-12-04")
    sig_id = pending_relation_signals(path)[0]["signal_id"]
    real_add = graph_ingest.KnowledgeGraph.add_edge

    def add_edge_then_race(self, *args, **kwargs):  # another writer edits the signal between the read and the write
        edge = real_add(self, *args, **kwargs)
        signals = os.path.join(path, "intelligence", "SIGNALS.md")
        with open(signals, encoding="utf-8") as handle:
            text = handle.read()
        with open(signals, "w", encoding="utf-8") as handle:
            handle.write(text.replace(f"[{sig_id}]\n", f"[{sig_id}]\nReviewNote: held by the operator\n", 1))
        return edge

    monkeypatch.setattr(graph_ingest.KnowledgeGraph, "add_edge", add_edge_then_race)
    report = approve_relation_signals(path, [sig_id])
    assert report["applied"] == [] and "changed after it was read" in report["errors"][sig_id], report
    held = storage.get_block_store(path).get_by_id(sig_id)
    assert held["ReviewNote"] == "held by the operator" and held["Status"] != "applied"


def test_a_store_without_its_own_check_is_served_by_the_check_before_the_write():
    """A third-party store (here a dict) has no in-write check; ``write_unchanged`` still refuses a stale write."""
    from mind_mem.block_cas import StaleBlockError, read_for_write, write_unchanged

    class DictStore:
        def __init__(self) -> None:
            self.rows = {BID: {"_id": BID, "Statement": "first"}}

        def get_by_id(self, block_id):
            return self.rows.get(block_id)

        def write_block(self, block):
            self.rows[block["_id"]] = dict(block)
            return block["_id"]

    store = DictStore()
    block, seen = read_for_write(store, BID)
    store.rows[BID] = {"_id": BID, "Statement": "written by another door"}
    with pytest.raises(StaleBlockError):
        write_unchanged(store, {**block, "Statement": "stale copy"}, seen)
    assert store.rows[BID]["Statement"] == "written by another door"
