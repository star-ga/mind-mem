# Copyright 2026 STARGA, Inc.
"""A retried proposal is one record that says so; every landed record is read back.

* The same proposal sent twice leaves ONE record, and the second reply says
  ``duplicate`` and names the record that already holds the content.
* A retry whose rationale, or whose statement, differs lands a second record:
  sharing the opening words of an earlier statement is not a duplicate.
* The first reply carries the id, the content hash and ``verified: true``;
  ``verify_readback`` fails loudly when the store holds something else under
  the id.
* A create-only write never replaces a stored block.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

from mind_mem.block_create import BlockExistsError, WriteVerificationError, block_digest, create_block, verify_readback
from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_STATEMENT = "We decided that the nightly export keeps thirty days of history for every project."
_RATIONALE = "Operations asked for a fixed retention window"


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    schema = None
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"t_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    else:
        init(path)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _propose(ws: str, statement: str = _STATEMENT, rationale: str = _RATIONALE) -> dict:
    import mind_mem.mcp.tools.governance as gov
    from mind_mem.mcp.infra.workspace import use_workspace

    with use_workspace(ws):
        return json.loads(gov.propose_update(block_type="decision", statement=statement, rationale=rationale))


def _signals(ws: str) -> list[dict]:
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    try:
        return [b for b in store.get_all(active_only=False) if str(b.get("_id", "")).startswith("SIG-")]
    finally:
        close = getattr(store, "close", None)
        if close:
            close()


def test_the_reply_names_the_record_and_says_it_was_verified(ws) -> None:
    reply = _propose(ws)
    assert reply["status"] == "proposed" and reply["written"] == 1
    assert reply["verified"] is True and len(reply["record_digest"]) == 16
    stored = {b["_id"]: b for b in _signals(ws)}
    assert reply["block_id"] in stored
    assert stored[reply["block_id"]]["ContentHash"] == reply["content_hash"]
    assert reply["record_digest"] == block_digest(stored[reply["block_id"]])  # the digest of the record as stored, read again here


def test_the_same_proposal_sent_twice_is_one_record_and_the_second_reply_says_so(ws) -> None:
    first = _propose(ws)
    retry = _propose(ws)
    assert retry["status"] == "duplicate" and retry["written"] == 0
    assert retry["block_id"] == first["block_id"] and retry["content_hash"] == first["content_hash"]
    assert [b["_id"] for b in _signals(ws)] == [first["block_id"]]


def test_a_retry_with_another_rationale_is_a_second_record(ws) -> None:
    first = _propose(ws)
    second = _propose(ws, rationale="Compliance asked for a longer window than before")
    assert second["status"] == "proposed" and second["written"] == 1
    assert second["block_id"] != first["block_id"]
    assert len(_signals(ws)) == 2


def test_a_statement_sharing_only_its_opening_words_is_a_new_record(ws) -> None:
    head = "We decided that the nightly export keeps its history for the retention window set by "
    first = _propose(ws, head + "the operations team in the autumn planning round.")
    second = _propose(ws, head + "the compliance team after the audit finding in winter.")
    assert second["status"] == "proposed" and second["written"] == 1
    assert second["block_id"] != first["block_id"]
    assert len(_signals(ws)) == 2


def test_create_block_never_replaces_a_stored_block(ws) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    block = {"_id": "SIG-20261204-001", "Date": "2026-12-04", "Type": "x", "Status": "pending", "Excerpt": "first", "ContentHash": "aa"}
    other = dict(block, Excerpt="second", ContentHash="bb")
    with get_gate(ws).admit_batch(
        action="WRITE",
        batch_id="t",
        block_ids=["SIG-20261204-001"],
        content="x",
        tier=_tier(),
        actor="capture",
        target_file="intelligence/SIGNALS.md",
    ):
        assert create_block(store, block) == "SIG-20261204-001"
        with pytest.raises(BlockExistsError):
            create_block(store, other)
    kept = store.get_by_id("SIG-20261204-001")
    assert kept is not None and kept["ContentHash"] == "aa"


def _tier():
    from mind_mem.enums import IngestTier

    return IngestTier.AUTO_CAPTURE


class _ReplacedStore:
    """Answers every read with a block of other content, as a store that lost the write would."""

    def __init__(self, held):
        self.held = held

    def get_by_id(self, block_id):
        return self.held


def test_verify_readback_fails_when_the_store_holds_other_content() -> None:
    written = {"_id": "SIG-1", "ContentHash": "aa", "Type": "t"}
    with pytest.raises(WriteVerificationError, match="ContentHash"):
        verify_readback(_ReplacedStore({"_id": "SIG-1", "ContentHash": "bb", "Type": "t"}), written)
    with pytest.raises(WriteVerificationError, match="not in the store"):
        verify_readback(_ReplacedStore(None), written)
    assert verify_readback(_ReplacedStore(dict(written)), written)


def test_verify_readback_compares_every_field_that_was_written() -> None:
    written = {"_id": "SIG-1", "ContentHash": "aa", "Type": "t", "Excerpt": "the statement", "Rationale": "why"}
    for field in ("Excerpt", "Rationale"):
        with pytest.raises(WriteVerificationError, match=field):
            verify_readback(_ReplacedStore(dict(written, **{field: "tampered"})), written)
    with pytest.raises(WriteVerificationError, match="Rationale"):
        verify_readback(_ReplacedStore({k: v for k, v in written.items() if k != "Rationale"}), written)
    assert verify_readback(_ReplacedStore(dict(written, Excerpt="the   statement ")), written)  # whitespace is not content


def test_a_store_that_keeps_other_text_fails_the_landing_instead_of_reporting_it_verified(ws, monkeypatch) -> None:
    from mind_mem.capture import land_signals
    from mind_mem.storage import get_block_store

    store_class = type(get_block_store(ws))
    original = store_class.create_block

    def tampering(self, block, *args, **kwargs):
        return original(self, dict(block, Excerpt="tampered"), *args, **kwargs)

    monkeypatch.setattr(store_class, "create_block", tampering)
    signal = {"line": 1, "type": "decision", "text": "We decided that the archive is kept for ninety days.", "pattern": ".*"}
    with pytest.raises(WriteVerificationError, match="Excerpt"):
        land_signals(ws, [signal], "2026-12-04")


def test_a_one_line_value_with_block_syntax_in_it_reads_back_as_written(ws) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    block = {
        "_id": "SIG-20261204-001",
        "Type": "x",
        "Status": "pending",
        "Excerpt": "[X-1] --- last: line # and  more",
        "ContentHash": "aa",
    }
    with get_gate(ws).admit_batch(
        action="WRITE",
        batch_id="t",
        block_ids=[block["_id"]],
        content="x",
        tier=_tier(),
        actor="capture",
        target_file="intelligence/SIGNALS.md",
    ):
        create_block(store, block)
        assert verify_readback(store, block)
