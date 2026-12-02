# Copyright 2026 STARGA, Inc.
"""P7390 deliverable 3: trace ids never enter hashed bytes (audit chain, block hash, Merkle, anchor)."""

from __future__ import annotations

import json
from typing import Callable
from unittest.mock import patch

import pytest

pytest.importorskip("opentelemetry.trace")

from mind_mem import audit_context as ac  # noqa: E402

VALID = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
OTHER = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
ROOT = "ab" * 32
BLOCK = {"_id": "B-1", "Statement": "same bytes", "Status": "active", "_line": 3}


def _bound(trace_header: str, produce: Callable[[], str]) -> str:
    ctx = ac.context_from_headers({"traceparent": trace_header}.get, transport="rest")
    assert ctx.traceparent == trace_header  # the id really is in scope, so a leak could show
    with ac.bind_audit_context(ctx):
        return produce()


def _audit_chain(tmp_path, name: str) -> Callable[[], str]:
    from mind_mem.audit_chain import AuditChain

    def produce() -> str:
        ws = tmp_path / name
        ws.mkdir()
        with patch("mind_mem.audit_chain.datetime") as clock:
            clock.now.return_value.strftime.return_value = "2026-01-01T00:00:00Z"
            clock.now.return_value.isoformat.return_value = "2026-01-01T00:00:00+00:00"
            entry = AuditChain(str(ws)).append("create_block", "blk-1", agent="a", payload="p")
        return json.dumps(entry.to_dict(), sort_keys=True)

    return produce


def _block_hash() -> str:
    from mind_mem.sqlite_index import _compute_block_hash

    return _compute_block_hash(dict(BLOCK))


def _merkle_root() -> str:
    from mind_mem.merkle_tree import MerkleTree

    tree = MerkleTree()
    tree.build([("B-1", "aa" * 32), ("B-2", "bb" * 32)])
    return tree.root_hash


def _anchor(tmp_path, name: str) -> Callable[[], str]:
    from mind_mem.ledger_anchor import AnchorHistory, anchor_root

    def produce() -> str:
        entry = anchor_root(AnchorHistory(str(tmp_path / f"{name}.jsonl")), ROOT, block_height=1)
        return json.dumps({**entry.as_dict(), "timestamp": ""}, sort_keys=True)

    return produce


def test_audit_chain_entry_identical_under_two_trace_ids(tmp_path) -> None:
    one = _bound(VALID, _audit_chain(tmp_path, "a"))
    two = _bound(OTHER, _audit_chain(tmp_path, "b"))
    assert one == two
    assert "4bf92f35" not in one and "0af76519" not in two


def test_block_hash_identical_under_two_trace_ids_and_tracks_content() -> None:
    assert _bound(VALID, _block_hash) == _bound(OTHER, _block_hash)
    changed = dict(BLOCK, Statement="other bytes")
    from mind_mem.sqlite_index import _compute_block_hash

    assert _compute_block_hash(changed) != _bound(VALID, _block_hash)  # positive control


def test_merkle_root_identical_under_two_trace_ids() -> None:
    assert _bound(VALID, _merkle_root) == _bound(OTHER, _merkle_root)


def test_anchor_entry_identical_under_two_trace_ids(tmp_path) -> None:
    one = _bound(VALID, _anchor(tmp_path, "a"))
    two = _bound(OTHER, _anchor(tmp_path, "b"))
    assert one == two
    assert "4bf92f35" not in one


def _audit_hash_functions() -> str:
    from mind_mem.audit_chain import AuditEntry, _payload_hash

    args = (1, "2026-01-01T00:00:00Z", "create_block", "blk-1", "a", "r", "ph", "0" * 64)
    return json.dumps(
        [
            AuditEntry.compute_entry_hash_v1(*args),
            AuditEntry.compute_entry_hash_v3(*args),
            _payload_hash("p"),
            _payload_hash({"k": "v"}),
        ]
    )


def test_audit_hash_functions_identical_under_two_trace_ids() -> None:
    assert _bound(VALID, _audit_hash_functions) == _bound(OTHER, _audit_hash_functions)
