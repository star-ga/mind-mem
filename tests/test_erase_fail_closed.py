# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""An erase fails closed: a derived block it cannot read or tombstone stops the whole delete.

* A corpus that cannot be read, a copy outside the canonical file a write
  reaches, two copies in one corpus, and ciphertext under a namespace root each
  refuse the delete before its authorisation row: nothing is written or removed.
* A copy that vanished or cannot be written when the tombstones are written
  stops the scope before the source delete: the source stays, the reason is named.
* An id that only an edge names and no corpus holds is not a tombstone: the
  authorisation row names it apart, and every id it names as a tombstone was written.
* A late tombstone pass that fails after the source went still records the removal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_derivation_closure import _chain
from test_erase_namespaced_corpora import BOB_EDGE, NS_EDGE, corpus, served, status_in  # noqa: F401
from test_erase_reaches_derived_blocks import D1, S, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

LEGACY = "D-20260101-641"
ROOT_FILE = "decisions/DECISIONS.md"


def _refused(reply: str) -> str:
    body = json.loads(reply)
    assert body.get("error") == "governance_refused", reply
    return str(body["detail"])


def _stopped(reply: str) -> str:
    """The reason of an erase that stopped after its first tombstone: the reply says the source is still there."""
    body = json.loads(reply)
    assert body["erase_incomplete"]["source_removed"] is False, reply
    return str(body["detail"])


def _untouched(root: Path, rows: int) -> None:
    assert status_in(root, ROOT_FILE, S) == "active", "the source was removed"
    assert len(_chain(str(root))) == rows, "a refused erase wrote a chain row"
    assert status_in(root, "memory/IMPORTED.md", D1) == "active", "a refused erase wrote a tombstone"


def _kept(root: Path) -> None:
    assert status_in(root, ROOT_FILE, S) == "active", "the source was removed although a tombstone was not written"


# --- refused before the authorisation row ----------------------------------------------------


def test_a_copy_outside_its_canonical_file_refuses_the_erase(corpus: Path) -> None:
    from mind_mem import sqlite_index

    _w(corpus, "shared/decisions/LEGACY.md", _blk(LEGACY, "zqNSLEGACYcanary", extra=f"\nDerivedFrom: {S}"))
    sqlite_index.build_index(str(corpus))
    assert "zqNSLEGACY" in served(corpus, "ops", {"zqNSLEGACY": (None, LEGACY)}), "positive control: the legacy copy is served"
    rows = len(_chain(str(corpus)))
    assert f"{LEGACY} in shared is outside the canonical file" in _refused(erase(corpus))
    _untouched(corpus, rows)


def test_two_copies_in_one_namespace_refuse_the_erase(corpus: Path) -> None:
    _w(corpus, "shared/decisions/DECISIONS.md", _blk(NS_EDGE, "zqNSTWINcanary"))
    rows = len(_chain(str(corpus)))
    assert f"{NS_EDGE} in shared has more than one copy" in _refused(erase(corpus))
    _untouched(corpus, rows)


def test_a_namespace_that_cannot_be_read_refuses_the_erase(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_parser

    real = block_parser.parse_file

    def broken(path: str, *args: Any, **kwargs: Any) -> Any:
        if "/agents/bob/" in Path(path).as_posix():  # every platform separator
            raise OSError("disk error")
        return real(path, *args, **kwargs)

    def broken_bytes(data: bytes, path: str) -> Any:  # a reader that looked at the bytes first parses them here
        if "/agents/bob/" in Path(path).as_posix():
            raise OSError("disk error")
        return real_bytes(data, path)

    real_bytes = block_parser.parse_bytes
    monkeypatch.setattr(block_parser, "parse_file", broken)
    monkeypatch.setattr(block_parser, "parse_bytes", broken_bytes)
    rows = len(_chain(str(corpus)))
    assert "agents/bob cannot be read (OSError, see the server log)" in _refused(erase(corpus))
    monkeypatch.setattr(block_parser, "parse_file", real)
    monkeypatch.setattr(block_parser, "parse_bytes", real_bytes)
    _untouched(corpus, rows)


def test_ciphertext_under_a_namespace_root_refuses_the_erase(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.encryption import EncryptionManager, has_magic

    cfg_path = corpus / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["block_store"] = {"backend": "encrypted"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "d6-namespace-fixture")
    sealed = corpus / "agents/bob/decisions/DECISIONS.md"
    EncryptionManager(str(corpus), "d6-namespace-fixture").encrypt_file(str(sealed))
    assert has_magic(sealed.read_bytes())
    from mind_mem.derivation_closure import ClosureRefused, plan_delete

    with pytest.raises(ClosureRefused, match="in agents/bob is ciphertext under a namespace root"):
        plan_delete(str(corpus), {S})


# --- stopped before the source delete -------------------------------------------------------


def test_a_copy_that_vanished_before_its_tombstone_stops_the_erase(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_cas

    real = block_cas.read_for_write
    monkeypatch.setattr(block_cas, "read_for_write", lambda store, bid: (None, "") if bid == NS_EDGE else real(store, bid))
    assert f"derived block {NS_EDGE} in shared can no longer be read" in _stopped(erase(corpus))
    _kept(corpus)


def test_a_tombstone_that_cannot_be_written_stops_the_erase(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_cas

    real = block_cas.write_unchanged

    def failing(store: Any, block: dict[str, Any], seen: str) -> str:
        if block.get("_id") == BOB_EDGE:
            raise OSError("read-only file system")
        return real(store, block, seen)

    monkeypatch.setattr(block_cas, "write_unchanged", failing)
    detail = _stopped(erase(corpus))
    assert f"derived block {BOB_EDGE} in agents/bob cannot be tombstoned (OSError, see the server log)" in detail, detail
    _kept(corpus)


# --- the authorisation row names only tombstones that were written ----------------------------


def test_an_edge_to_an_id_no_corpus_holds_is_named_apart_from_the_tombstones(corpus: Path) -> None:
    from mind_mem import sqlite_index
    from mind_mem.block_lineage import add_block_edge

    ghost, behind = "D-20260101-699", "D-20260101-613"
    _w(corpus, "shared/decisions/DECISIONS.md", _blk(behind, "zqNSBEHINDcanary"))
    sqlite_index.build_index(str(corpus))
    add_block_edge(str(corpus), ghost, S, "derived_from")
    add_block_edge(str(corpus), behind, ghost, "derived_from")  # the walk goes on past an id no corpus holds
    assert '"status": "deleted"' in erase(corpus)
    admitted = [row["metadata"] for row in _chain(str(corpus)) if row["metadata"].get("delete_phase") == "admitted"][-1]
    assert admitted["closure_absent"] == [ghost], admitted["closure_absent"]
    assert ghost not in admitted["closure_ids"] and behind in admitted["closure_ids"]
    named = {bid: ns for bid, ns in admitted["closure_namespaces"].items()}
    assert set(named) == set(admitted["closure_ids"]) and all(named.values()), "a named tombstone has no corpus that holds it"
    for block_id, namespaces in named.items():
        for namespace in namespaces:
            rel = "/".join(p for p in (namespace, _file_of(corpus, namespace, block_id)) if p)
            assert status_in(corpus, rel, block_id) == "tombstoned", f"the row names {block_id} but its tombstone was not written"
    assert status_in(corpus, "shared/decisions/DECISIONS.md", behind) == "tombstoned"


def _file_of(root: Path, namespace: str, block_id: str) -> str:
    from mind_mem.block_store import _resolve_block_file

    base = root / namespace if namespace else root
    target = _resolve_block_file(str(base), block_id)
    assert target is not None
    return str(Path(target).relative_to(base))


# --- the late pass --------------------------------------------------------------------------


def test_a_failed_late_tombstone_pass_still_records_the_removal(corpus: Path) -> None:
    from mind_mem.derivation_closure import ClosureRefused
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with pytest.raises(ClosureRefused, match="outside the canonical file"):
        with get_gate(str(corpus)).admit_delete(S, rationale="erase the source block"):
            _w(corpus, "shared/decisions/LEGACY.md", _blk(LEGACY, "a producer raced the delete", extra=f"\nDerivedFrom: {S}"))
            assert get_block_store(str(corpus)).delete_block(S)
    removed = [row["metadata"] for row in _chain(str(corpus)) if row["metadata"].get("delete_phase") == "removed"]
    assert removed and removed[-1]["removed_count"] == 1, "the source went and no removal row names it"
