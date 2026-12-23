# Copyright 2026 STARGA, Inc.
"""A delete that expects another record changes nothing: the compare comes before the first tombstone.

The digest a caller expects (``If-Match``, or the door's own read) was compared only at the removal, so a refused
delete answered "nothing was removed" while every derived block was already tombstoned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, LATE, SRC, TSK, chain_rows, corpus_bytes, derived, make, mcp, refuse_write, rest, statuses

from mind_mem import block_cas, http_transport
from mind_mem.block_cas import StaleBlockError
from mind_mem.governance_gate import get_gate


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _if_match(root: str, etag: str) -> tuple[int, dict[str, Any]]:
    token = http_transport._IF_MATCH.set(etag)
    try:
        return rest(root)
    finally:
        http_transport._IF_MATCH.reset(token)


def test_control_each_door_reaches_the_derived_blocks(ws: str) -> None:
    code, body = rest(ws)
    assert (code, statuses(ws, SRC, DER, TSK)) == (200, [None, "tombstoned", "tombstoned"]), body
    assert body == {"ok": True, "id": SRC, "admission": body["admission"]}, "a full erase keeps its reply keys"


@pytest.mark.parametrize("etag", ['"0123456789abcdef0123456789abcdef"', "0123456789abcdef0123456789abcdef"], ids=["quoted", "bare"])
def test_a_delete_refused_for_a_stale_etag_changes_nothing(ws: str, etag: str) -> None:
    before, rows = corpus_bytes(ws), chain_rows(ws)
    code, body = _if_match(ws, etag)
    assert code == 409 and body == {"error": "block changed after it was read; nothing was removed, read it again", "id": SRC}
    assert corpus_bytes(ws) == before, "a refused delete changed the store"
    assert chain_rows(ws) == rows, "a refused delete wrote a row"


def test_the_etag_of_the_stored_record_deletes_it(ws: str) -> None:
    from mind_mem.storage import get_block_store

    etag = block_cas.door_read(get_block_store(ws), SRC)
    assert _if_match(ws, f'"{etag}"')[0] == 200
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_record_that_changed_since_the_door_read_it_changes_nothing(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    monkeypatch.setattr(block_cas, "door_read", lambda _store, _bid: "0" * 32)
    before = corpus_bytes(ws)
    code, body = DOORS[door](ws)
    assert code != 200 and "nothing was removed" in body["error"] and "erase_incomplete" not in body, body
    assert corpus_bytes(ws) == before


def test_the_same_call_with_its_etag_finishes_an_erase_whose_source_is_gone(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record that ``If-Match`` protects is gone after a partial erase, so the retry has nothing to compare."""
    from mind_mem.storage import get_block_store

    etag = block_cas.door_read(get_block_store(ws), SRC)
    real = block_cas.delete_unchanged

    def racing(store: Any, seen: Any) -> Any:
        out = real(store, seen)
        path = Path(ws, "decisions", "DECISIONS.md")
        path.write_text(path.read_text(encoding="utf-8") + derived(LATE), encoding="utf-8")
        refuse_write(monkeypatch, ws, LATE, times=1)
        return out

    monkeypatch.setattr(block_cas, "delete_unchanged", racing)
    code, body = _if_match(ws, f'"{etag}"')
    assert code == 409 and body["erase_incomplete"]["still_live"] == [LATE], body
    monkeypatch.setattr(block_cas, "delete_unchanged", real)
    code, body = _if_match(ws, f'"{etag}"')
    assert code == 200 and body["tombstoned"] == [LATE], body
    assert _if_match(ws, f'"{etag}"')[0] == 404, "nothing is left, and an absent block is still not found"


def test_the_gate_compares_every_id_of_a_batch_before_the_first_row(ws: str) -> None:
    from mind_mem.erase_door import EraseRequest
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    seen = {SRC: block_cas.door_read(store, SRC), DER: "0" * 32}
    before, rows = corpus_bytes(ws), chain_rows(ws)
    with pytest.raises(StaleBlockError) as caught:
        with get_gate(ws).admit_delete_batch("b", [SRC, DER], rationale="a batch", request=EraseRequest(store, seen)):
            raise AssertionError("the scope opened on a stale record")
    assert caught.value.block_id == DER
    assert (corpus_bytes(ws), chain_rows(ws)) == (before, rows)
    fresh = EraseRequest(store, {SRC: seen[SRC], DER: None})  # None: a door with no read expects nothing
    with get_gate(ws).admit_delete_batch("b", [SRC, DER], rationale="a batch", request=fresh):
        pass
    assert statuses(ws, TSK) == ["tombstoned"] and fresh.tombstoned() == (TSK,)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_change_between_the_compare_and_the_removal_is_told(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """The compare under the removal's own lock stays: the tombstones are written by then, so the reply names them."""
    from mind_mem import derivation_closure, governance_gate

    real = derivation_closure.tombstone_closure

    def racing(gate: Any, plan: Any, actor: str, target_file: str) -> tuple[str, ...]:
        out = real(gate, plan, actor, target_file)
        path = Path(ws, "decisions", "DECISIONS.md")
        path.write_text(path.read_text(encoding="utf-8").replace(f"s {SRC}", "another writer"), encoding="utf-8")
        return out

    monkeypatch.setattr(governance_gate, "tombstone_closure", racing)
    code, body = DOORS[door](ws)
    assert code in (0, 409) and "nothing was removed" not in str(body)
    assert body["erase_incomplete"] == {"source_removed": False, "tombstoned": [DER, TSK], "still_live": [], "verified": True}
    assert statuses(ws, SRC, DER, TSK) == ["active", "tombstoned", "tombstoned"]
    monkeypatch.setattr(governance_gate, "tombstone_closure", real)
    assert DOORS[door](ws)[0] == 200, "the same call again did not finish the erase"
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


def test_a_clear_expects_nothing_before_it_reads(ws: str) -> None:
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["ok"], body["deleted"]) == (200, True, 3), body
    assert mcp(ws)[1]["error"] == f"Block {SRC} not found in DECISIONS.md"
