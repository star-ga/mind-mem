# Copyright 2026 STARGA, Inc.
"""What a failed delete says and logs at its rare steps: no store, a file that stays broken, a source that another call took."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, INTERNAL, LATE, SRC, TSK, blk, derived, logged, make, planted, refuse_write, write
from _erase_truth import KEY, files

from mind_mem import block_cas, derivation_corpora, governance_gate, http_transport
from mind_mem.block_store import CorpusEncodingError, MarkdownBlockStore

BOTH = pytest.mark.parametrize("door", sorted(DOORS))
SHARED = "shared/decisions/DECISIONS.md"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _clear(ws: str) -> tuple[int, dict[str, Any]]:
    return http_transport._handle_clear(ws, dict(CLEAR), actor="alice")


def _legacy(ws: str, *ids: str) -> Any:
    """A ``delete_block`` that cannot decode a corpus file, for each id of *ids*."""
    real = MarkdownBlockStore.delete_block

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id in ids:
            raise CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97 at position 3")
        return real(self, block_id)

    return delete_block


@BOTH
def test_a_door_with_no_store_has_read_no_corpus(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    def fails(*_args: Any, **_kwargs: Any) -> Any:
        raise planted(ws)

    monkeypatch.setattr("mind_mem.mcp.tools.memory_ops.get_block_store", fails)  # first: its import binds the real one
    monkeypatch.setattr("mind_mem.storage.get_block_store", fails)
    code, body = DOORS[door](ws)
    assert code in (0, 500) and (body["error"], body["verified"]) == (INTERNAL[door], False) and KEY not in body, body


@BOTH
def test_a_file_that_stays_broken_is_named_by_each_call(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", _legacy(ws, SRC))
    replies = [DOORS[door](ws) for _ in range(2)]
    assert replies[0] == replies[1] and replies[0][0] in (0, 409), replies
    assert replies[1][1]["detail"] == "decisions/LEGACY.md: byte 0x97 at position 3"
    assert replies[1][1][KEY] == {"source_removed": False, "tombstoned": [DER, TSK], "still_live": [], "verified": True}


def test_a_gate_that_cannot_decode_a_file_names_it_for_each_door(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(_ws: str) -> Any:
        raise CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97")

    monkeypatch.setattr(governance_gate, "get_gate", fails)
    named = {"error": "corpus file is not valid UTF-8", "code": "corpus_encoding", "detail": "byte 0x97", "file": "decisions/LEGACY.md"}
    assert _clear(ws) == (500, {**named, "verified": False, "removed": []})
    assert DOORS["rest"](ws) == (500, {**named, "verified": False, "id": SRC})
    write(ws, SHARED, blk(LATE, f"DerivedFrom: {SRC}\n", status="tombstoned"))
    code, body = _clear(ws)
    assert code == 409 and body["detail"] == "decisions/LEGACY.md: byte 0x97" and body[KEY]["tombstoned"] == [LATE], body


def test_a_clear_that_kept_a_source_and_cannot_read_again_names_what_it_wrote(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, derived(LATE))
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", _legacy(ws, SRC))
    real, reads = derivation_corpora.corpus_copies, []

    def corpus_copies(cs: Any) -> Any:
        reads.append(1)
        if len(reads) > 3:  # the plan, the check of the tombstones and the late pass could read
            raise planted(ws)
        return real(cs)

    monkeypatch.setattr(derivation_corpora, "corpus_copies", corpus_copies)
    code, body = _clear(ws)
    assert len(reads) == 4 and code == 409, body
    assert body[KEY] == {"source_removed": False, "tombstoned": [LATE], "still_live": [], "verified": False}, body
    assert (body["ok"], body["removed"], body["sources_left"], body["undecodable"][0]["id"]) == (False, [DER, TSK], [SRC], SRC)


@BOTH
def test_a_source_that_another_call_took_is_not_found_and_its_copy_is_named(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    write(ws, "decisions/DECISIONS.md", blk(SRC))
    write(ws, "tasks/TASKS.md", "")
    write(ws, SHARED, blk(SRC))
    real = block_cas.delete_unchanged

    def raced(store: Any, seen: Any) -> Any:
        write(ws, "decisions/DECISIONS.md", "")
        return real(store, seen)

    monkeypatch.setattr(block_cas, "delete_unchanged", raced)
    body = DOORS[door](ws)[1]
    named = {"other_copies": {SRC: ["shared"]}}
    if door == "rest":
        assert body == {"error": "block not found", "id": SRC, **named}
    else:
        assert body == {"_schema_version": "1.0", "error": f"Block {SRC} not found in DECISIONS.md", "block_id": SRC, **named}
    assert files(ws)[SHARED].decode("utf-8").splitlines() == blk(SRC).splitlines()


def test_the_log_holds_why_the_absence_was_not_read(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from mind_mem.erase_door import _is_absent

    class Broken:
        def get_by_id(self, _block_id: str) -> Any:
            raise planted(ws)

    with caplog.at_level(logging.ERROR):
        assert _is_absent(ws, Broken(), SRC) is False
    (record,) = [item.__dict__ for item in caplog.records if item.getMessage() == "erase_absence_unread"]
    assert record["data"] == {"error": logged(planted(ws), ws), "cause": ""}


def test_the_log_names_the_block_whose_file_was_missing(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    write(ws, "decisions/DECISIONS.md", "")
    write(ws, "tasks/TASKS.md", "")
    monkeypatch.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(FileNotFoundError("no chain")))
    with caplog.at_level(logging.ERROR):
        assert DOORS["rest"](ws) == (404, {"error": "block not found", "verified": False, "id": SRC})
    (record,) = [item.__dict__ for item in caplog.records if item.getMessage() == "delete_memory_failed"]
    assert (record["error"], record["cause"], record["status"]) == (f"AbsentBlockError: {SRC}", "FileNotFoundError: no chain", 404)


def test_a_copy_that_went_while_the_scope_was_open_is_not_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, blk(SRC))
    real = block_cas.delete_unchanged
    monkeypatch.setattr(block_cas, "delete_unchanged", lambda store, seen: (write(ws, SHARED, ""), real(store, seen))[1])
    code, body = DOORS["rest"](ws)
    assert code == 200 and "other_copies" not in body, body


def test_each_live_block_of_a_namespace_is_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    last = "D-20260101-005"
    write(ws, SHARED, derived(LATE) + derived(last))
    refuse_write(monkeypatch, ws, LATE, last, TSK)
    body = DOORS["rest"](ws)[1]
    assert body[KEY]["still_live"] == [LATE, last, TSK] and body["other_copies"] == {LATE: ["shared"], last: ["shared"]}, body


def test_a_late_refusal_of_a_batch_says_nothing_about_its_sources(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """One source went and one stays, so neither word would be true for both."""
    from mind_mem.derivation_closure import ClosureRefused
    from mind_mem.storage import get_block_store

    refuse_write(monkeypatch, ws, LATE)
    with pytest.raises(ClosureRefused) as caught:
        with governance_gate.get_gate(ws).admit_delete_batch("b", [SRC, DER], rationale="a batch of two"):
            assert get_block_store(ws).delete_block(DER)
            write(ws, SHARED, derived(LATE))
    assert "cannot be tombstoned" in str(caught.value) and "was not removed" not in str(caught.value)
