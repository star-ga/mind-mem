# Copyright 2026 STARGA, Inc.
"""An erase that stops part of the way says exactly what it did, and the same call again finishes it.

A written tombstone is not rolled back (a withheld derived block is the safe side). Before, the reply of such an
erase said "nothing was removed" or "refused", also when the source was already gone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, LATE, SRC, TSK, blk, derived, make, planted, refuse_write, statuses, write

from mind_mem import block_cas, http_transport
from mind_mem.block_store import MarkdownBlockStore

KEY = "erase_incomplete"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _state(removed: bool, tombstoned: list[str], still_live: list[str], verified: bool = True) -> dict[str, Any]:
    return {"source_removed": removed, "tombstoned": tombstoned, "still_live": still_live, "verified": verified}


def _incomplete(code: int, body: dict[str, Any]) -> dict[str, Any]:
    """The state of a partial erase, checked for the words every door shares."""
    assert code in (0, 409), (code, body)  # MCP has no status code
    assert "the same call again finishes the erase" in body["error"], body
    assert "nothing was removed" not in json.dumps(body) and body.get("status") != "deleted" and body.get("ok") is not True
    state: dict[str, Any] = body[KEY]
    return state


def _race(monkeypatch: pytest.MonkeyPatch, root: str, text: str) -> None:
    """Another process appends *text* to the decisions one time, while the first delete scope is open and the source went."""
    real, texts = block_cas.delete_unchanged, [text]
    path = Path(root, "decisions", "DECISIONS.md")

    def racing(store: Any, seen: Any) -> Any:
        out = real(store, seen)
        if texts:
            path.write_text(path.read_text(encoding="utf-8") + texts.pop(), encoding="utf-8")
        return out

    monkeypatch.setattr(block_cas, "delete_unchanged", racing)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_refusal_at_the_first_tombstone_wrote_nothing_and_says_so(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    refuse_write(monkeypatch, ws, DER)
    code, body = DOORS[door](ws)
    assert code in (0, 403) and "refused by governance" in body["error"] and KEY not in body, body
    assert statuses(ws, SRC, DER, TSK) == ["active", "active", "active"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_refusal_at_the_second_tombstone_names_the_first(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    refuse_write(monkeypatch, ws, TSK, times=1)
    code, body = DOORS[door](ws)
    assert _incomplete(code, body) == _state(False, [DER], [TSK])
    assert body["detail"].startswith(f"derived block {TSK} in the workspace root cannot be tombstoned (PermissionError"), body
    assert statuses(ws, SRC, DER, TSK) == ["active", "tombstoned", "active"]
    assert DOORS[door](ws)[0] == 200, "the same call again did not finish the erase"
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_late_pass_that_fails_says_the_source_is_gone(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    _race(monkeypatch, ws, derived(LATE))
    refuse_write(monkeypatch, ws, LATE, times=1)
    code, body = DOORS[door](ws)
    assert _incomplete(code, body) == _state(True, [DER, TSK], [LATE])
    assert "not removed" not in json.dumps(body), body
    assert statuses(ws, SRC, LATE) == [None, "active"]
    code, body = DOORS[door](ws)
    assert code == 200, "the same call again did not finish the erase"
    assert (body["source_removed"], body["tombstoned"], body["still_live"]) == (True, [LATE], []), body
    assert statuses(ws, SRC, DER, TSK, LATE) == [None, "tombstoned", "tombstoned", "tombstoned"]
    code, body = DOORS[door](ws)
    assert code in (0, 404) and "not found" in body["error"], "a finished erase has nothing left to do"


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_second_live_copy_made_in_the_scope_is_named_live(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """A twin in one corpus stays until the operator repairs it: the detail names it, then the same call finishes."""
    _race(monkeypatch, ws, derived(DER))
    code, body = DOORS[door](ws)
    assert _incomplete(code, body) == _state(True, [TSK], [DER])
    assert "more than one copy" in body["detail"], body
    monkeypatch.undo()
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    write(ws, "decisions/DECISIONS.md", derived(DER))  # the operator keeps one copy
    code, body = DOORS[door](ws)
    assert code == 200 and body["tombstoned"] == [DER], body
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_that_fails_to_remove_the_source_names_the_tombstones(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    real, left = MarkdownBlockStore.delete_block, [1]

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if left.pop() if left else 0:
            raise planted(ws)
        return real(self, block_id)

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = DOORS[door](ws)
    assert _incomplete(code, body) == _state(False, [DER, TSK], [])
    assert body["detail"] == "PermissionError, see the server log"
    assert DOORS[door](ws)[0] == 200
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_failure_before_any_write_claims_no_partial_erase(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        raise planted(ws)

    write(ws, "decisions/DECISIONS.md", blk(SRC))
    write(ws, "tasks/TASKS.md", "")
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = DOORS[door](ws)
    assert code in (0, 500) and body["error"] == "internal block store error" and KEY not in body, body
    assert statuses(ws, SRC) == ["active"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_tombstone_that_landed_before_its_error_is_a_write(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """The store wrote the row and then raised (a failed read-back): the reply must not say that nothing changed."""
    real = block_cas.write_unchanged

    def lands_then_raises(store: Any, block: dict[str, Any], seen: str) -> str:
        real(store, block, seen)
        raise planted(ws)

    monkeypatch.setattr(block_cas, "write_unchanged", lands_then_raises)
    assert _incomplete(*DOORS[door](ws)) == _state(False, [DER], [TSK])


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_failed_removal_record_is_not_reported_as_a_refusal(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate

    def fails(self: GovernanceGate, *_args: Any, **_kwargs: Any) -> None:
        raise GovernanceBypassError(f"no row for {ws}")

    monkeypatch.setattr(GovernanceGate, "_record_removals", fails)
    code, body = DOORS[door](ws)
    assert code in (0, 409) and body["error"].startswith("the blocks are erased, but a step after the erase failed"), body
    assert body[KEY] == _state(True, [DER, TSK], []) and ws not in json.dumps(body)
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_corpus_that_cannot_be_read_again_is_said(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """The lists then come from the writes themselves, and ``verified`` is false."""
    from mind_mem import derivation_corpora
    from mind_mem.derivation_closure import ClosureRefused

    refuse_write(monkeypatch, ws, TSK)
    real, reads = derivation_corpora.corpus_copies, []

    def second_read_fails(corpora: Any) -> Any:
        reads.append(1)
        if len(reads) > 1:
            raise ClosureRefused("refusing the erase: shared cannot be read", "", planted(ws))
        return real(corpora)

    write(ws, "decisions/DECISIONS.md", blk(SRC) + derived(DER) + blk(LATE, f"DerivedFrom: {SRC}\n", status="tombstoned"))
    monkeypatch.setattr(derivation_corpora, "corpus_copies", second_read_fails)
    assert _incomplete(*DOORS[door](ws)) == _state(False, [DER, LATE], [TSK], verified=False)


def test_a_clear_that_stops_after_a_removal_says_what_is_left(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.governance_gate import GovernanceBypassError

    real = MarkdownBlockStore.delete_block

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id == DER:
            raise GovernanceBypassError(f"a refusal that names {ws}")
        return real(self, block_id)

    write(ws, "shared/decisions/DECISIONS.md", derived(LATE))
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert _incomplete(code, body) == _state(False, [LATE], [])
    assert (body["removed"], body["sources_left"]) == ([SRC], [DER, TSK]) and ws not in json.dumps(body), body
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", real)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["ok"], body["deleted"]) == (200, True, 2), body


def test_a_clear_that_keeps_a_source_names_the_derived_blocks_it_withheld(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real = MarkdownBlockStore.delete_block

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id == SRC:
            raise planted(ws)
        return real(self, block_id)

    write(ws, "shared/decisions/DECISIONS.md", derived(LATE))
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert _incomplete(code, body) == _state(False, [LATE], [])
    assert (body["failed"], body["removed"], body["sources_left"], body["deleted"]) == ([SRC], [DER, TSK], [SRC], 2), body


def test_a_clear_that_left_a_derived_block_live_says_how_to_reach_it(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second clear finds no source to start from, so the reply names the delete that reaches the block."""
    write(ws, "tasks/TASKS.md", "")
    write(ws, "shared/decisions/DECISIONS.md", blk("D-20260101-070"))
    real, shared = block_cas.delete_unchanged, Path(ws, "shared", "decisions", "DECISIONS.md")

    def racing(store: Any, seen: Any) -> Any:
        shared.write_text(derived(LATE), encoding="utf-8")
        return real(store, seen)

    monkeypatch.setattr(block_cas, "delete_unchanged", racing)
    refuse_write(monkeypatch, ws, LATE, times=1)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert code == 409 and body[KEY] == _state(True, [], [LATE]), body
    assert "a delete of each id of removed withholds the blocks of still_live" in body["error"]
    assert "the same call again finishes the erase" not in body["error"]
    assert body["removed"] == [SRC, DER] and body["sources_left"] == []
    monkeypatch.setattr(block_cas, "delete_unchanged", real)
    replies = [DOORS["rest"](ws, block_id)[0] for block_id in body["removed"]]
    assert replies == [200, 404] and "Status: tombstoned" in shared.read_text(encoding="utf-8")


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_corpus_file_that_stops_the_removal_is_named(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    """The cause stays until the operator repairs the file, so the detail names it from the workspace root."""
    from mind_mem.block_store import CorpusEncodingError

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        raise CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97 at position 30 is not valid UTF-8")

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = DOORS[door](ws)
    assert _incomplete(code, body) == _state(False, [DER, TSK], [])
    assert body["detail"] == "decisions/LEGACY.md: byte 0x97 at position 30 is not valid UTF-8"


def test_a_tombstoned_block_can_be_deleted_by_its_own_id(ws: str) -> None:
    """An erase withholds a derived block and keeps its text; a delete of that id removes the text too."""
    assert DOORS["rest"](ws)[0] == 200
    assert f"s {DER}" in Path(ws, "decisions", "DECISIONS.md").read_text(encoding="utf-8")
    assert DOORS["rest"](ws, DER)[0] == 200
    assert f"s {DER}" not in Path(ws, "decisions", "DECISIONS.md").read_text(encoding="utf-8")


def test_a_clear_names_each_block_an_error_kept(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no derived block outside the batch the reply keeps its form, and it no longer answers ``ok`` over a kept block."""
    real = MarkdownBlockStore.delete_block
    monkeypatch.setattr(
        MarkdownBlockStore, "delete_block", lambda self, bid: (_ for _ in ()).throw(planted(ws)) if bid == TSK else real(self, bid)
    )
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["ok"], body["deleted"], body["failed"]) == (200, False, 2, [TSK]) and KEY not in body, body
