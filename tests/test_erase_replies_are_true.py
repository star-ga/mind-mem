# Copyright 2026 STARGA, Inc.
"""Every reply of an erase door is true, and its advice works: MCP, HTTP and clear, over each place a source can be.

A delete removes the block of the root corpus. A namespace can hold another block under the same id: no door removes
it, and each reply names it in ``other_copies``. Before, a source that only a namespace held was told "deleted".
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, LATE, SRC, TSK, blk, chain_rows, derived, make, planted, refuse_write, statuses, write
from _erase_truth import KEY, check_reply, files, follow, live_derived

from mind_mem import block_cas, derivation_corpora, http_transport
from mind_mem.block_store import MarkdownBlockStore

ROOT, TASKS = "decisions/DECISIONS.md", "tasks/TASKS.md"
BOTH = pytest.mark.parametrize("door", sorted(DOORS))
PLACES = {"shared": ["shared"], "agent": ["agents/bob"], "two": ["agents/bob", "shared"]}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


@pytest.fixture
def broken(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Planted causes; ``broken.undo()`` is the repair, and it keeps the workspace of ``ws``."""
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def _hold(ws: str, spaces: list[str], text: str) -> None:
    for space in spaces:
        write(ws, f"{space}/{ROOT}", text)


def _call(ws: str, door: str, block_id: str = SRC) -> tuple[int, dict[str, Any]]:
    """One call of a single-block door, its reply checked against the files."""
    before = files(ws)
    code, body = DOORS[door](ws, block_id)
    check_reply(ws, before, body, block_id)
    return code, body


def _clear(ws: str, *sources: str) -> tuple[int, dict[str, Any]]:
    before = files(ws)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    check_reply(ws, before, body, *sources)
    return code, body


def _race(patch: pytest.MonkeyPatch, ws: str, text: str, rel: str = ROOT) -> None:
    """Another process appends *text* to *rel* right after the first removal; the source went by then."""
    real, texts, path = block_cas.delete_unchanged, [text], Path(ws, rel)

    def racing(store: Any, seen: Any) -> Any:
        out = real(store, seen)
        if texts:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((path.read_text(encoding="utf-8") if path.exists() else "") + texts.pop(), encoding="utf-8")
        return out

    patch.setattr(block_cas, "delete_unchanged", racing)


def _fail_removal(patch: pytest.MonkeyPatch, ws: str, *ids: str) -> None:
    real = MarkdownBlockStore.delete_block

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id in ids:
            raise planted(ws)
        return real(self, block_id)

    patch.setattr(MarkdownBlockStore, "delete_block", delete_block)


@BOTH
@pytest.mark.parametrize("place", sorted(PLACES))
def test_a_source_that_only_a_namespace_holds_is_not_found_and_nothing_changes(ws: str, door: str, place: str) -> None:
    write(ws, ROOT, derived(DER))
    _hold(ws, PLACES[place], blk(SRC))
    before, rows = files(ws), chain_rows(ws)
    code, body = _call(ws, door)
    assert code in (0, 404) and "not found" in body["error"] and body["other_copies"] == {SRC: PLACES[place]}, body
    assert "source_removed" not in body and KEY not in body, body
    assert (files(ws), chain_rows(ws)) == (before, rows), "the refused call wrote a file or a row"


def test_the_mcp_words_of_that_reply_are_the_words_of_a_missing_block(ws: str) -> None:
    write(ws, ROOT, derived(DER))
    _hold(ws, ["shared"], blk(SRC))
    named = {"_schema_version": "1.0", "block_id": SRC, "other_copies": {SRC: ["shared"]}}
    assert _call(ws, "mcp")[1] == {**named, "error": f"Block {SRC} not found in DECISIONS.md"}
    Path(ws, ROOT).unlink()
    assert _call(ws, "mcp")[1] == {**named, "error": "Source file not found: decisions/DECISIONS.md"}
    assert _call(ws, "rest") == (404, {"error": "block not found", "id": SRC, "other_copies": {SRC: ["shared"]}})


@BOTH
@pytest.mark.parametrize("place", sorted(PLACES))
def test_a_source_in_the_root_and_in_a_namespace_goes_from_the_root_only(ws: str, door: str, place: str) -> None:
    _hold(ws, PLACES[place], blk(SRC))
    held = {name: data for name, data in files(ws).items() if name.startswith(("shared", "agents"))}
    code, body = _call(ws, door)
    assert code == 200 and body["other_copies"] == {SRC: PLACES[place]} and "source_removed" not in body, body
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]
    assert {name: files(ws)[name] for name in held} == held, "a delete changed a namespace copy"


@BOTH
def test_a_source_that_no_corpus_holds_is_finished(ws: str, door: str) -> None:
    write(ws, ROOT, derived(DER))
    code, body = _call(ws, door)
    assert code == 200 and (body["source_removed"], body["tombstoned"], body["still_live"]) == (True, [DER, TSK], []), body
    code, body = _call(ws, door)
    assert code in (0, 404) and "not found" in body["error"] and "other_copies" not in body and "verified" not in body, body


@BOTH
def test_a_missing_source_file_does_not_stop_the_erase_of_what_is_derived(ws: str, door: str) -> None:
    Path(ws, ROOT).unlink()
    code, body = _call(ws, door)
    assert code == 200 and (body["source_removed"], body["tombstoned"]) == (True, [TSK]), body


@BOTH
@pytest.mark.parametrize("in_root", [True, False], ids=["root-too", "absent"])
def test_a_tombstoned_namespace_copy_is_no_copy(ws: str, door: str, in_root: bool) -> None:
    _hold(ws, ["shared"], blk(SRC, status="tombstoned"))
    if not in_root:
        write(ws, ROOT, derived(DER))
    code, body = _call(ws, door)
    assert code == 200 and "other_copies" not in body and body.get("source_removed", False) is not in_root, body
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", "tombstoned"]


@BOTH
@pytest.mark.parametrize("late_in", [ROOT, f"shared/{ROOT}"], ids=["late-in-root", "late-in-shared"])
@pytest.mark.parametrize("held", [[], ["agents/bob"]], ids=["no-copy", "copy"])
def test_the_advice_of_a_partial_erase_finishes_it(ws: str, broken: pytest.MonkeyPatch, door: str, late_in: str, held: list[str]) -> None:
    _hold(ws, held, blk(SRC))
    _race(broken, ws, derived(LATE), late_in)
    refuse_write(broken, ws, LATE)
    code, body = _call(ws, door)
    assert code in (0, 409) and (body[KEY]["source_removed"], body[KEY]["still_live"]) == (True, [LATE]), body
    named = {**({SRC: held} if held else {}), **({LATE: ["shared"]} if late_in != ROOT else {})}
    assert body.get("other_copies", {}) == named, body
    assert ("a delete of each id of still_live" in body["error"]) is bool(held), body
    assert ("the same call again" in body["error"]) is not bool(held), "the same call cannot finish it when a namespace holds the source"
    assert ("a removal by hand" in body["error"]) is bool(held and late_in != ROOT), body
    code, second = _call(ws, door)  # the cause stays
    assert code in ((0, 404) if held else (0, 403)), second
    assert live_derived(ws, SRC) == [LATE], "positive control: the block is still live before the advice"
    broken.undo()
    follow(ws, body, lambda: _call(ws, door)[1], (SRC,))


@BOTH
def test_a_block_that_no_longer_names_the_source_needs_its_own_delete(ws: str, broken: pytest.MonkeyPatch, door: str) -> None:
    """The plan reached it, so the reply names it. The same call would remove the source and leave it."""
    real = block_cas.write_unchanged

    def write_unchanged(store: Any, block: dict[str, Any], seen: str) -> str:
        if block["_id"] == TSK:
            write(ws, TASKS, blk(TSK))
            raise planted(ws)
        return real(store, block, seen)

    broken.setattr(block_cas, "write_unchanged", write_unchanged)
    body = DOORS[door](ws)[1]
    broken.undo()
    assert body[KEY] == {"source_removed": False, "tombstoned": [DER], "still_live": [TSK], "verified": True}, body
    assert "the same call again, then a delete of each id of still_live finishes the erase" in body["error"], body
    follow(ws, body, lambda: _call(ws, door)[1], (SRC, TSK))
    assert statuses(ws, SRC, DER, TSK) == [None, "tombstoned", None]


@BOTH
@pytest.mark.parametrize("held", [[], ["shared"]], ids=["no-copy", "copy"])
def test_a_cause_that_stays_gets_the_same_state_from_the_second_call(
    ws: str, broken: pytest.MonkeyPatch, door: str, held: list[str]
) -> None:
    _hold(ws, held, blk(SRC))
    _fail_removal(broken, ws, SRC)
    first = _call(ws, door)
    assert first[0] in (0, 409) and first[1][KEY]["tombstoned"] == [DER, TSK] and not first[1][KEY]["source_removed"], first
    assert _call(ws, door) == first, "the store is the same, and so is the cause"
    broken.undo()
    follow(ws, first[1], lambda: _call(ws, door)[1], (SRC,))
    assert statuses(ws, SRC) == [None]


@BOTH
def test_a_cause_that_stops_the_gate_shows_the_erase_that_is_not_finished(ws: str, broken: pytest.MonkeyPatch, door: str) -> None:
    from mind_mem import governance_gate

    write(ws, ROOT, derived(DER))  # an earlier call removed the source and stopped there
    broken.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(RuntimeError(f"no gate in {ws}")))
    code, body = _call(ws, door)
    assert code in (0, 409) and body[KEY] == {"source_removed": True, "tombstoned": [], "still_live": [DER, TSK], "verified": True}, body
    broken.undo()
    follow(ws, body, lambda: _call(ws, door)[1], (SRC,))


@BOTH
def test_a_finished_erase_and_an_untouched_one_keep_the_plain_error(ws: str, broken: pytest.MonkeyPatch, door: str) -> None:
    from mind_mem import governance_gate

    broken.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(RuntimeError("no gate")))
    untouched = _call(ws, door)
    write(ws, ROOT, blk(DER, f"DerivedFrom: {SRC}\n", status="tombstoned"))
    write(ws, TASKS, "")
    for code, body in (untouched, _call(ws, door)):
        assert code in (0, 500) and body["error"] == "internal block store error" and KEY not in body and body["verified"] is False, body


@BOTH
def test_corpora_that_cannot_be_read_are_never_told_free_of_a_copy(ws: str, broken: pytest.MonkeyPatch, door: str) -> None:
    _hold(ws, ["shared"], blk(SRC))
    broken.setattr(derivation_corpora, "corpus_copies", lambda _cs: (_ for _ in ()).throw(planted(ws)))
    code, body = _call(ws, door)
    assert code in (0, 500) and body["verified"] is False and "other_copies" not in body, body


@BOTH
def test_a_namespace_that_cannot_be_read_refuses_the_erase_and_says_nothing_of_copies(ws: str, door: str) -> None:
    _hold(ws, ["agents/bob"], blk(SRC))
    Path(ws, "shared", ROOT).mkdir(parents=True)  # a folder with the name of a corpus file: no user can read it as one
    before, rows = files(ws), chain_rows(ws)
    code, body = _call(ws, door)
    assert code in (0, 403) and body["verified"] is False and "shared cannot be read" in body["detail"] and "other_copies" not in body, body
    assert (files(ws), chain_rows(ws)) == (before, rows)


@BOTH
@pytest.mark.parametrize("held", [[], ["shared"]], ids=["no-copy", "copy"])
def test_the_advice_works_when_the_corpora_cannot_be_read_again(ws: str, broken: pytest.MonkeyPatch, door: str, held: list[str]) -> None:
    """A block that raced the call is in no list, because no corpus could be read after it."""
    _hold(ws, held, blk(SRC))
    _race(broken, ws, derived(LATE))
    real, removing, gone = derivation_corpora.corpus_copies, block_cas.delete_unchanged, []

    def delete_unchanged(store: Any, seen: Any) -> Any:
        gone.append(1)
        return removing(store, seen)

    def corpus_copies(cs: Any) -> Any:
        if gone:
            raise planted(ws)
        return real(cs)

    broken.setattr(block_cas, "delete_unchanged", delete_unchanged)
    broken.setattr(derivation_corpora, "corpus_copies", corpus_copies)
    body = DOORS[door](ws)[1]
    broken.undo()
    assert body[KEY] == {"source_removed": True, "tombstoned": [DER, TSK], "still_live": [], "verified": False}, body
    assert body.get("other_copies", {}) == ({SRC: held} if held else {}) and ("names a removed source" in body["error"]) is bool(held), body
    assert live_derived(ws, SRC) == [LATE]
    follow(ws, body, lambda: _call(ws, door)[1], (SRC,))
