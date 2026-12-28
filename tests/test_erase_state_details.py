# Copyright 2026 STARGA, Inc.
"""The parts of an erase's state one by one: every copy counts, every expected record is compared, each list is
sorted and names an id one time, and a refusal says only what is true at its step."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CANARY, CLEAR, DER, LATE, SRC, TSK, blk, derived, make, planted, refuse_write, rest, statuses, write

from mind_mem import block_cas, http_transport
from mind_mem.block_cas import StaleBlockError
from mind_mem.derivation_closure import ClosureRefused
from mind_mem.derivation_sources import lines_without_tombstones, workspace_path
from mind_mem.erase_door import EraseRequest
from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate, get_gate
from mind_mem.storage import get_block_store

KEY = "erase_incomplete"
SHARED = "shared/decisions/DECISIONS.md"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _add(ws: str, text: str, rel: str = "decisions/DECISIONS.md") -> None:
    path = Path(ws, rel)
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def _data(caplog: pytest.LogCaptureFixture, event: str) -> list[dict[str, Any]]:
    return [record.__dict__["data"] for record in caplog.records if record.getMessage() == event]


@pytest.mark.parametrize("stale", [SRC, DER, TSK])
def test_each_id_of_a_batch_is_compared(ws: str, stale: str) -> None:
    store = get_block_store(ws)
    seen = {bid: "0" * 32 if bid == stale else block_cas.door_read(store, bid) for bid in (SRC, DER, TSK)}
    with pytest.raises(StaleBlockError) as caught:
        with get_gate(ws).admit_delete_batch("b", [SRC, DER, TSK], rationale="a batch", request=EraseRequest(store, seen)):
            raise AssertionError("the scope opened on a stale record")
    assert caught.value.block_id == stale


def test_the_withheld_ids_are_sorted_and_named_once_with_the_late_ones(ws: str) -> None:
    write(ws, SHARED, derived(DER))  # a second copy of one id, in another corpus
    request = EraseRequest(get_block_store(ws))
    assert request.tombstoned() == () and request.state(ws, [SRC]) is None, "a request that no gate admitted did nothing"
    with get_gate(ws).admit_delete(SRC, rationale="erase the source", request=request):
        _add(ws, derived(LATE) + derived("D-20260101-000"))
    assert request.tombstoned() == ("D-20260101-000", DER, LATE, TSK)
    assert type(request.tombstoned()) is tuple


def test_an_id_with_one_live_copy_is_live(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, derived(DER))
    real, calls = block_cas.write_unchanged, []

    def second_copy_fails(store: Any, block: dict[str, Any], seen: str) -> str:
        calls.append(block["_id"])
        if len(calls) == 2:
            raise planted(ws)
        return real(store, block, seen)

    monkeypatch.setattr(block_cas, "write_unchanged", second_copy_fails)
    _code, body = rest(ws)
    assert calls == [DER, DER], "positive control: the second write is the second copy of the same id"
    assert body[KEY] == {"source_removed": False, "tombstoned": [], "still_live": [DER, TSK], "verified": True}


def test_a_source_copy_in_a_namespace_is_not_the_source(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A delete removes the root record, so a namesake in ``shared/`` does not make the source look present."""
    write(ws, SHARED, blk(SRC))
    monkeypatch.setattr(GovernanceGate, "_record_removals", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no row")))
    assert rest(ws)[1][KEY]["source_removed"] is True


def test_an_id_that_only_an_edge_names_is_in_no_list(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_lineage import add_block_edge

    add_block_edge(ws, "D-20260101-099", SRC, "derived_from")
    refuse_write(monkeypatch, ws, TSK)
    assert rest(ws)[1][KEY] == {"source_removed": False, "tombstoned": [DER], "still_live": [TSK], "verified": True}


def test_a_source_with_no_derived_block_whose_record_fails_is_told_too(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, "decisions/DECISIONS.md", blk(SRC))
    write(ws, "tasks/TASKS.md", "")
    monkeypatch.setattr(GovernanceGate, "_record_removals", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no row")))
    code, body = rest(ws)
    assert code == 409 and body["error"] == "the blocks are erased, but a step after the erase failed; the server log names it"
    assert body[KEY] == {"source_removed": True, "tombstoned": [], "still_live": [], "verified": True}


def test_the_ledger_answers_when_the_corpora_cannot_be_read_after_the_source_went(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mind_mem import derivation_corpora

    real, broken = derivation_corpora.corpus_copies, []

    def read(corpora: Any) -> Any:
        if broken:
            raise ClosureRefused("refusing the erase: shared cannot be read", ", so its closure is unknown", planted(ws))
        return real(corpora)

    deleting = block_cas.delete_unchanged
    monkeypatch.setattr(derivation_corpora, "corpus_copies", read)
    monkeypatch.setattr(block_cas, "delete_unchanged", lambda store, seen: (deleting(store, seen), broken.append(1))[0])
    with caplog.at_level(logging.ERROR):
        code, body = rest(ws)
    assert code == 409 and body[KEY] == {"source_removed": True, "tombstoned": [DER, TSK], "still_live": [], "verified": False}
    assert body["error"].startswith("erase incomplete: the same call again finishes the erase")
    assert body["detail"] == "shared cannot be read (PermissionError, see the server log)"
    (unread,) = _data(caplog, "erase_state_unread")
    assert unread["error"].startswith("ClosureRefused: refusing the erase: shared cannot be read ([Errno 13] Permission denied by policy")
    assert unread["cause"] == unread["error"], "the error behind the second read is the one that stopped the erase"
    assert CANARY not in str(unread) and ws not in str(unread)


@pytest.mark.parametrize("step", ["plan", "write"])
def test_a_refusal_of_the_late_pass_claims_nothing_about_the_source(ws: str, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    late = derived(LATE) * (2 if step == "plan" else 1)  # two copies in one corpus refuse the late plan
    if step == "write":
        refuse_write(monkeypatch, ws, LATE)
    with pytest.raises(ClosureRefused) as caught:
        with get_gate(ws).admit_delete(SRC, rationale="erase the source"):
            _add(ws, late)
            assert get_block_store(ws).delete_block(SRC)
    text = str(caught.value)
    assert ("more than one copy" if step == "plan" else "cannot be tombstoned") in text
    assert "nothing was removed" not in text and "was not removed" not in text, text


def test_the_logs_of_a_failed_exit_name_the_block_the_count_and_the_actor(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(GovernanceGate, "_record_removals", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no row")))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="the door failed"):
        with get_gate(ws).admit_delete(SRC, rationale="erase the source", actor="agent-7"):
            assert get_block_store(ws).delete_block(SRC)
            raise RuntimeError("the door failed")
    assert _data(caplog, "governance_gate.delete_record_failed_after_error") == [{"block_id": SRC, "removed": 1, "actor": "agent-7"}]
    assert statuses(ws, SRC, DER) == [None, "tombstoned"]


@pytest.mark.parametrize("retired", [False, True], ids=["no-rationale", "retired-gate"])
def test_the_refusal_of_an_invalid_delete_names_its_subject(ws: str, retired: bool) -> None:
    gate = GovernanceGate(ws)
    if retired:
        gate.close()
    scopes = {SRC: gate.admit_delete(SRC, rationale=" "), "batch-9": gate.admit_delete_batch("batch-9", [SRC], rationale="")}
    for subject, scope in scopes.items():
        with pytest.raises(GovernanceBypassError) as caught, scope:
            pass
        expected = f"GovernanceGate for {ws!r} was retired (its workspace is gone); refusing to admit {subject!r}"
        if not retired:
            why = "the chain record would say content was destroyed and not say why"
            expected = f"refusing to admit a delete of {subject!r} with no rationale: {why}"
        assert str(caught.value) == expected


def test_a_clear_says_which_step_stopped_it(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store import MarkdownBlockStore

    real, failing = MarkdownBlockStore.delete_block, [OSError("x")]
    write(ws, SHARED, derived(LATE))

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id == TSK:
            raise failing[0]
        return real(self, block_id)

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["detail"]) == (409, "a source was kept, see the lists of this reply")
    failing[0] = GovernanceBypassError("a refusal")
    write(ws, "decisions/DECISIONS.md", blk(SRC))
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["detail"]) == (409, "GovernanceBypassError, see the server log")
    assert (body["removed"], body["sources_left"]) == ([SRC], [TSK])


def test_the_lines_of_a_tombstoned_block_are_blank_and_every_other_line_stays() -> None:
    dead, live = blk(DER, status="tombstoned"), blk(SRC)
    assert lines_without_tombstones(live) == live.split("\n")
    lines = lines_without_tombstones(f"lead\n{dead}{live}{dead}{live}tail")
    blank = [""] * dead.count("\n")
    assert lines == ["lead", *blank, *live.split("\n")[:-1], *blank, *live.split("\n")[:-1], "tail"]
    assert lines_without_tombstones(blk(DER, status="Tombstoned")) == [""] * (blank.__len__() + 1)


@pytest.mark.skipif(os.name == "nt", reason="a link needs a privilege on Windows")
def test_a_path_through_a_link_is_named_from_the_real_root(tmp_path: Path) -> None:
    (tmp_path / "real" / "memory").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert workspace_path(str(tmp_path / "link"), str(tmp_path / "real" / "memory" / "a.md")) == "memory/a.md"
    assert workspace_path(str(tmp_path / "real"), str(tmp_path / "link" / "memory" / "a.md")) == "memory/a.md"
