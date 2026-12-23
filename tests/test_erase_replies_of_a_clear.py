# Copyright 2026 STARGA, Inc.
"""Every reply of ``POST /clear`` is true, and its advice works, over each place a source can be."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, LATE, SRC, TSK, blk, derived, make, planted, refuse_write, write
from _erase_truth import KEY, check_reply, files, follow, live_derived

from mind_mem import block_cas, derivation_corpora, http_transport
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.governance_gate import GovernanceBypassError

ROOT, SHARED, BOB = "decisions/DECISIONS.md", "shared/decisions/DECISIONS.md", "agents/bob/decisions/DECISIONS.md"
IDS = (SRC, DER, TSK)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _clear(ws: str, *sources: str) -> tuple[int, dict[str, Any]]:
    """One clear, its reply checked against the files. *sources* are the ids it covers."""
    before = files(ws)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    if "deleted" in body and KEY not in body:
        in_root = b"".join(data for name, data in files(ws).items() if name.count("/") == 1)
        assert body["ok"] is not any(f"[{bid}]".encode() in in_root for bid in sources), body
    check_reply(ws, before, {key: value for key, value in body.items() if key != "ok"}, *sources)
    return code, body


def _fail_removal(patch: pytest.MonkeyPatch, error: Exception, *ids: str) -> None:
    real = MarkdownBlockStore.delete_block

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id in ids:
            raise error
        return real(self, block_id)

    patch.setattr(MarkdownBlockStore, "delete_block", delete_block)


def test_a_clear_names_each_namespace_that_still_serves_an_id_it_removed(ws: str) -> None:
    write(ws, SHARED, blk(SRC) + blk(TSK, status="tombstoned") + blk("D-20260101-050"))
    write(ws, BOB, blk(SRC) + blk(DER))
    held = {name: data for name, data in files(ws).items() if name.count("/") > 1}
    code, body = _clear(ws, *IDS)
    assert (code, body["ok"], body["deleted"]) == (200, True, 3), body
    assert body["other_copies"] == {SRC: ["agents/bob", "shared"], DER: ["agents/bob"]}
    assert {name: files(ws)[name] for name in held} == held, "a clear changed a namespace copy"


def test_a_clear_with_no_namespace_copy_keeps_its_reply_keys(ws: str) -> None:
    code, body = _clear(ws, *IDS)
    assert (code, sorted(body)) == (200, ["admission", "deleted", "ok", "rationale"]), body


def test_a_clear_does_not_reach_a_source_that_only_a_namespace_holds(ws: str) -> None:
    write(ws, ROOT, derived(DER))
    write(ws, SHARED, blk(SRC))
    code, body = _clear(ws, DER, TSK)
    assert (code, body["deleted"]) == (200, 2) and "other_copies" not in body, "the id of the namespace is no id of this call"
    before = files(ws)
    assert _clear(ws) == (200, {"ok": True, "deleted": 0, "rationale": CLEAR["rationale"], "admission": None}) and files(ws) == before


@pytest.mark.parametrize("error", [OSError("x"), GovernanceBypassError("x")], ids=["kept", "stopped"])
def test_a_cause_that_stays_gets_the_same_state_from_the_second_clear(ws: str, error: Exception) -> None:
    write(ws, SHARED, derived(LATE) + blk(SRC))
    write(ws, ROOT, blk(SRC))
    write(ws, "tasks/TASKS.md", "")
    with pytest.MonkeyPatch.context() as broken:
        _fail_removal(broken, error, SRC)
        code, body = _clear(ws, SRC)
        assert code == 409 and body[KEY] == {"source_removed": False, "tombstoned": [LATE], "still_live": [], "verified": True}, body
        assert (body["removed"], body["sources_left"], body["other_copies"]) == ([], [SRC], {SRC: ["shared"]})
        again, second = _clear(ws, SRC)
        if isinstance(error, GovernanceBypassError):  # a refusal keeps its own reply
            assert (again, second["error"], second["other_copies"]) == (403, "clear refused by governance", {SRC: ["shared"]}), second
        else:
            assert (again, {**second, "admission": None}) == (409, {**body, "admission": None}), second
    follow(ws, body, lambda: _clear(ws, SRC)[1], (SRC,))
    assert _clear(ws) == (200, {"ok": True, "deleted": 0, "rationale": CLEAR["rationale"], "admission": None})


def test_a_generic_error_of_the_second_clear_shows_the_state(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import governance_gate

    write(ws, SHARED, blk(LATE, f"DerivedFrom: {SRC}\n", status="tombstoned"))
    monkeypatch.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(RuntimeError(f"no gate in {ws}")))
    code, body = _clear(ws, *IDS)
    assert code == 409 and body[KEY] == {"source_removed": False, "tombstoned": [LATE], "still_live": [], "verified": True}, body
    assert (body["removed"], body["sources_left"], body["detail"]) == ([], sorted(IDS), "RuntimeError, see the server log")
    write(ws, SHARED, "")
    assert _clear(ws, *IDS) == (500, {"error": "internal block store error", "verified": False, "removed": []})


@pytest.mark.parametrize("held", [False, True], ids=["no-copy", "copy"])
@pytest.mark.parametrize("late_in", [ROOT, SHARED], ids=["late-in-root", "late-in-shared"])
def test_the_advice_of_a_partial_clear_finishes_it(ws: str, held: bool, late_in: str) -> None:
    if held:
        write(ws, BOB, blk(SRC))
    real, texts, path = block_cas.delete_unchanged, [derived(LATE)], Path(ws, late_in)

    def racing(store: Any, seen: Any) -> Any:
        if TSK in seen and texts:  # the last id of the clear: another process adds a block after the source went
            write(ws, late_in, (path.read_text(encoding="utf-8") if path.exists() else "") + texts.pop())
        return real(store, seen)

    with pytest.MonkeyPatch.context() as broken:
        broken.setattr(block_cas, "delete_unchanged", racing)
        refuse_write(broken, ws, LATE)
        code, body = _clear(ws, *IDS)
    assert code == 409 and body[KEY] == {"source_removed": True, "tombstoned": [], "still_live": [LATE], "verified": True}, body
    assert ("a removal by hand" in body["error"]) is (held and late_in == SHARED), body
    assert ("then a delete of each id of still_live" in body["error"]) is held, body
    assert live_derived(ws, *IDS) == [LATE]
    follow(ws, body, lambda: _clear(ws, *IDS)[1], IDS)


def test_a_clear_that_cannot_read_the_corpora_says_so(ws: str) -> None:
    write(ws, BOB, blk(SRC))
    Path(ws, SHARED).mkdir(parents=True)  # a folder with the name of a corpus file: no user can read it as one
    before = files(ws)
    code, body = _clear(ws, *IDS)
    assert code == 403 and body["verified"] is False and "other_copies" not in body and body["removed"] == [], body
    Path(ws, SHARED).rmdir()
    with pytest.MonkeyPatch.context() as broken:
        broken.setattr(MarkdownBlockStore, "get_all", lambda *_a, **_k: (_ for _ in ()).throw(planted(ws)))
        assert _clear(ws, *IDS) == (500, {"error": "internal block store error", "verified": False})
    assert files(ws) == before


def test_a_batch_whose_corpora_cannot_be_read_again_names_the_copies_of_its_plan(ws: str) -> None:
    write(ws, BOB, blk(SRC))
    write(ws, SHARED, derived(LATE))
    real, removing, gone = derivation_corpora.corpus_copies, block_cas.delete_unchanged, []

    def delete_unchanged(store: Any, seen: Any) -> Any:
        gone.append(1)
        return removing(store, seen)

    def corpus_copies(cs: Any) -> Any:
        if gone:
            raise planted(ws)
        return real(cs)

    with pytest.MonkeyPatch.context() as broken:
        broken.setattr(block_cas, "delete_unchanged", delete_unchanged)
        broken.setattr(derivation_corpora, "corpus_copies", corpus_copies)
        code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert code == 409 and body[KEY] == {"source_removed": True, "tombstoned": [LATE], "still_live": [], "verified": False}, body
    assert body["other_copies"] == {SRC: ["agents/bob"]} and "names a removed source" in body["error"], body
    follow(ws, body, lambda: _clear(ws, *IDS)[1], IDS)
