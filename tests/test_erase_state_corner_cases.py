# Copyright 2026 STARGA, Inc.
"""The state of a partial erase at its corners: a namesake, a changed plan, a raced source, and corpora that broke."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, LATE, SRC, TSK, blk, corpus_bytes, derived, make, planted, refuse_write, rest, write

from mind_mem import block_cas, http_transport

KEY = "erase_incomplete"
SHARED = "shared/decisions/DECISIONS.md"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def test_a_source_in_the_root_and_in_a_namespace_is_still_there(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, blk(SRC))
    refuse_write(monkeypatch, ws, TSK)
    assert rest(ws)[1][KEY]["source_removed"] is False


def test_a_planned_block_that_lost_its_source_name_is_still_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path, real = Path(ws, "tasks/TASKS.md"), block_cas.write_unchanged

    def write_unchanged(store: Any, block: dict[str, Any], seen: str) -> str:
        if block["_id"] == TSK:
            path.write_text(blk(TSK), encoding="utf-8")
            raise planted(ws)
        return real(store, block, seen)

    monkeypatch.setattr(block_cas, "write_unchanged", write_unchanged)
    assert rest(ws)[1][KEY] == {"source_removed": False, "tombstoned": [DER], "still_live": [TSK], "verified": True}


def test_a_clear_that_stops_before_a_removal_gives_the_plain_advice(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, SHARED, derived(LATE) + derived("D-20260101-005"))
    refuse_write(monkeypatch, ws, "D-20260101-005")
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert code == 409 and body["removed"] == [] and "the same call again finishes the erase" in body["error"], body


def test_a_refusal_before_any_write_with_unreadable_corpora_is_no_partial_erase(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import derivation_corpora
    from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate

    real, reads = derivation_corpora.corpus_copies, []

    def once(corpora: Any) -> Any:
        reads.append(1)
        if len(reads) > 1:
            raise planted(ws)
        return real(corpora)

    monkeypatch.setattr(derivation_corpora, "corpus_copies", once)
    monkeypatch.setattr(GovernanceGate, "admit", lambda *_a, **_k: (_ for _ in ()).throw(GovernanceBypassError("no row")))
    code, body = rest(ws)
    assert code == 403 and KEY not in body, body


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_source_made_between_the_door_read_and_the_gate_changes_nothing(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    write(ws, "decisions/DECISIONS.md", derived(DER))
    real = block_cas.door_read

    def read_then_made(store: Any, block_id: str) -> Any:
        seen = real(store, block_id)
        write(ws, "decisions/DECISIONS.md", blk(SRC) + derived(DER))
        return seen

    monkeypatch.setattr(block_cas, "door_read", read_then_made)
    code, body = DOORS[door](ws)
    assert code in (0, 409) and "nothing was removed" in body["error"], body
    assert corpus_bytes(ws)["decisions/DECISIONS.md"].decode("utf-8").splitlines() == (blk(SRC) + derived(DER)).splitlines()
