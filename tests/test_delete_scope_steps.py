# Copyright 2026 STARGA, Inc.
"""The steps of a delete scope do not depend on each other: validation first, then each exit step on its own.

* A call with no rationale, or to a retired gate, is refused before any corpus is read.
* The late tombstone pass runs also when the removal record fails, and the record is written also when the pass fails.
* A read of a row store that fails for any reason leaves its schema flag as it was.
* A source given as one text is one source, never its characters.
* The expiry class belongs to the code of the sweep itself: a helper in another module that deletes is an erase.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import DER, LATE, SRC, TSK, blk, derived, make, statuses

from mind_mem import derivation_closure, derivation_corpora
from mind_mem.derivation_closure import as_sources, deriving_from
from mind_mem.derivation_sources import derived_from_field
from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate, get_gate


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _race_and_remove(ws: str) -> None:
    from mind_mem.storage import get_block_store

    path = Path(ws, "decisions", "DECISIONS.md")
    path.write_text(path.read_text(encoding="utf-8") + derived(LATE), encoding="utf-8")
    assert get_block_store(ws).delete_block(SRC)


@pytest.mark.parametrize("batch", [False, True], ids=["block", "batch"])
@pytest.mark.parametrize("bad", ["rationale", "blank", "retired"])
def test_an_invalid_delete_reads_no_corpus(ws: str, monkeypatch: pytest.MonkeyPatch, batch: bool, bad: str) -> None:
    reads: list[Any] = []
    monkeypatch.setattr(derivation_corpora, "corpus_copies", lambda cs: reads.append(cs))
    gate = GovernanceGate(ws)
    if bad == "retired":
        gate.close()
    rationale = {"rationale": "", "blank": " \t", "retired": "a reason"}[bad]
    with pytest.raises(GovernanceBypassError, match="was retired" if bad == "retired" else "with no rationale"):
        with gate.admit_delete_batch("b", [SRC], rationale=rationale) if batch else gate.admit_delete(SRC, rationale=rationale):
            raise AssertionError("the scope opened")
    assert reads == []


def test_an_invalid_delete_gives_its_own_error_over_a_closure_refusal(ws: str) -> None:
    config = Path(ws, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**data, "derivation_closure": {"max_closure": 0}}), encoding="utf-8")
    with pytest.raises(GovernanceBypassError, match="with no rationale"):
        with get_gate(ws).admit_delete(SRC, rationale=""):
            pass
    with pytest.raises(GovernanceBypassError, match="ceiling of 0"):  # positive control: the closure refuses this erase
        with get_gate(ws).admit_delete(SRC, rationale="a reason"):
            pass


@pytest.mark.parametrize("raises", [False, True], ids=["ok-exit", "error-exit"])
def test_the_late_pass_runs_when_the_removal_record_fails(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raises: bool
) -> None:
    def fails(self: GovernanceGate, *_args: Any, **_kwargs: Any) -> None:
        raise OSError("the record could not be written")

    monkeypatch.setattr(GovernanceGate, "_record_removals", fails)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError if raises else OSError, match="the door" if raises else "the record"):
        with get_gate(ws).admit_delete(SRC, rationale="erase the source"):
            _race_and_remove(ws)
            if raises:
                raise RuntimeError("the door failed")
    assert statuses(ws, SRC, DER, TSK, LATE) == [None, "tombstoned", "tombstoned", "tombstoned"], "a derived block stays served"
    logged = [r.getMessage() for r in caplog.records]
    assert ("governance_gate.delete_record_failed_after_error" in logged) is raises


def test_a_late_pass_that_fails_after_an_error_is_logged_and_the_removal_is_recorded(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mind_mem import governance_gate

    def fails(*_args: Any) -> Any:
        raise OSError(f"the late read failed in {ws}/shared")

    monkeypatch.setattr(governance_gate, "late_derivations", fails)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="the door failed"):
        with get_gate(ws).admit_delete(SRC, rationale="erase the source"):
            _race_and_remove(ws)
            raise RuntimeError("the door failed")
    failed = [r for r in caplog.records if r.getMessage() == "governance_gate.late_tombstones_failed_after_error"]
    assert len(failed) == 1 and failed[0].__dict__["data"] == {
        "block_id": SRC,
        "removed": 1,
        "error": "OSError: the late read failed in shared",
    }
    rows = [json.loads(line) for line in Path(ws, "memory", "evidence_chain.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["metadata"]["removed_count"] for r in rows if r["metadata"].get("delete_phase") == "removed"] == [1]


@pytest.mark.parametrize("error", [OSError("driver"), RuntimeError("driver"), KeyboardInterrupt()], ids=["os", "runtime", "interrupt"])
def test_a_failed_row_read_puts_the_schema_flag_back(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    from mind_mem import read_own_write

    class _Store:
        _schema_ready = False

    store, reads = _Store(), []

    def get_all_current(read: _Store, *, active_only: bool) -> list[dict[str, Any]]:
        reads.append(read._schema_ready)
        raise error

    monkeypatch.setattr(read_own_write, "get_all_current", get_all_current)
    with pytest.raises(type(error)):
        derivation_corpora._rows(store)
    assert reads == [True] and store._schema_ready is False, "a later read of this instance skips its schema bootstrap"


def test_a_source_given_as_one_text_is_one_source() -> None:
    assert as_sources(SRC) == (SRC,) and as_sources([SRC, DER, SRC]) == (SRC, DER) and as_sources(()) == ()
    assert as_sources(item for item in (7, "7", None)) == ("7", "None")
    assert derived_from_field(SRC) == {"DerivedFrom": SRC}
    with deriving_from(SRC) as sources:
        assert sources == (SRC,)


@pytest.mark.parametrize("given", [SRC, [SRC], (SRC, SRC)], ids=["text", "list", "tuple"])
def test_a_signal_names_a_source_given_as_one_text(ws: str, given: Any) -> None:
    from mind_mem.capture import append_signals

    signal = {"line": 1, "type": "decision", "text": "a finding on the source", "pattern": "p", "confidence": "medium", "priority": "P2"}
    assert append_signals(ws, [{**signal, "derived_from": given}], "2026-01-01") == 1
    text = Path(ws, "intelligence", "SIGNALS.md").read_text(encoding="utf-8")
    assert f"\nDerivedFrom: {SRC}\n" in text, text


def test_only_the_sweep_itself_is_an_expiry(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import compaction

    classes: list[str] = []
    real = derivation_closure.door_class
    monkeypatch.setattr(derivation_closure, "door_class", lambda code: classes.append(real(code)) or classes[-1])
    signal = "SIG-20200101-001"
    Path(ws, "intelligence", "SIGNALS.md").write_text(blk(signal, status="resolved").replace("2026-01-01", "2020-01-01"), encoding="utf-8")
    assert compaction.compact_signals(ws, days=30) == [f"Removed signal {signal} (resolved)"]

    def helper_of_the_sweep() -> None:
        with get_gate(ws).admit_delete(SRC, rationale="a helper that the sweep could call"):
            pass

    helper_of_the_sweep()
    assert classes == ["retire", "erase"], "a helper took the class of the sweep, or the sweep lost it"
