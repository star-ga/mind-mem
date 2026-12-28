# Copyright 2026 STARGA, Inc.
"""The two text ops (``insert_after_block``, ``replace_range``) meet the rules of a block write.

An op that would write a second record under an id is refused and the file is
unchanged, a new record is created only under a free id, in the file where the
store looks for it, and inside the admission of the apply, so the close record
names it. On Postgres the insert creates a row. An undo of a file that holds an
id two times cannot tell which one to restore, so an operator rollback refuses
it and a crash replay keeps it and names it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from typing import Any

import pytest
from test_apply_rollback_rows import _DSN, folders  # noqa: F401  (a fixture)
from test_undo_journal_rules import _bytes
from test_write_class_regressions import OTHER, TARGET, _get, _stand_in_apply

from mind_mem import apply_engine
from mind_mem.apply_undo import _target
from mind_mem.record_undo import ALL_OR_NONE, BEST_EFFORT, undo_records
from mind_mem.storage import get_block_store

CORPUS = "decisions/DECISIONS.md"
NEW = "D-20261226-077"
MARKDOWN = pytest.mark.parametrize("folders", ["markdown"], indirect=True)


def _record(bid: str, status: str = "active") -> str:
    fields = f"Statement: Inserted text of {bid}\nDate: 2026-12-26\nStatus: {status}\nType: decision\nTags: a\nRationale: a reason"
    return f"[{bid}]\n{fields}\nScope: global\nSupersedes: none\nSources:\n- seed"


def _insert(patch: str, target: str = TARGET, file: str = CORPUS) -> dict[str, Any]:
    return {"op": "insert_after_block", "file": file, "target": target, "patch": patch}


def _replace(patch: str) -> dict[str, Any]:
    span = {"start": "Statement:", "end": "Date:"}
    return {"op": "replace_range", "file": CORPUS, "target": TARGET, "range": span, "patch": patch}


def _stage(ws: str, pid: str, op: dict[str, Any]) -> str:
    fingerprint = apply_engine.compute_fingerprint({"Type": "edit", "TargetBlock": TARGET, "Ops": [op]})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {TARGET}", "Risk: low", "Status: staged"]
    lines += ["Evidence:", "- test evidence", "Rollback: undo journal", f"Fingerprint: {fingerprint}", "Ops:"]
    lines += [f"- op: {op['op']}", f"  file: {op['file']}", f"  target: {op['target']}"]
    lines += ["  patch: |", *(f"    {line}" for line in op["patch"].split("\n"))]
    lines += ["FilesTouched:", f"- {op['file']}", "Sources:", "- test evidence", "ProposedBy: test-proposer", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    found, _source = apply_engine.find_proposal(ws, pid)
    assert found and found["Ops"][0]["patch"] == op["patch"], "positive control: the staged op is not the one of the test"
    return pid


def _run_op(ws: str, op: dict[str, Any]) -> tuple[bool, str]:
    """One op inside the admission of a proposal (the proposal file has no form that carries a ``range``)."""
    from mind_mem.governance_gate import get_gate

    with get_gate(ws).admit_proposal(proposal_id="P-20261226-063", content="[]", actor="apply_engine"):
        return apply_engine.execute_op(ws, op, store=get_block_store(ws))


def _apply(ws: str, op: dict[str, Any], monkeypatch: pytest.MonkeyPatch, *, post_fails: bool = False) -> tuple[bool, str]:
    calls: list[str] = []

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        return (not post_fails or len(calls) == 1), ["test evidence checks"]

    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_engine.apply_proposal(ws, _stage(ws, "P-20261226-062", op))


def _rollback(ws: str, message: str) -> bool:
    ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(apply_engine.rollback(ws, ts, reason="test evidence"))


def _headers(ws: str, bid: str) -> int:
    return _bytes(ws).decode("utf-8").splitlines().count(f"[{bid}]")


def _landed(ws: str) -> list[str]:
    from mind_mem.evidence_objects import EvidenceChain

    entries = EvidenceChain(os.path.join(ws, "memory", "evidence_chain.jsonl"))._entries
    closes = [e.metadata for e in entries if "landed" in (e.metadata or {})]
    return list(closes[-1]["landed"])


@MARKDOWN
@pytest.mark.parametrize("bid", [OTHER, TARGET])
def test_a_text_op_never_writes_a_second_record_under_an_id(folders, bid, monkeypatch) -> None:  # noqa: F811
    path = folders[0]
    before = _bytes(path)
    ok, message = _apply(path, _insert(_record(bid)), monkeypatch)
    assert _headers(path, bid) == 1 and _bytes(path) == before
    assert not ok and bid in message
    ok, message = _run_op(path, _replace("Statement: changed\n" + _record(bid)))
    assert _headers(path, bid) == 1 and _bytes(path) == before
    assert not ok and bid in message and _landed(path) == []


@MARKDOWN
def test_a_patch_that_names_one_new_id_two_times_is_refused(folders, monkeypatch) -> None:  # noqa: F811
    path = folders[0]
    before = _bytes(path)
    ok, message = _apply(path, _insert(_record(NEW) + "\n\n" + _record(NEW)), monkeypatch)
    assert not ok and _bytes(path) == before, message


@MARKDOWN
def test_an_id_that_another_file_holds_or_owns_is_refused(folders, monkeypatch) -> None:  # noqa: F811
    path = folders[0]
    before = _bytes(path)
    ok, message = _apply(path, _insert(_record("T-20261226-001")), monkeypatch)
    assert not ok and _bytes(path) == before, message


@MARKDOWN
def test_an_inserted_record_lands_under_the_admission_and_rolls_back_byte_for_byte(folders, monkeypatch) -> None:  # noqa: F811
    path = folders[0]
    before = _bytes(path)
    ok, message = _apply(path, _insert(_record(NEW)), monkeypatch)
    assert ok and _get(path, NEW)["Status"] == "active", message
    assert _landed(path) == [NEW]
    assert _rollback(path, message) and _bytes(path) == before


@MARKDOWN
def test_a_changed_record_is_named_as_landed(folders) -> None:  # noqa: F811
    path = folders[0]
    ok, message = _run_op(path, _replace("Statement: The alpha service uses plan 5."))
    assert ok and _get(path, TARGET)["Statement"] == "The alpha service uses plan 5.", message
    assert _landed(path) == [TARGET]


@MARKDOWN
def test_a_text_op_outside_every_admission_writes_nothing(folders) -> None:  # noqa: F811
    path = folders[0]
    before = _bytes(path)
    ok, message = apply_engine.execute_op(path, _insert(_record(NEW)))
    assert not ok and "ungated" in message and _bytes(path) == before


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_on_postgres_an_insert_creates_a_row_and_a_text_range_is_refused(folders, monkeypatch) -> None:  # noqa: F811
    path = folders[0]
    os.makedirs(os.path.join(path, "decisions"), exist_ok=True)
    with open(os.path.join(path, CORPUS), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nStatement: a stale copy\nDate: 2026-12-01\n")
    ok, message = _apply(path, _insert(_record(NEW)), monkeypatch)
    assert _get(path, NEW) is not None, message
    assert ok and _rollback(path, message) and _get(path, NEW) is None
    refused, why = apply_engine.execute_op(path, _replace("Statement: x"), store=get_block_store(path))
    assert not refused and "Markdown" in why


def _double(path: str, bid: str) -> Any:
    """A write that an older release allowed: a second record under *bid*, before the first record of the file."""
    from mind_mem.block_store import _atomic_write

    def write() -> None:
        text = _bytes(path).decode("utf-8")
        at = text.index(f"[{TARGET}]")
        _atomic_write(os.path.join(path, CORPUS), text[:at] + _record(bid) + "\n\n" + text[at:])

    return write


@MARKDOWN
@pytest.mark.parametrize("bid", [OTHER, TARGET])
def test_an_undo_never_reports_success_while_an_id_is_there_two_times(folders, bid) -> None:  # noqa: F811
    path = folders[0]
    journal = _stand_in_apply(path, "20261226-000062", [_double(path, bid)])
    doubled = _bytes(path)
    assert _headers(path, bid) == 2, "positive control"
    refused = undo_records(path, journal, ALL_OR_NONE, target=_target(path))
    assert refused.refused and refused.kept.get(bid) == "duplicate_id" and _bytes(path) == doubled
    kept = undo_records(path, journal, BEST_EFFORT, target=_target(path))
    assert bid in kept.kept and _headers(path, bid) == 2, kept


@MARKDOWN
def test_a_double_that_the_journal_does_not_name_refuses_the_rollback(folders) -> None:  # noqa: F811
    from mind_mem.block_store import _atomic_write

    path = folders[0]

    def write() -> None:
        _atomic_write(os.path.join(path, CORPUS), _bytes(path).decode("utf-8") + "\n" + _record(TARGET) + "\n\n" + _record(NEW) + "\n")

    journal = _stand_in_apply(path, "20261226-000063", [write])
    assert ("", TARGET) not in journal.records and _headers(path, TARGET) == 2, "positive control"
    refused = undo_records(path, journal, ALL_OR_NONE, target=_target(path))
    assert refused.refused and refused.kept.get(TARGET) == "duplicate_id"


def test_the_ops_of_a_text_patch_are_probed_before_a_snapshot_is_taken() -> None:
    from mind_mem.apply_create import taken_new_ids

    class Store:
        def get_by_id(self, block_id: str) -> dict[str, str] | None:
            return {"_id": block_id} if block_id == OTHER else None

    for op in (_insert(_record(OTHER)), _replace(_record(OTHER))):
        assert taken_new_ids(Store(), {"Ops": [op]}) == [OTHER], json.dumps(op)
