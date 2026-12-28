# Copyright 2026 STARGA, Inc.
"""An approval supersedes the block that the proposal was made from, and no other text.

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from collections.abc import Callable
from typing import Any

import pytest
from _older_proposal import without_source_digest
from test_apply_rollback_rows import _stage
from write_class.harness import RECORDS, make_workspace

from mind_mem.apply_engine import apply_proposal, compute_fingerprint, find_proposal
from mind_mem.approval_identity import approving_as, local_operator
from mind_mem.block_cas import read_for_write, write_unchanged
from mind_mem.governance_gate import get_gate
from mind_mem.storage import _backend_name, get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
OLD = RECORDS[0]


@pytest.fixture(params=["markdown", "postgres"])
def ws(request: pytest.FixtureRequest, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    if request.param == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = make_workspace(str(tmp_path), request.param, 92, _DSN)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _approve(ws: str, pid: str, dry_run: bool = False) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()), approving_as(local_operator()):
        return apply_proposal(ws, pid, dry_run=dry_run)


def _change(ws: str, **fields: str) -> None:
    store = get_block_store(ws)
    with get_gate(ws).admit_proposal(proposal_id="EDIT", content="[]", actor="another writer"):
        block, seen = read_for_write(store, OLD)
        assert block is not None
        write_unchanged(store, {**block, **fields}, seen)


def _records(ws: str) -> dict[str, dict[str, Any]]:
    return {b["_id"]: {k: v for k, v in b.items() if not k.startswith("_")} for b in get_block_store(ws).get_all(active_only=False)}


CHANGES: dict[str, tuple[Callable[[str], None], str]] = {
    "changed": (lambda ws: _change(ws, Statement="The service listens on port 7777."), f"{OLD} changed after"),
    "revoked": (lambda ws: _change(ws, Status="revoked"), f"{OLD} is not active any more (Status: revoked)"),
    "superseded": (lambda ws: _change(ws, Status="superseded", SupersededBy=RECORDS[1]), f"{OLD} is superseded by {RECORDS[1]}"),
}


@pytest.mark.parametrize("how", sorted(CHANGES))
def test_an_approval_refuses_a_source_that_is_another_one_now(ws: str, how: str) -> None:
    pid, _new = _stage(ws, OLD, "alpha")
    change, reason = CHANGES[how]
    change(ws)
    before = _records(ws)
    for dry_run in (True, False):
        done, message = _approve(ws, pid, dry_run)
        assert not done and reason in message, message
    assert _records(ws) == before
    assert (find_proposal(ws, pid)[0] or {})["Status"] == "staged"


def test_an_approval_of_an_unchanged_source_lands(ws: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    done, message = _approve(ws, pid)
    assert done, message
    held = _records(ws)
    assert (held[OLD]["Status"], held[OLD]["SupersededBy"], held[new_id]["Status"]) == ("superseded", new_id, "active")


@pytest.mark.parametrize("how", ["revoked", "superseded"])
def test_an_older_proposal_does_not_retire_a_decision_that_is_not_live(ws: str, how: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    without_source_digest(ws, pid)
    change, reason = CHANGES[how]
    change(ws)
    before = _records(ws)
    for dry_run in (True, False):
        done, message = _approve(ws, pid, dry_run)
        assert not done and reason in message, message
    assert _records(ws) == before and new_id not in before


def test_an_older_proposal_is_refused_inside_the_op_too(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_engine

    pid, new_id = _stage(ws, OLD, "alpha")
    without_source_digest(ws, pid)
    real = apply_engine.create_snapshot

    def retired_first(*args: Any, **kwargs: Any) -> Any:
        CHANGES["superseded"][0](ws)
        return real(*args, **kwargs)

    monkeypatch.setattr(apply_engine, "create_snapshot", retired_first)
    done, message = _approve(ws, pid)
    held = _records(ws)
    assert not done and f"{OLD} is superseded by {RECORDS[1]}" in message, message
    assert held[OLD]["SupersededBy"] == RECORDS[1] and new_id not in held


def _by_scan(ws: str, *given: Any) -> str:
    """The revocation that a scan stages for :data:`OLD`. *given*: the decisions that it read; without them it asks the store."""
    from mind_mem import intel_scan

    drift = [{"signal": "dead_decisions", "evidence": [OLD]}]
    assert intel_scan.generate_proposals([], drift, ws, {}, intel_scan.IntelReport(), *given) == 1
    with open(os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md"), encoding="utf-8") as handle:
        return re.findall(r"^ProposalId: (\S+)$", handle.read(), re.MULTILINE)[-1]


def test_a_revocation_of_a_scan_lands_only_on_the_text_that_the_scan_read(ws: str) -> None:
    pid = _by_scan(ws)
    CHANGES["changed"][0](ws)
    done, message = _approve(ws, pid)
    assert not done and f"{OLD} changed after" in message, message
    assert _records(ws)[OLD]["Status"] == "active"


def test_a_revocation_of_a_scan_lands_on_an_unchanged_decision(ws: str) -> None:
    from mind_mem.intel_scan import load_all

    done, message = _approve(ws, _by_scan(ws, load_all(ws)["decisions"]))
    assert done, message
    assert _records(ws)[OLD]["Status"] == "revoked"


def test_a_scan_of_a_database_reads_the_decision_there_and_not_in_an_older_file(ws: str) -> None:
    from mind_mem.intel_scan import load_all

    read = [{**block, "Statement": "An older text."} if block["_id"] == OLD else block for block in load_all(ws)["decisions"]]
    in_a_file = _backend_name(ws) == "markdown"  # there the text that the scan read is the store
    done, message = _approve(ws, _by_scan(ws, read))
    assert done is not in_a_file, message


@pytest.mark.parametrize("second", ["superseded", "revoked"])
def test_an_older_proposal_that_retires_one_decision_in_two_steps_lands(ws: str, second: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    without_source_digest(ws, pid)
    proposal, path = find_proposal(ws, pid)
    assert proposal is not None and path is not None
    step = f"- op: set_status\n  file: decisions/DECISIONS.md\n  target: {OLD}\n  status: {second}\n  history: retired by hand\n"
    with open(path, encoding="utf-8") as handle:
        head, name, tail = handle.read().partition(f"ProposalId: {pid}\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(head + name + tail.replace("Fingerprint:", step + "Fingerprint:", 1))
    changed, _path = find_proposal(ws, pid)
    assert changed is not None and len(changed["Ops"]) == 2
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(proposal["Fingerprint"], compute_fingerprint(changed)))
    done, message = _approve(ws, pid)
    assert done, message
    assert _records(ws)[OLD]["Status"] == second and new_id in _records(ws)


def test_a_repair_of_a_field_lands_only_on_the_text_that_the_lint_read(tmp_path: Any) -> None:
    import test_lint_autofix as lint_tests

    from mind_mem.lint import RULE_STALE_DATE, lint
    from mind_mem.lint_autofix import lint_autofix
    from mind_mem.mm_cli import config_set

    ws = lint_tests._make_ws()
    config_set(os.path.join(ws, "mind-mem.json"), "governance_mode", "propose_apply")
    finding = next(f for f in lint(ws) if f.rule == RULE_STALE_DATE)
    pid = lint_autofix(ws, finding.finding_id, now=lint_tests.FIXED_NOW)
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    text = open(path, encoding="utf-8").read()
    head, sep, tail = text.partition(f"[{finding.block_id}]\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(head + sep + re.sub(r"(?m)^Rationale: .*$", "Rationale: Another reason.", tail, count=1))
    done, message = _approve(ws, pid, dry_run=True)
    assert not done and f"{finding.block_id} changed after" in message, message


def test_a_proposal_of_an_older_release_goes_on_as_before(ws: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    without_source_digest(ws, pid)
    _change(ws, Statement="The service listens on port 7777.")
    done, message = _approve(ws, pid)
    assert done, message
    assert _records(ws)[OLD]["SupersededBy"] == new_id


def test_a_source_that_changes_between_the_check_and_the_op_is_refused(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_engine

    pid, new_id = _stage(ws, OLD, "alpha")
    real = apply_engine.create_snapshot

    def changed_first(*args: Any, **kwargs: Any) -> Any:
        _change(ws, Statement="The service listens on port 7777.")
        return real(*args, **kwargs)

    monkeypatch.setattr(apply_engine, "create_snapshot", changed_first)
    done, message = _approve(ws, pid)
    assert not done and f"{OLD} changed after" in message, message
    held = _records(ws)
    assert held[OLD]["Statement"] == "The service listens on port 7777." and new_id not in held


def test_the_digest_is_part_of_the_fingerprint(ws: str) -> None:
    pid, _new = _stage(ws, OLD, "alpha")
    proposal, path = find_proposal(ws, pid)
    assert proposal is not None and path is not None
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(proposal["Ops"][0]["source_digest"], "b1-" + "0" * 32))
    done, message = _approve(ws, pid)
    assert not done and "Validation failed" in message


def test_a_duplicate_repair_refuses_a_twin_that_changed(tmp_path: Any) -> None:
    """The other staged change that supersedes: the lint retires a decision that says the same as another one."""
    import test_lint_autofix as lint_tests

    from mind_mem.lint import RULE_DUPLICATE_BLOCK, lint
    from mind_mem.lint_autofix import lint_autofix

    ws = _lint_workspace(lint_tests, str(tmp_path / "ws"))
    finding = next(f for f in lint(ws) if f.rule == RULE_DUPLICATE_BLOCK)
    pid = lint_autofix(ws, finding.finding_id, now=lint_tests.FIXED_NOW)
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    text = open(path, encoding="utf-8").read()
    head, sep, tail = text.partition(f"[{finding.block_id}]\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(head + sep + re.sub(r"(?m)^Statement: .*$", "Statement: It says something else now.", tail, count=1))
    done, message = _approve(ws, pid)
    assert not done and f"{finding.block_id} changed after" in message, message
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    done, message = _approve(ws, pid)
    assert done, message


def _lint_workspace(lint_tests: Any, ws: str) -> str:
    from mind_mem.init_workspace import init
    from mind_mem.mm_cli import config_set

    init(ws)
    twin = "\n[D-20260107-001]\nDate: 2026-01-07\nStatus: active\nScope: global\nStatement: The queue holds ten jobs.\n"
    twin += "Rationale: Measured.\nSupersedes: none\nTags: queue\nSources:\n- decisions/DECISIONS.md\n"
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(twin + twin.replace("D-20260107-001", "D-20260108-001").replace("2026-01-07", "2026-01-08"))
    config_set(os.path.join(ws, "mind-mem.json"), "v4.lint", {"enabled": True})
    config_set(os.path.join(ws, "mind-mem.json"), "governance_mode", "propose_apply")
    return ws


def test_a_slot_update_refuses_an_occupant_that_changed(tmp_path: Any) -> None:
    from mind_mem.closed_slots import stage_slot_update
    from mind_mem.init_workspace import init
    from mind_mem.mm_cli import config_set

    ws = str(tmp_path / "ws")
    init(ws)
    config = os.path.join(ws, "mind-mem.json")
    config_set(config, "closed_slots", {"version": 1, "namespaces": {"profile": {"version": 1, "slots": ["status"]}}})
    config_set(config, "governance_mode", "propose_apply")
    first = stage_slot_update(ws, "profile", "status", "active", rationale="the profile is active")
    done, message = _approve(ws, first["proposal_id"])
    assert done, message
    config_set(os.path.join(ws, "mind-mem.json"), "governance_mode", "propose_apply")
    state = os.path.join(ws, "memory", "intel-state.json")
    kept = open(state, encoding="utf-8").read()
    with open(state, "w", encoding="utf-8") as handle:
        handle.write(re.sub(r'"last_apply_ts": "[^"]*"', '"last_apply_ts": "2020-01-01T00:00:00Z"', kept))
    second = stage_slot_update(ws, "profile", "status", "inactive", rationale="the profile changed")
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace("Rationale: the profile is active", "Rationale: the profile is active until June"))
    done, message = _approve(ws, second["proposal_id"])
    assert not done and f"{first['new_block']} changed after" in message, message
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    done, message = _approve(ws, second["proposal_id"])
    assert done, message
