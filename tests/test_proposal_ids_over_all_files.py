# Copyright 2026 STARGA, Inc.
"""One row of proposal ids over every proposal file, and no decision about an id that two proposals have."""

from __future__ import annotations

import contextlib
import io
import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mind_mem import intel_scan
from mind_mem.apply_engine import apply_proposal, find_proposal, stage_supersede_decision
from mind_mem.approval_identity import approving_as, local_operator
from mind_mem.closed_slots import stage_slot_update
from mind_mem.importers import propose_import_release, run_import
from mind_mem.init_workspace import init
from mind_mem.lint import RULE_DUPLICATE_BLOCK, lint
from mind_mem.lint_autofix import lint_autofix
from mind_mem.mm_cli import config_set
from mind_mem.proposal_ids import next_proposal_id, staged_text

NOW = datetime(2026, 8, 27, 12, 0, 0, tzinfo=timezone.utc)
FOLDER = ("intelligence", "proposed")
EDITS = "EDITS_PROPOSED.md"
OTHER_FILES = ("DECISIONS_PROPOSED.md", "TASKS_PROPOSED.md")
SAME = "Status: active\nScope: global\nStatement: The queue holds ten jobs.\nRationale: Measured.\nSupersedes: none\nTags: queue\n"
SAME += "Sources:\n- decisions/DECISIONS.md\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    root = str(tmp_path / "ws")
    init(root)
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        for number in (7, 8):
            handle.write(f"\n[D-2026010{number}-001]\nDate: 2026-01-0{number}\n{SAME}")
    config = os.path.join(root, "mind-mem.json")
    config_set(config, "v4.lint", {"enabled": True})
    config_set(config, "governance_mode", "propose_apply")
    config_set(config, "closed_slots", {"version": 1, "namespaces": {"profile": {"version": 1, "slots": ["status"]}}})
    return root


def _by_lint(ws: str) -> str:
    finding = next(f for f in lint(ws) if f.rule == RULE_DUPLICATE_BLOCK)
    return lint_autofix(ws, finding.finding_id, now=NOW)


def _by_import(ws: str) -> str:
    result = run_import(ws, "mem0", str(Path(__file__).parent / "fixtures" / "importers" / "mem0_export.json"))
    return propose_import_release(ws, result.block_ids, system="mem0", batch=result.batch, now=NOW)


def _by_scan(ws: str) -> str:
    today = f"P-{datetime.now():%Y%m%d}-"
    _other(ws, OTHER_FILES[0], today + "041")
    found = [{"signal": "dead_decisions", "evidence": ["D-20260108-001"]}]  # the other proposal waits for D-20260107-001
    assert intel_scan.generate_proposals([], found, ws, {}, intel_scan.IntelReport()) == 1
    return today + staged_text(ws).rsplit(f"ProposalId: {today}", 1)[1][:3]


DOORS: dict[str, Callable[[str], str]] = {
    "lint": _by_lint,
    "import": _by_import,
    "slot": lambda ws: str(stage_slot_update(ws, "profile", "status", "on", rationale="the profile is on", now=NOW)["proposal_id"]),
    "correction": lambda ws: str(
        stage_supersede_decision(ws, target="D-20260107-001", statement="It holds nine.", rationale="counted again", now=NOW)["ProposalId"]
    ),
    "scan": _by_scan,
}


def _proposal(pid: str, target: str) -> str:
    return (
        f"\n[{pid}]\nProposalId: {pid}\nType: edit\nTargetBlock: {target}\nRisk: low\nEvidence:\n- of an earlier release\n"
        f"Rollback: restore_snapshot\nOps:\n- op: set_status\n  file: decisions/DECISIONS.md\n  target: {target}\n  status: revoked\n"
        "Fingerprint: v2-00000000000000000000000000000000\nStatus: staged\nFilesTouched:\n- decisions/DECISIONS.md\n"
    )


def _other(ws: str, name: str, pid: str) -> None:
    with open(os.path.join(ws, *FOLDER, name), "a", encoding="utf-8") as handle:
        handle.write(_proposal(pid, "D-20260107-001"))


@pytest.mark.parametrize("door", sorted(DOORS))
@pytest.mark.parametrize("name", OTHER_FILES)
def test_each_staging_door_counts_the_ids_of_every_proposal_file(ws: str, door: str, name: str) -> None:
    _other(ws, name, "P-20260827-041")
    pid = DOORS[door](ws)
    assert pid.endswith("-042"), pid
    source = find_proposal(ws, pid)[1]
    assert source is not None and os.path.basename(source) == EDITS


def test_an_id_that_a_text_only_mentions_does_not_count() -> None:
    text = "[P-20260827-002]\nProposalId: P-20260827-002\nEvidence:\n- see P-20260827-999\nOps:\n    [P-20260827-998]\n"
    assert next_proposal_id(text, "20260827") == "P-20260827-003"
    assert next_proposal_id(text, "20260828") == "P-20260828-001"
    with pytest.raises(OverflowError, match="exhausted"):
        next_proposal_id("[P-20260827-999]\n", "20260827", OverflowError)


def _files(ws: str) -> dict[str, bytes]:
    folders = ("decisions", "intelligence", "memory")
    return {str(p): p.read_bytes() for f in folders for p in sorted(Path(ws, f).rglob("*")) if p.is_file() and p.suffix == ".md"}


def test_no_decision_about_an_id_that_two_proposals_have(ws: str) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.governance import approve_apply, reject_proposal

    pid = DOORS["lint"](ws)
    _other(ws, OTHER_FILES[0], pid)
    before = _files(ws)
    names = [f"intelligence/proposed/{name}" for name in (OTHER_FILES[0], EDITS)]
    said = []
    for dry_run in (True, False):
        with contextlib.redirect_stdout(io.StringIO()), approving_as(local_operator()):
            done, message = apply_proposal(ws, pid, dry_run=dry_run)
        assert not done
        said.append(message)
    with use_workspace(ws):
        said.append(json.loads(approve_apply(pid, dry_run=False))["message"])
        said.append(json.dumps(json.loads(reject_proposal(pid, "the repair is not wanted now"))))
    for message in said:
        assert pid in message and all(name in message for name in names), message
        assert ws not in message
    assert _files(ws) == before


def test_an_approval_goes_on_when_one_of_the_two_has_another_id(ws: str) -> None:
    pid = DOORS["lint"](ws)
    _other(ws, OTHER_FILES[1], pid[:-3] + "777")
    with contextlib.redirect_stdout(io.StringIO()), approving_as(local_operator()):
        done, message = apply_proposal(ws, pid)
    assert done, message
