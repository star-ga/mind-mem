# Copyright 2026 STARGA, Inc.
"""A governed apply runs after an erase: no reader of a status, and no reference check, refuses a tombstone.

An erase writes ``Status: tombstoned`` on each derived block, in any corpus. The validator did not know the word, so
``check_preconditions`` failed and every later governed apply stopped. The source that a tombstone still names in its
``DerivedFrom`` field is gone by design, so that name is not a reference that must resolve.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem.derivation_closure import TOMBSTONE_STATUS
from mind_mem.init_workspace import init

REPO = Path(__file__).resolve().parent.parent
SRC, DER, TSK = "D-20260101-001", "D-20260101-002", "T-20260101-003"
OTHER = "D-20260101-004"


def _dec(block_id: str, extra: str = "", status: str = "active") -> str:
    return (
        f"[{block_id}]\nDate: 2026-01-01\nStatus: {status}\nScope: global\nStatement: s {block_id}\nRationale: r\n"
        f"Supersedes: none\nTags: x\nSources:\n- a\n{extra}\n"
    )


def _task(block_id: str, extra: str = "", status: str = "todo") -> str:
    return (
        f"[{block_id}]\nDate: 2026-01-01\nTitle: t\nStatus: {status}\nPriority: P1\nProject: p\nDue: 2026-02-01\nOwner: user\n"
        f"Context: c\nNext: n\nDependencies: none\nSources:\n- a\nHistory:\n- 2026-01-01: created\nJustification: j\n{extra}\n"
    )


def _put(ws: str, decisions: str, tasks: str = "") -> None:
    Path(ws, "decisions/DECISIONS.md").write_text(decisions, encoding="utf-8")
    Path(ws, "tasks/TASKS.md").write_text(tasks, encoding="utf-8")


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _erase(block_id: str = SRC) -> None:
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    assert json.loads(delete_memory_item(block_id, "test"))["status"] == "deleted"


def _status(ws: str, block_id: str) -> object:
    from mind_mem.storage import get_block_store

    return (get_block_store(ws).get_by_id(block_id) or {}).get("Status")


def _failures(ws: str) -> list[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONUTF8": "1"}
    run = subprocess.run([sys.executable, "-m", "mind_mem.validate_py", ws], capture_output=True, text=True, encoding="utf-8", env=env)
    assert "TOTAL" in run.stdout, run.stderr[-400:]
    return [line.strip() for line in run.stdout.splitlines() if "FAIL" in line]


@pytest.mark.parametrize("named_by", ["nothing", "edge", "field"])
def test_the_preconditions_of_an_apply_hold_after_an_erase(ws: str, named_by: str) -> None:
    from mind_mem.apply_engine import check_preconditions
    from mind_mem.block_lineage import add_block_edge

    field = f"DerivedFrom: {SRC}\n" if named_by == "field" else ""
    _put(ws, _dec(SRC) + _dec(DER, field), _task(TSK, field))
    if named_by == "edge":
        add_block_edge(ws, DER, SRC, "derived_from")
        add_block_edge(ws, TSK, SRC, "derived_from")
    ok, report = check_preconditions(ws)
    assert ok, report
    _erase()
    expected = ("active", "todo") if named_by == "nothing" else (TOMBSTONE_STATUS, TOMBSTONE_STATUS)
    assert (_status(ws, SRC), _status(ws, DER), _status(ws, TSK)) == (None, *expected), "positive control"
    ok, report = check_preconditions(ws)
    assert ok, (report, _failures(ws))


def test_a_governed_apply_lands_after_an_erase(ws: str) -> None:
    """The whole door, not only its precondition: a staged proposal applies in a workspace that holds a tombstone."""
    from mind_mem.apply_engine import apply_proposal, compute_fingerprint
    from mind_mem.governance_gate import config_path_for
    from mind_mem.mm_cli import config_set

    config_set(config_path_for(ws), "governance_mode", "propose")
    _put(ws, _dec(SRC) + _dec(DER, f"DerivedFrom: {SRC}\n") + _dec(OTHER))
    _erase()
    op = {"op": "set_status", "file": "decisions/DECISIONS.md", "target": OTHER, "status": "superseded"}
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": OTHER, "Ops": [op]})
    text = (
        f"\n[P-20260101-001]\nProposalId: P-20260101-001\nType: edit\nTargetBlock: {OTHER}\nRisk: low\nStatus: staged\n"
        f"Evidence:\n- e\nRollback: undo journal\nFingerprint: {fingerprint}\nOps:\n- op: set_status\n"
        f"  file: decisions/DECISIONS.md\n  target: {OTHER}\n  status: superseded\n"
        "FilesTouched:\n- decisions/DECISIONS.md\nSources:\n- e\nProposedBy: test-proposer\n\n"
    )
    with open(Path(ws, "intelligence/proposed/DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write(text)
    ok, message = apply_proposal(ws, "P-20260101-001")
    assert ok, message
    assert (_status(ws, OTHER), _status(ws, DER)) == ("superseded", TOMBSTONE_STATUS)


@pytest.mark.parametrize("spelling", ["tombstoned", "Tombstoned"])
def test_the_validator_accepts_a_tombstone_in_each_corpus(ws: str, spelling: str) -> None:
    names = f"DerivedFrom: {SRC}\n"
    _put(ws, _dec(DER, names, spelling), _task(TSK, names, spelling))
    entity = f"[PRJ-gone]\nName: n\nStatus: {spelling}\nDerivedFrom: {SRC}\n\n"
    Path(ws, "entities/projects.md").write_text(entity, encoding="utf-8")
    assert _failures(ws) == []


def test_the_validator_still_refuses_an_unknown_status_and_a_live_dangling_reference(ws: str) -> None:
    dead = _dec(DER, f"DerivedFrom: {SRC}\n", "tombstoned")
    _put(ws, dead + _dec(OTHER, "", "tombstone"), _task(TSK, "", "gone"))
    assert _failures(ws) == [f"FAIL: Decisions: invalid Status values in ['{OTHER}']", f"FAIL: Tasks: invalid Status values in ['{TSK}']"]
    _put(ws, dead + _dec(OTHER, f"Note: see {SRC}\n"))  # the live block after the tombstone still names an id that is not there
    assert _failures(ws) == [f"FAIL: MISSING: {SRC} (referenced but not defined)"]


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="the legacy engine needs a POSIX bash")
def test_the_legacy_engine_agrees(ws: str) -> None:
    def run() -> list[str]:
        script = REPO / "src" / "mind_mem" / "validate.sh.pre-forwarder"
        subprocess.run(["bash", str(script), ws], capture_output=True, env={**os.environ, "MIND_MEM_VALIDATE_BASH": "1"})
        report = Path(ws, "maintenance", "validation-report.txt").read_text(encoding="utf-8")
        return [line.strip() for line in report.splitlines() if "FAIL" in line or SRC in line]

    dead = _dec(DER, f"DerivedFrom: {SRC}\n", "tombstoned").replace("Supersedes: none", f"Supersedes: {SRC}")
    _put(ws, dead + _dec(OTHER), _task(TSK, f"DerivedFrom: {SRC}\n", "tombstoned"))
    assert run() == []
    _put(ws, dead + _dec(OTHER, f"Note: see {SRC}\n"))
    assert run() == [f"FAIL: MISSING DECISION: {SRC} (referenced but not defined)"]


def test_the_scans_refuse_no_tombstone(ws: str) -> None:
    """Lint says the same about a derived block before and after the erase, and the intel scan finds nothing critical."""
    from mind_mem.lint import lint

    def named() -> list[tuple[str, str]]:
        return [(finding.rule, finding.block_id) for finding in lint(ws) if finding.block_id in (DER, TSK)]

    config = Path(ws, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**data, "v4": {**data.get("v4", {}), "lint": {"enabled": True}}}), encoding="utf-8")
    _put(ws, _dec(SRC) + _dec(DER, f"DerivedFrom: {SRC}\n") + _dec(OTHER), _task(TSK, f"DerivedFrom: {SRC}\n"))
    before = named()
    _erase()
    assert named() == before
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONUTF8": "1"}
    run = subprocess.run([sys.executable, "-m", "mind_mem.intel_scan", ws], capture_output=True, text=True, encoding="utf-8", env=env)
    total = next(line for line in run.stdout.splitlines() if "TOTAL" in line)
    assert re.search(r"\b0 critical\b", total), run.stdout[-800:]


def test_each_document_of_the_status_values_names_the_tombstone() -> None:
    templates = REPO / "src" / "mind_mem" / "templates"
    lines = {p.name: [x for x in p.read_text(encoding="utf-8").splitlines() if "Status values:" in x] for p in templates.glob("*.md")}
    named = {name: found for name, found in lines.items() if found}
    assert {"DECISIONS.md", "TASKS.md", "DRIFT.md", "CONTRADICTIONS.md"} <= set(named)
    assert all(TOMBSTONE_STATUS in line for found in named.values() for line in found), named
    assert f'"{TOMBSTONE_STATUS}"' in (REPO / "SPEC.md").read_text(encoding="utf-8")
    literals = (REPO / "src" / "mind_mem" / "_task_status_literals.sh").read_text(encoding="utf-8")
    assert f'TOMBSTONE_STATUS="{TOMBSTONE_STATUS}"' in literals, "run make regen-bash-literals"
