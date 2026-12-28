# Copyright 2026 STARGA, Inc.
"""A list in a field of a hand-written block: the validator takes a list of ids in ``Supersedes`` and names any other list."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import pytest

from mind_mem.apply_engine import apply_proposal, stage_supersede_decision
from mind_mem.approval_identity import approving_as, local_operator
from mind_mem.init_workspace import init
from mind_mem.mm_cli import config_set
from mind_mem.validate_py import Validator

FIELDS = {
    "Date": "2026-01-07",
    "Status": "active",
    "Scope": "global",
    "Statement": "The queue holds ten jobs.",
    "Rationale": "Measured.",
    "Supersedes": "none",
    "Tags": "queue",
    "Sources": "decisions/DECISIONS.md",
}
TASK = {"Date": "2026-01-07", "Title": "Count the queue", "Status": "todo", "Priority": "P1", "Project": "PRJ-queue", "Due": "none"}
TASK |= {"Owner": "user", "Context": "c", "Next": "n", "Dependencies": "none", "Sources": "s", "History": "h"}


def _block(bid: str, fields: dict[str, str], **changed: str | list[str]) -> str:
    rows = [f"\n[{bid}]"]
    for name, value in {**fields, **changed}.items():
        rows += [f"{name}:", *(f"- {item}" for item in value)] if isinstance(value, list) else [f"{name}: {value}"]
    return "\n".join(rows) + "\n"


@pytest.fixture
def ws(tmp_path: Path) -> str:
    root = str(tmp_path / "ws")
    init(root)
    config_set(os.path.join(root, "mind-mem.json"), "governance_mode", "propose_apply")
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_block("D-20260107-001", FIELDS, Status="superseded") + _block("D-20260107-002", FIELDS, Status="superseded"))
    return root


def _report(ws: str, folder: str, text: str) -> tuple[int, str]:
    path = os.path.join(ws, folder, f"{folder.upper()}.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = Validator(ws).run()
    return code, out.getvalue()


@pytest.mark.parametrize("supersedes", ["none", "D-20260107-001", ["D-20260107-001"], ["D-20260107-001", "D-20260107-002"]])
def test_supersedes_is_none_one_id_or_a_list_of_ids(ws: str, supersedes: str | list[str]) -> None:
    code, said = _report(ws, "decisions", _block("D-20260108-001", FIELDS, Supersedes=supersedes))
    assert code == 0, said
    assert "all Supersedes values valid (3)" in said


@pytest.mark.parametrize("supersedes", ["D-1", ["none"], ["D-20260107-001", "the old one"], ["D-20260107-001", "none"]])
def test_another_list_or_text_in_supersedes_is_a_finding(ws: str, supersedes: str | list[str]) -> None:
    code, said = _report(ws, "decisions", _block("D-20260108-001", FIELDS, Supersedes=supersedes))
    assert code != 0 and "invalid Supersedes in ['D-20260108-001']" in said, said


@pytest.mark.parametrize("field", ["Status", "Scope"])
def test_a_list_in_a_field_of_one_value_is_a_finding(ws: str, field: str) -> None:
    code, said = _report(ws, "decisions", _block("D-20260108-001", FIELDS, **{field: [FIELDS[field], "project:x"]}))
    assert code != 0 and f"invalid {field}" in said and "TOTAL" in said, said


@pytest.mark.parametrize("field", ["Status", "Priority", "Owner"])
def test_a_list_in_a_task_field_of_one_value_is_a_finding(ws: str, field: str) -> None:
    code, said = _report(ws, "tasks", _block("T-20260108-001", TASK, **{field: [TASK[field]]}))
    assert code != 0 and f"invalid {field}" in said and "TOTAL" in said, said


def test_a_list_of_tags_is_read(ws: str) -> None:
    code, said = _report(ws, "decisions", _block("D-20260108-001", FIELDS, Tags=["queue", "integrity"]))
    assert code == 0 and "V2.1: D-20260108-001 tagged" in said, said


def test_an_approval_goes_on_beside_a_block_with_a_list_of_ids(ws: str) -> None:
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_block("D-20260108-001", FIELDS, Supersedes=["D-20260107-001", "D-20260107-002"]))
    staged = stage_supersede_decision(ws, target="D-20260108-001", statement="The queue holds nine jobs.", rationale="counted again")
    with contextlib.redirect_stdout(io.StringIO()), approving_as(local_operator()):
        done, message = apply_proposal(ws, staged["ProposalId"])
    assert done, message
