# Copyright 2026 STARGA, Inc.
"""Who may not approve a proposal may not roll it back: one rule, one function, at every door.

The apply is approved by a named reviewer. Then each door asks for the
rollback with no name, and as the one that proposed it: both are refused and
nothing changes. The reviewer, and the operator at the command line, roll it
back. The undo of an apply that failed or died has no caller and asks nobody.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from test_apply_rollback_rows import _stage, folders  # noqa: F401  (a fixture)
from test_undo_journal_crash_points import CHILD, _env

from mind_mem import approval_identity
from mind_mem.apply_engine import apply_proposal, find_proposal, rollback, rollback_outcome
from mind_mem.approval_identity import approving_as, transport_call
from mind_mem.audit_context import bind_current_agent
from mind_mem.storage import get_block_store

OLD, PROPOSER, REVIEWER = "D-20261201-001", "alice", "bob"
REASON = "the decision was withdrawn"
MARKDOWN = pytest.mark.parametrize("folders", ["markdown"], indirect=True)
Door = Callable[[str, str], tuple[bool, str]]


def _mcp(_ws: str, receipt: str) -> tuple[bool, str]:
    from mind_mem.mcp.tools.governance import rollback_proposal

    raw = rollback_proposal(receipt, REASON)
    return bool(json.loads(raw).get("success")), raw


def _dispatcher(_ws: str, receipt: str) -> tuple[bool, str]:
    from mind_mem.mcp.tools.public import staged_change

    raw = staged_change("rollback", receipt_ts=receipt, rationale=REASON)
    return bool(json.loads(raw).get("success")), raw


def _grpc(_ws: str, receipt: str) -> tuple[bool, str]:
    from mind_mem.api.grpc_server import GovernanceRequest, handle_governance

    reply = handle_governance(GovernanceRequest(operation="rollback", args={"receipt_ts": receipt, "reason": REASON}))
    return bool(reply.ok), f"{reply.payload}{reply.error}"


def _library(ws: str, receipt: str) -> tuple[bool, str]:
    with transport_call(), contextlib.redirect_stdout(io.StringIO()) as out:
        done = rollback(ws, receipt, reason=REASON)
    return done, out.getvalue()


DOORS: dict[str, Door] = {"mcp": _mcp, "dispatcher": _dispatcher, "grpc": _grpc, "library": _library}


@pytest.fixture
def applied(folders: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str, str]:  # noqa: F811
    ws = str(folders[0])
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with bind_current_agent(PROPOSER):
        pid, new_id = _stage(ws, OLD, "alpha")
    assert find_proposal(ws, pid)[0]["ProposedBy"] == PROPOSER, "positive control"
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(ws, pid, approver=REVIEWER)
    assert ok, message
    return ws, os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip())), new_id


def _active(ws: str, new_id: str) -> bool:
    return (get_block_store(ws).get_by_id(new_id) or {}).get("Status") == "active"


@MARKDOWN
@pytest.mark.parametrize(("who", "words"), [("", "Unnamed approver refused"), (PROPOSER, "Self-approval refused")])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_caller_that_may_not_approve_may_not_roll_back(applied: tuple[str, str, str], door: str, who: str, words: str) -> None:
    ws, receipt, new_id = applied
    with bind_current_agent(who) if who else contextlib.nullcontext():
        done, said = DOORS[door](ws, receipt)
    assert _active(ws, new_id), "the refused rollback withdrew the decision"
    assert not done and words in said, said


@MARKDOWN
@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_reviewer_rolls_back_at_each_door(applied: tuple[str, str, str], door: str) -> None:
    ws, receipt, new_id = applied
    with bind_current_agent(REVIEWER):
        done, said = DOORS[door](ws, receipt)
    assert done and not _active(ws, new_id), said


@MARKDOWN
def test_the_reply_is_the_one_of_a_refused_approval_and_says_no_on_every_transport(applied: tuple[str, str, str]) -> None:
    _ws, receipt, _new_id = applied
    reply = json.loads(_mcp("", receipt)[1])
    assert (reply["success"], reply["status"], reply["error"]) == (False, "rollback_failed", "rollback_refused")
    assert "Unnamed approver refused" in reply["message"]


@MARKDOWN
def test_the_rest_door_refuses_the_credential_that_proposed(folders: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app
    from mind_mem.approval_identity import ADMIN_PRINCIPAL

    ws, token = str(folders[0]), "fixture-rollback-admin"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", token)
    for proposer, expected in ((ADMIN_PRINCIPAL, False), (PROPOSER, True)):
        monkeypatch.setattr("mind_mem.apply_engine.check_no_touch_window", lambda _ws: (True, "test: no pause"))
        with bind_current_agent(proposer):
            pid, new_id = _stage(ws, OLD if not expected else "D-20261201-002", "alpha" if not expected else "bravo")
        with contextlib.redirect_stdout(io.StringIO()):
            ok, message = apply_proposal(ws, pid, approver=REVIEWER)
        assert ok, message
        receipt = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))
        with TestClient(create_app(ws), raise_server_exceptions=False) as client:
            headers = {"Authorization": f"Bearer {token}"}
            reply = client.post("/v1/rollback_proposal", headers=headers, json={"receipt_ts": receipt, "reason": REASON}).json()
        assert reply.get("success") is expected, reply
        assert _active(ws, new_id) is not expected


@MARKDOWN
def test_the_command_line_of_the_operator_rolls_back_what_it_may_approve(applied: tuple[str, str, str]) -> None:
    """Also a proposal with no stamp: that one takes the operator door at its approval, and here."""
    ws, receipt, new_id = applied
    source = find_proposal(ws, _proposal_of(ws, receipt))[1]
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    with open(source, "w", encoding="utf-8") as handle:
        handle.write(text.replace(f"ProposedBy: {PROPOSER}\n", ""))
    with bind_current_agent(REVIEWER):
        done, said = _mcp(ws, receipt)
    assert not done and "Unstamped proposal refused" in said and _active(ws, new_id)
    command = [sys.executable, "-m", "mind_mem.apply_engine", "--rollback", receipt]
    run = subprocess.run(command, cwd=ws, env=_env(), capture_output=True, encoding="utf-8", timeout=120)
    assert not _active(ws, new_id), run.stdout[-1500:] + run.stderr[-1500:]


def _proposal_of(ws: str, receipt: str) -> str:
    from mind_mem.apply_engine import _proposal_id_from_receipt

    return str(_proposal_id_from_receipt(os.path.join(ws, "intelligence", "applied", receipt, "APPLY_RECEIPT.md")))


@MARKDOWN
def test_the_rollback_asks_the_function_of_the_approval(applied: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_engine

    ws, receipt, new_id = applied
    asked: list[tuple[Any, str]] = []

    def refuse(record: Any, approver: str, proposal_id: Any = None, **_kw: Any) -> str:
        asked.append((record.get("ProposedBy"), approver))
        return "planted refusal"

    monkeypatch.setattr(apply_engine, "approval_refusal", refuse)
    with bind_current_agent(REVIEWER), contextlib.redirect_stdout(io.StringIO()):
        done, refused = rollback_outcome(ws, receipt, reason=REASON)
    assert not done and "planted refusal" in str(refused) and _active(ws, new_id)
    assert asked == [(PROPOSER, REVIEWER)]


@MARKDOWN
@pytest.mark.parametrize("mode", ["failed", "killed"])
def test_the_undo_of_a_failed_or_a_killed_apply_asks_nobody(folders: Any, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:  # noqa: F811
    from mind_mem.apply_settle import settle_at_start

    ws = str(folders[0])
    pid, new_id = _stage(ws, OLD, "alpha")
    point, kind = ("undo_plan", "undo") if mode == "failed" else ("between_ops", "apply")
    child = subprocess.run([sys.executable, CHILD, ws, point, pid, kind], env=_env(), capture_output=True, encoding="utf-8", timeout=120)
    assert child.returncode == 17, child.stderr[-1500:]
    assert _active(ws, new_id), "positive control"

    def nobody(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("an automatic undo asked who calls")

    monkeypatch.setattr(approval_identity, "approval_refusal", nobody)
    with transport_call(), approving_as(""):
        settle_at_start(ws)
    assert get_block_store(ws).get_by_id(new_id) is None
