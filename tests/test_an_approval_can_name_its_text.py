# Copyright 2026 STARGA, Inc.
"""Each door that approves a staged proposal takes the digest of the proposal, and refuses another text.

The reviewer reads the proposal and its digest in ``mm review --show``. Then
another writer replaces the op and its fingerprint. An approval with the digest
is refused at each door and nothing changes. An approval by id alone lands the
text that is in the file: that is the control, and SECURITY.md says so.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from test_apply_rollback_rows import folders  # noqa: F401  (a fixture)
from test_proposal_fingerprint_and_shown_digest import CORPUS, PID, TARGET, UPDATE, _swap
from test_undo_journal_crash_points import _env
from test_undo_journal_rules import _stage_ops

from mind_mem import apply_engine
from mind_mem.apply_engine import find_proposal
from mind_mem.audit_context import bind_current_agent
from mind_mem.proposal_fingerprint import proposal_digest
from mind_mem.storage import get_block_store

REVIEWER, TOKEN = "bob", "fixture-approval-admin-token-000000000000"
Door = Callable[[str, dict[str, Any]], str]


def _mcp(_ws: str, more: dict[str, Any]) -> str:
    from mind_mem.mcp.tools.governance import approve_apply

    with bind_current_agent(REVIEWER):
        return str(approve_apply(PID, **{"dry_run": False, **more}))


def _dispatcher(_ws: str, more: dict[str, Any]) -> str:
    from mind_mem.mcp.tools.public import staged_change

    with bind_current_agent(REVIEWER):
        return str(staged_change("approve", proposal_id=PID, **{"dry_run": False, **more}))


def _grpc(_ws: str, more: dict[str, Any]) -> str:
    from mind_mem.api.grpc_server import GovernanceRequest, handle_governance

    with bind_current_agent(REVIEWER):
        reply = handle_governance(GovernanceRequest(operation="approve", args={"proposal_id": PID, "dry_run": False, **more}))
    return f"{reply.payload}{reply.error}"


def _rest(ws: str, more: dict[str, Any]) -> str:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    with TestClient(create_app(ws), raise_server_exceptions=False) as client:
        body = {"proposal_id": PID, "dry_run": False, **more}
        return str(client.post("/v1/approve_apply", headers={"Authorization": f"Bearer {TOKEN}"}, json=body).text)


def _command(ws: str, more: dict[str, Any]) -> str:
    flags = ["--digest", str(more["proposal_digest"])] if "proposal_digest" in more else []
    flags += ["--dry-run"] if more.get("dry_run") else []
    run = subprocess.run(
        [sys.executable, "-m", "mind_mem.apply_engine", PID, ws, *flags], env=_env(), capture_output=True, encoding="utf-8", timeout=120
    )
    return f"{run.stdout}{run.stderr} exit={run.returncode}"


DOORS: dict[str, Door] = {"mcp": _mcp, "dispatcher": _dispatcher, "grpc": _grpc, "rest": _rest, "command": _command}
EACH_DOOR = pytest.mark.parametrize("door", sorted(DOORS))


@pytest.fixture
def staged(folders: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:  # noqa: F811
    ws = str(folders[0])
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", TOKEN)
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "test: no pause"))
    _stage_ops(ws, PID, [UPDATE])
    return ws, proposal_digest(find_proposal(ws, PID)[0])


pytestmark = pytest.mark.parametrize("folders", ["markdown"], indirect=True)


def _state(ws: str) -> tuple[bytes, str, list[str]]:
    applied = os.path.join(ws, "intelligence", "applied")
    with open(os.path.join(ws, CORPUS), "rb") as handle:
        return handle.read(), find_proposal(ws, PID)[0]["Status"], sorted(os.listdir(applied)) if os.path.isdir(applied) else []


@EACH_DOOR
def test_an_approval_of_another_text_is_refused_and_nothing_changes(staged: tuple[str, str], door: str) -> None:
    ws, digest = staged
    _swap(ws)
    before = _state(ws)
    said = DOORS[door](ws, {"proposal_digest": digest})
    assert _state(ws) == before and before[1] == "staged", said
    assert "not the one that was shown" in said


@EACH_DOOR
def test_a_dry_run_says_no_to_another_text_too(staged: tuple[str, str], door: str) -> None:
    ws, digest = staged
    _swap(ws)
    assert "not the one that was shown" in DOORS[door](ws, {"proposal_digest": digest, "dry_run": True})


@EACH_DOOR
@pytest.mark.parametrize("digest", ["", "nonsense", "0" * 31, "G" * 32])
def test_a_digest_that_is_none_is_never_read_as_no_digest(staged: tuple[str, str], door: str, digest: str) -> None:
    ws, _digest = staged
    before = _state(ws)
    said = DOORS[door](ws, {"proposal_digest": digest})
    assert _state(ws) == before, said


@EACH_DOOR
def test_an_approval_of_the_text_that_was_shown_lands_it(staged: tuple[str, str], door: str) -> None:
    ws, digest = staged
    said = DOORS[door](ws, {"proposal_digest": digest})
    assert _state(ws)[1] == "applied", said
    assert get_block_store(ws).get_by_id(TARGET)["Tags"] == "blue"


@EACH_DOOR
def test_an_approval_by_id_alone_lands_what_the_file_holds(staged: tuple[str, str], door: str) -> None:
    ws, _digest = staged
    _swap(ws)
    said = DOORS[door](ws, {})
    assert get_block_store(ws).get_by_id(TARGET)["Statement"] == "Another text.", said


def test_the_review_prints_the_digest_that_the_doors_take(staged: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import mm_cli

    ws, digest = staged
    capsys.readouterr()
    assert mm_cli.main(["review", "--show", PID]) == 0
    assert f"Digest: {digest} " in capsys.readouterr().out
    assert json.loads(_mcp(ws, {"proposal_digest": digest}))["status"] == "applied"
