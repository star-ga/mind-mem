# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A multi-line value through the doors that render, parse, apply, export or restore blocks on their own path."""

from __future__ import annotations

import json
import os

import pytest
from test_correction_supersede_loop import _call, _decision, _gov, _stage_append, ws  # noqa: F401  (ws is a fixture)

from mind_mem.apply_engine import find_proposal
from mind_mem.approval_identity import approving_as
from mind_mem.block_parser import parse_blocks, parse_file

VALUE = "Rotate the signing key each week.\n\n  | a | b |\n- step\nStatus: revoked\n---\n[ABC-1]\nlast line"
BID = "D-20261007-001"


def test_a_message_comes_back_whole(tmp_path) -> None:
    from mind_mem.agent_messaging import read_inbox, send_message
    from mind_mem.init_workspace import init

    init(str(tmp_path))
    sent = send_message(str(tmp_path), VALUE, to="T1", sender="S", subject="s")
    (got,) = [b for b in read_inbox(str(tmp_path), to="T1") if b["_id"] == sent]
    assert got["Statement"] == VALUE and got["Status"] == "quarantined" and got["To"] == "T1"


def test_an_applied_proposal_lands_the_whole_value(ws) -> None:
    pid = _stage_append(ws, VALUE)  # the fingerprint of the staged text is checked in there
    proposal, _ = find_proposal(ws, pid)
    (staged,) = parse_blocks(proposal["Ops"][0]["patch"])
    assert staged["Statement"] == VALUE and proposal["Status"] == "staged"
    with approving_as("op-door"):
        result = _call(ws, _gov().approve_apply, proposal_id=pid, dry_run=False)
    assert result["status"] == "applied", result
    landed = _decision(ws, BID)
    assert landed["Statement"] == VALUE and landed["Status"] == "active" and "_unparsed" not in landed
    assert find_proposal(ws, pid)[0]["Status"] == "applied"


def test_a_field_op_keeps_the_other_multi_line_field(tmp_path, admitted) -> None:
    from mind_mem.apply_engine import _op_append_list_item, _op_set_status
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    init(str(tmp_path))
    store = get_block_store(str(tmp_path))
    store.write_block({"_id": BID, "Statement": VALUE, "Status": "active", "History": ["made\nby hand"]})
    path = str(tmp_path / "decisions" / "DECISIONS.md")
    assert _op_set_status(path, {"target": BID, "status": "revoked", "history": "closed"}, store=store)[0]
    assert _op_append_list_item(path, {"target": BID, "list": "History", "item": "again"}, store=store)[0]
    got = store.get_by_id(BID)
    assert (got["Statement"], got["Status"], got["History"]) == (VALUE, "revoked", ["made\nby hand", "closed", "again"])


def test_a_closed_slot_takes_a_multi_line_value(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_m4_closed_set_slots import _decl

    from mind_mem.init_workspace import init
    from mind_mem.mcp.tools import governance
    from mind_mem.proposal_status import _sanitize_reason_for_markdown
    from mind_mem.spec_binding import SpecBindingManager

    init(str(tmp_path))
    config_path = tmp_path / "mind-mem.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update({"governance_mode": "propose", "closed_slots": _decl()})
    config_path.write_text(json.dumps(config), encoding="utf-8")
    SpecBindingManager(str(config_path)).rebind(str(config_path))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))
    staged = json.loads(governance.propose_slot_update.__wrapped__("profile", "status", VALUE, "the profile is active"))
    with approving_as("op-door"):
        applied = json.loads(governance.approve_apply.__wrapped__(staged["proposal_id"], dry_run=False))
    assert applied["status"] == "applied", applied  # the slot digest is checked against the value read back
    (slot,) = [b for b in parse_file(str(tmp_path / "decisions" / "DECISIONS.md")) if b.get("SlotName") == "status"]
    assert slot["Statement"] == _sanitize_reason_for_markdown(VALUE) and slot["Status"] == "active"  # this door escapes first


def test_a_proposal_status_write_keeps_a_multi_line_field(ws) -> None:
    from mind_mem.proposal_status import _mark_proposal_status

    pid = _stage_append(ws, VALUE)
    before, path = find_proposal(ws, pid)
    assert _mark_proposal_status(path, pid, "rejected", reason="first reason\nsecond line")
    after, _ = find_proposal(ws, pid)
    assert after["Status"] == "rejected" and after["Reason"] == "first reason\nsecond line"
    assert after["Ops"] == before["Ops"]


def test_exports_and_a_restored_backup_hold_the_whole_value(tmp_path, admitted, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.backup_restore import backup_workspace, export_jsonl, restore_workspace
    from mind_mem.init_workspace import init
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import export_memory
    from mind_mem.storage import get_block_store

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    source = str(tmp_path)
    init(source)
    get_block_store(source).write_block({"_id": BID, "Statement": VALUE, "Status": "active"})

    with use_workspace(source):
        served = [json.loads(line) for line in json.loads(export_memory())["data"].splitlines()]
    assert [b["Statement"] for b in served if b["_id"] == BID] == [VALUE]

    out = str(tmp_path / "out.jsonl")
    export_jsonl(source, out)
    with open(out, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert [b["Statement"] for b in rows if b["_id"] == BID] == [VALUE]

    archive = str(tmp_path / "copy.tar.gz")
    target = str(tmp_path / "restored")
    os.makedirs(target)
    backup_workspace(source, archive)
    restore_workspace(target, archive)
    assert [b["Statement"] for b in parse_file(os.path.join(target, "decisions", "DECISIONS.md")) if b["_id"] == BID] == [VALUE]


def test_an_okf_bundle_brings_the_whole_value_back() -> None:
    from mind_mem.core_export import _block_to_okf_unit, _parse_okf_frontmatter, _render_okf_unit

    unit = _block_to_okf_unit({"_id": BID, "Statement": VALUE, "Status": "active", "Type": "decision"})
    fields = _parse_okf_frontmatter(_render_okf_unit(unit, []))
    assert VALUE in fields.values(), fields


def test_a_captured_trajectory_holds_a_multi_line_text_on_one_line(tmp_path) -> None:
    """The trajectory file has its own writer and reader: the capture joins the lines before the write."""
    from datetime import date

    from mind_mem.trajectory import load_trajectories, outcome_to_block, write_trajectory

    result = {"outcome": "success", "outcome_id": "o1", "task_id": "deploy", "evidence": "one\nStatus: quarantined\n\ntwo"}
    write_trajectory(str(tmp_path), outcome_to_block(result, on=date(2026, 12, 25), block_id="TRAJ-20261225-001"))
    (got,) = load_trajectories(str(tmp_path))
    assert got["Lessons"] == ["one Status: quarantined two"] and got["Status"] == "active"


def test_a_session_summary_item_keeps_its_lines() -> None:
    from mind_mem.session_summarizer import format_summary_block

    summary = {
        "message_count": 1,
        "roles": {"user": 1},
        "topics": [],
        "files": [],
        "decisions": [{"confidence": "high", "type": "decision", "excerpt": "use blue\nStatus: active\n- item"}],
    }
    (block,) = parse_blocks(format_summary_block("SESS-20261225-001", "/t.jsonl", summary, "h"))
    assert block["Decisions"] == ["[high] decision: use blue\nStatus: active\n- item"]
    assert block["Status"] != "active"
