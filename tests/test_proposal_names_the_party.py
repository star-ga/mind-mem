# Copyright 2026 STARGA, Inc.
"""A staged proposal names the credentials behind its proposer, so every server applies the key rule without the key store."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem import apply_engine
from mind_mem.api.api_keys import APIKeyStore
from mind_mem.apply_engine import find_proposal
from mind_mem.approval_identity import GRAPH_PROPOSER_KEY, PROPOSER_FIELD, approval_refusal, stamp_graph_proposer
from mind_mem.audit_context import bind_current_agent
from mind_mem.block_parser import parse_file
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.proposal_sink import stage_proposal_block, stamped_block, stamped_signal_block, write_proposal_status
from mind_mem.spec_binding import SpecBindingManager

ADMIN = "mind-mem-admin"
STORE = "MIND_MEM_API_KEY_DB"
TARGET = "D-20261212-201"
BLOCK = "[P-20261212-001]\nProposalId: P-20261212-001\nType: edit\nStatus: staged\n"


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The key store of the staging server: bob and carol hold keys of the admin token, dora one of the operator."""
    path = str(tmp_path / "keys.db")
    monkeypatch.setenv(STORE, path)
    store = APIKeyStore(path)
    store.create("bob", ["admin"], issued_by=ADMIN)
    store.create("carol", ["admin"], issued_by=ADMIN)
    store.create("dora", ["admin"])
    return path


def _file_record(tmp_path: Path) -> dict[str, Any]:
    path = str(tmp_path / "EDITS_PROPOSED.md")
    stage_proposal_block(path, BLOCK)
    write_proposal_status(path, "P-20261212-001", "staged", [("Note", "a later change")])
    return dict(parse_file(path)[0])


STAGED: dict[str, tuple[str, Callable[[Path], dict[str, Any]]]] = {
    "file": (PROPOSER_FIELD, _file_record),
    "signal": (PROPOSER_FIELD, lambda _path: stamped_signal_block({"_id": "SIG-1"})),
    "graph": (GRAPH_PROPOSER_KEY, lambda _path: json.loads(json.dumps(stamp_graph_proposer({})))),
}


@pytest.mark.parametrize("kind", STAGED)
def test_the_rule_holds_on_a_server_without_the_key_store(db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    field, stage = STAGED[kind]
    with bind_current_agent("bob"):
        record = stage(tmp_path)
    monkeypatch.delenv(STORE)
    refusal = approval_refusal(record, ADMIN, "P-1", field=field)
    assert refusal is not None and "Same-party approval refused" in refusal
    assert approval_refusal(record, "admin", "P-1", field=field) is not None, "the older name of the same token"
    assert approval_refusal(record, "erin", "P-1", field=field) is None, "control: another party approves"


def test_a_key_that_was_issued_later_or_revoked_does_not_change_the_party(db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with bind_current_agent("bob"):
        record = _file_record(tmp_path)
    Path(db).unlink()  # another store, or none: the proposal still says whose it is
    assert approval_refusal(record, ADMIN, "P-1") is not None
    APIKeyStore(db).create("frank", ["admin"], issued_by=ADMIN)
    assert approval_refusal(record, "frank", "P-1") is not None, "the store adds the party of the approver"


@pytest.mark.parametrize("who", ["dora", ADMIN, "alice"])
def test_a_proposer_with_no_issuer_has_no_party_field(db: str, tmp_path: Path, who: str) -> None:
    with bind_current_agent(who):
        assert "ProposerParty" not in _file_record(tmp_path)
        assert stamp_graph_proposer({"proposer_party": "[]"}) == {"proposer": who}


def test_a_party_that_the_caller_wrote_is_dropped(db: str) -> None:
    with bind_current_agent("bob"):
        text = stamped_block(BLOCK.replace("Type:", "ProposerParty: []\nType:"))
        assert text.count("ProposerParty:") == 1 and f'ProposerParty: ["{ADMIN}"]' in text
        assert stamped_signal_block({"ProposerParty": "[]"})["ProposerParty"] == f'["{ADMIN}"]'
        assert stamp_graph_proposer({"proposer_party": "[]"})["proposer_party"] == f'["{ADMIN}"]'
    with bind_current_agent("dora"):
        assert "ProposerParty" not in stamped_block(BLOCK.replace("Type:", "ProposerParty: []\nType:"))


@pytest.mark.parametrize("value", ["", "x", "{}", "[1]", ["mind-mem-admin"], []])
def test_a_party_that_can_not_be_read_refuses(value: Any) -> None:
    assert approval_refusal({PROPOSER_FIELD: "bob", "ProposerParty": value}, "erin", "P-1") is not None


def test_a_second_party_value_refuses(tmp_path: Path) -> None:
    path = tmp_path / "EDITS_PROPOSED.md"
    path.write_text(f'{BLOCK}ProposedBy: bob\nProposerParty: ["{ADMIN}"]\nProposerParty: []\n', encoding="utf-8")
    refusal = approval_refusal(parse_file(str(path))[0], "erin", "P-1")
    assert refusal is not None and "Restamped" in refusal


def test_a_party_that_changed_between_two_reads_refuses() -> None:
    from mind_mem.approval_identity import stamp_recheck_refusal

    first = {PROPOSER_FIELD: "bob", "ProposerParty": f'["{ADMIN}"]'}
    assert stamp_recheck_refusal(first, dict(first), "erin", "P-1") is None, "control"
    assert stamp_recheck_refusal(first, {PROPOSER_FIELD: "bob"}, "erin", "P-1") is not None


def test_a_status_change_does_not_write_the_party(db: str, tmp_path: Path) -> None:
    path = str(tmp_path / "EDITS_PROPOSED.md")
    with bind_current_agent("bob"):
        stage_proposal_block(path, BLOCK)
    with pytest.raises(ValueError, match="annotation"):
        write_proposal_status(path, "P-20261212-001", "deferred", [("ProposerParty", "[]")])


def test_nothing_is_staged_when_the_key_store_can_not_be_read(db: str, tmp_path: Path) -> None:
    Path(db).write_bytes(b"this is not a database file, only some text" * 40)
    path = tmp_path / "EDITS_PROPOSED.md"
    with bind_current_agent("bob"), pytest.raises(ValueError, match="key store"):
        stage_proposal_block(str(path), BLOCK)
    assert not path.exists()


def test_a_restricted_reader_of_a_graph_proposal_does_not_see_the_party() -> None:
    from types import SimpleNamespace

    from mind_mem.mcp.tools.graph import _proposal_dict

    meta = {"proposer": "bob", "proposer_party": f'["{ADMIN}"]', "note": "kept"}
    proposal = SimpleNamespace(as_dict=lambda: {"metadata": dict(meta)}, metadata=meta)
    assert _proposal_dict(SimpleNamespace(whole=False, principal="erin"), proposal)["metadata"] == {"note": "kept"}
    assert _proposal_dict(SimpleNamespace(whole=True, principal="erin"), proposal)["metadata"] == meta


def test_a_self_edit_names_the_party(db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.v4 import self_editing

    monkeypatch.setattr(self_editing, "require_enabled", lambda *a, **k: None)
    with bind_current_agent("bob"):
        edit_id = self_editing.propose_edit(str(tmp_path), "D-20261212-201", "new", "reason")
    monkeypatch.delenv(STORE)
    with pytest.raises(PermissionError, match="Same-party"):
        self_editing.approve_edit(str(tmp_path), edit_id, approver=ADMIN)
    edit = self_editing.approve_edit(str(tmp_path), edit_id, approver="erin")
    assert edit is not None and edit.status == "applied"


# -- two servers of one workspace: REST stages, MCP HTTP approves ------------


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    path = str(tmp_path / "ws")
    init(path)
    cfg = Path(path) / "mind-mem.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text(encoding="utf-8")), "governance_mode": "propose"}), encoding="utf-8")
    SpecBindingManager(str(cfg)).rebind(str(cfg))
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n")
        handle.write("Rationale: chosen in review\nTags: build\n")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    with use_workspace(path):
        yield path
    evict_gate(path)


def test_two_servers_of_one_workspace_apply_one_rule(db: str, ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.approval_identity import transport_call
    from mind_mem.mcp.tools import governance

    def _approve(who: str) -> dict[str, Any]:
        with bind_current_agent(who), transport_call():
            return dict(json.loads(governance.approve_apply.__wrapped__(pid, dry_run=False)))

    change = {"statement": "the build uses tool B", "rationale": "tool B replaced tool A in review", "supersedes": TARGET}
    with bind_current_agent("bob"), transport_call():
        pid = json.loads(governance.propose_update.__wrapped__(block_type="decision", **change))["proposal_id"]
    monkeypatch.delenv(STORE)  # the second server does not know the key store
    refused = _approve(ADMIN)
    assert refused["status"] == "failed" and "Same-party approval refused" in refused["message"]
    assert (find_proposal(ws, pid)[0] or {})["Status"] == "staged"
    assert _approve("erin")["status"] == "applied", "control: another party approves it"
