"""A proposer stamp never holds a line separator or a control character.

A reader that splits a stored stamp on a character the writer did not see
reads a shorter identity than the one written: a principal ``al<CR>ice``
read back as ``al`` is a second person to the approval rule, and approves
its own proposal. So every stamp writer (the proposal sink, relation
signals, graph edges, entity merges, self edits) refuses a principal that
holds any line separator a reader honours (CR, LF, CRLF, VT, FF, FS, GS,
RS, NEL, LS, PS) or any other control character, and writes nothing. The
sink reads its output back the way the file reader does (universal
newlines). An approver, or a stored stamp, that holds such a character is
refused at every door: ``apply_proposal``, the MCP tool and REST.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem import apply_engine, approval_identity
from mind_mem.approval_identity import approval_refusal, graph_approval_refusal, stamp_graph_proposer
from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.proposal_sink import _check_read_back, stage_proposal_block, stamped_block, stamped_signal_block

SEPARATORS = {
    "CR": "\r",
    "LF": "\n",
    "CRLF": "\r\n",
    "VT": "\x0b",
    "FF": "\x0c",
    "FS": "\x1c",
    "GS": "\x1d",
    "RS": "\x1e",
    "NEL": "\x85",
    "LS": " ",
    "PS": " ",
}
CONTROLS = {"TAB": "\t", "NUL": "\x00", "ESC": "\x1b", "DEL": "\x7f", "CSI": "\x9b"}
REFUSED = {**SEPARATORS, **CONTROLS}
IDS = list(REFUSED)
TARGET = "D-20261212-201"
PID = "P-20261212-901"
BLOCK = f"[{PID}]\nProposalId: {PID}\nType: edit\nTargetBlock: {TARGET}\nStatus: staged\n"
REFUSAL = "line separator or a control character"


def _principal(char: str) -> str:
    return f"al{char}ice"


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
@pytest.mark.parametrize("where", ["inner", "leading", "trailing"])
def test_checked_stamp_refuses_the_character_anywhere(char: str, where: str) -> None:
    value = {"inner": f"al{char}ice", "leading": f"{char}alice", "trailing": f"alice{char}"}[where]
    with pytest.raises(ValueError, match=REFUSAL):
        approval_identity.checked_stamp(value)


def test_checked_stamp_keeps_a_plain_name() -> None:
    assert approval_identity.checked_stamp("alice.ops-1@example.org") == "alice.ops-1@example.org"  # positive control
    assert approval_identity.checked_stamp("Åsa Lindqvist") == "Åsa Lindqvist"


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_proposal_sink_refuses_and_writes_nothing(tmp_path: Path, char: str) -> None:
    path = str(tmp_path / "EDITS_PROPOSED.md")
    with bind_current_agent(_principal(char)):
        with pytest.raises(ValueError, match=REFUSAL):
            stamped_block(BLOCK)
        with pytest.raises(ValueError, match=REFUSAL):
            stage_proposal_block(path, BLOCK)
    assert not os.path.exists(path)
    with bind_current_agent("alice"):  # positive control: a plain principal stages
        assert "ProposedBy: alice" in stage_proposal_block(path, BLOCK)


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_relation_signal_stamp_refuses(char: str) -> None:
    with bind_current_agent(_principal(char)), pytest.raises(ValueError, match=REFUSAL):
        stamped_signal_block({"Type": "auto-capture-relation", "ProposedBy": "alice"})
    with bind_current_agent("alice"):
        assert stamped_signal_block({"Type": "auto-capture-relation"})["ProposedBy"] == "alice"


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_graph_stamp_refuses(char: str) -> None:
    with bind_current_agent(_principal(char)), pytest.raises(ValueError, match=REFUSAL):
        stamp_graph_proposer({"proposer": "alice"})


@pytest.fixture
def kg_ws(tmp_path: Path) -> str:
    ws = str(tmp_path / "kg")
    os.makedirs(ws)
    return ws


def _rows(ws: str, table: str) -> int:
    with KnowledgeGraph(default_db_path(ws)) as kg:
        return int(kg._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_edge_store_refuses_and_stores_nothing(kg_ws: str, char: str) -> None:
    with KnowledgeGraph(default_db_path(kg_ws)) as kg, bind_current_agent(_principal(char)):
        with pytest.raises(ValueError, match=REFUSAL):
            kg.propose_edge("STARGA", "supports", "MIND", source_block_id=TARGET, confidence=0.8)
    assert _rows(kg_ws, "edge_proposals") == 0
    with KnowledgeGraph(default_db_path(kg_ws)) as kg, bind_current_agent("alice"):
        kg.propose_edge("STARGA", "supports", "MIND", source_block_id=TARGET, confidence=0.8)
    assert _rows(kg_ws, "edge_proposals") == 1


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_entity_merge_store_refuses_and_stores_nothing(kg_ws: str, char: str) -> None:
    with KnowledgeGraph(default_db_path(kg_ws)) as kg:
        with bind_current_agent(_principal(char)), pytest.raises(ValueError, match=REFUSAL):
            kg.propose_entity_merge("winner", "loser", rationale="same record by review")  # the stamp comes before the lookup
    assert _rows(kg_ws, "entity_merge_proposals") == 0


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_self_edit_store_refuses_and_stores_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, char: str) -> None:
    from mind_mem.v4 import self_editing

    monkeypatch.setattr(self_editing, "require_enabled", lambda *a, **k: None)
    with bind_current_agent(_principal(char)), pytest.raises(ValueError, match=REFUSAL):
        self_editing.propose_edit(str(tmp_path), TARGET, "the build uses tool C", "reason")
    db = tmp_path / "index.db"
    if db.exists():
        with sqlite3.connect(db) as conn:
            found = conn.execute("SELECT name FROM sqlite_master WHERE name = 'block_edits'").fetchone()
            assert found is None or conn.execute("SELECT COUNT(*) FROM block_edits").fetchone()[0] == 0


@pytest.mark.parametrize("char", ["\r", "\r\n"], ids=["CR", "CRLF"])
def test_the_read_back_uses_the_file_reader_view(char: str) -> None:
    """A stamp line the reader splits fails the read-back, whatever wrote it."""
    with pytest.raises(ValueError, match="read back"):
        _check_read_back(f"[{PID}]\nProposalId: {PID}\nProposedBy: al{char}ice\n", f"al{char}ice")
    _check_read_back(f"[{PID}]\nProposalId: {PID}\nProposedBy: alice\n", "alice")  # positive control


@pytest.mark.parametrize("char", REFUSED.values(), ids=IDS)
def test_the_approval_rule_refuses_an_approver_or_a_stamp_with_the_character(char: str) -> None:
    assert REFUSAL in str(approval_refusal({"ProposedBy": "al"}, _principal(char), PID))
    assert REFUSAL in str(approval_refusal({"ProposedBy": _principal(char)}, "carol", PID))
    assert REFUSAL in str(graph_approval_refusal({"proposer": _principal(char)}, "carol", PID))
    assert approval_refusal({"ProposedBy": "al"}, "alice", PID) is None  # positive control


# --- the self-approval attempt at each door -------------------------------------------------------


def _ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mm_cli import config_set

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["patched"]))
    ws = str(tmp_path / "ws")
    init(ws)
    config_set(os.path.join(ws, "mind-mem.json"), "governance_mode", "propose")
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\nTags: build\n")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    return ws


def _hand_stamped(ws: str, char: str) -> None:
    """A proposal file written past the sink, its stamp holding *char* as raw bytes (``""``: a plain stamp)."""
    ops = [{"op": "set_status", "file": "decisions/DECISIONS.md", "target": TARGET, "status": "superseded"}]
    fingerprint = apply_engine.compute_fingerprint({"Type": "edit", "TargetBlock": TARGET, "Ops": ops})
    text = (
        f"\n[{PID}]\nProposalId: {PID}\nProposedBy: {_principal(char)}\nType: edit\nTargetBlock: {TARGET}\nRisk: low\n"
        f"Status: staged\nEvidence:\n- hand written\nRollback: restore the snapshot\nFingerprint: {fingerprint}\n"
        f"Ops:\n- op: set_status\n  file: decisions/DECISIONS.md\n  target: {TARGET}\n  status: superseded\n"
    )
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _status(ws: str) -> str:
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
        block = handle.read().split(f"[{TARGET}]", 1)[1]
    return next(line.split(":", 1)[1].strip() for line in block.splitlines() if line.startswith("Status:"))


DOOR_CHARS = {name: REFUSED[name] for name in ("CR", "CRLF", "VT", "NEL", "LS")}


@pytest.mark.parametrize("char", DOOR_CHARS.values(), ids=list(DOOR_CHARS))
def test_apply_proposal_refuses_the_self_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, char: str) -> None:
    ws = _ws(tmp_path, monkeypatch)
    _hand_stamped(ws, char)
    ok, message = apply_engine.apply_proposal(ws, PID, approver=_principal(char))
    assert ok is False and REFUSAL in message, message
    assert _status(ws) == "active"


@pytest.mark.parametrize("char", DOOR_CHARS.values(), ids=list(DOOR_CHARS))
def test_the_mcp_door_refuses_the_stage_and_the_self_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, char: str) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import governance

    ws = _ws(tmp_path, monkeypatch)
    with use_workspace(ws), bind_current_agent(_principal(char)):
        with pytest.raises(ValueError, match=REFUSAL):  # the sink refuses the stage before a byte lands
            governance.propose_update(
                block_type="decision", statement="the build uses tool B", rationale="tool B replaced tool A", supersedes=TARGET
            )
        _hand_stamped(ws, char)
        out = json.loads(governance.approve_apply(PID, dry_run=False))
    assert out["status"] != "applied" and REFUSAL in str(out), out
    assert _status(ws) == "active"


@pytest.fixture
def rest_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("fastapi", reason="fastapi not installed")
    from fastapi.testclient import TestClient

    from mind_mem.api.api_keys import APIKeyStore
    from mind_mem.api.rest import create_app

    for name in ("MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    ws = _ws(tmp_path, monkeypatch)
    db_path = str(tmp_path / "keys.db")
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", db_path)
    monkeypatch.setenv("MIND_MEM_ENV", "production")
    store = APIKeyStore(db_path, production=True)
    with TestClient(create_app(ws), raise_server_exceptions=False) as client:
        yield client, ws, store


@pytest.mark.parametrize("char", DOOR_CHARS.values(), ids=list(DOOR_CHARS))
def test_the_rest_door_refuses_the_self_approval(rest_client: Any, char: str) -> None:
    client, ws, store = rest_client
    key = store.create(agent_id=_principal(char), scopes=["admin"], expires_in_days=30)
    headers = {"Authorization": f"Bearer {key}"}
    _hand_stamped(ws, char)  # REST stages signals only, never an approve_apply proposal
    out = client.post("/v1/approve_apply", headers=headers, json={"proposal_id": PID, "dry_run": False})
    assert REFUSAL in out.text and '"applied"' not in out.text, out.text
    assert _status(ws) == "active"


def test_the_rest_door_approves_a_plain_pair(rest_client: Any) -> None:
    """Positive control: the refusal above is the character rule, not a closed door."""
    client, ws, store = rest_client
    key = store.create(agent_id="carol", scopes=["admin"], expires_in_days=30)
    _hand_stamped(ws, "")
    out = client.post("/v1/approve_apply", headers={"Authorization": f"Bearer {key}"}, json={"proposal_id": PID, "dry_run": False})
    assert '"applied"' in out.text, out.text
    assert _status(ws) == "superseded"
