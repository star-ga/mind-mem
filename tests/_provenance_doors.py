# Copyright 2026 STARGA, Inc.
"""Shared workspace and door drivers for the provenance door acceptance tests.

Each driver enters through a served write door — the MCP tool, the REST
route or the ``mm`` command — never through the gate directly, so a test
that uses one proves the door, not only the gate behind it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
from typing import Any, Iterator

from mind_mem import apply_engine
from mind_mem.apply_engine import compute_fingerprint
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager

PASSPHRASE = "test-passphrase-for-unit-tests"
USER_TOKEN = "u" * 40
ADMIN_TOKEN = "a" * 40

FIVE = ("ActorId", "ActorRole", "SessionId", "ToolId", "Purpose")
PARAM = {
    "ActorId": "actor_id",
    "ActorRole": "actor_role",
    "SessionId": "session_id",
    "ToolId": "tool_id",
    "Purpose": "purpose",
}
VALUES = {
    "ActorId": "door-actor",
    "ActorRole": "operator",
    "SessionId": "door-session",
    "ToolId": "door-test",
    "Purpose": "prove provenance at the door",
}

#: The fields an importer stamps on every block it writes; it has no session.
IMPORT_FIELDS = ("ActorId", "ActorRole", "ToolId", "Purpose")
MEM0_DUMP = Path(__file__).parent / "fixtures" / "importers" / "mem0_export.json"


def make_workspace(root: Path, backend: str, policy: dict[str, Any] | None) -> Path:
    """An initialised workspace on *backend* with the ``v4.provenance`` flag *policy* (absent when None)."""
    workspace = root / f"ws-{backend}"
    init(str(workspace))
    config_path = workspace / "mind-mem.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["governance_mode"] = "propose"
    if policy is not None:
        config.setdefault("v4", {})["provenance"] = policy
    if backend == "encrypted":
        config["block_store"] = {"backend": "encrypted"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    SpecBindingManager(str(config_path)).rebind(str(config_path))
    (workspace / "intelligence/proposed").mkdir(parents=True, exist_ok=True)
    (workspace / "intelligence/proposed/DECISIONS_PROPOSED.md").write_text("", encoding="utf-8")
    (workspace / "decisions/DECISIONS.md").write_text("", encoding="utf-8")
    evict_gate(str(workspace))
    return workspace


def required(fields: tuple[str, ...] = FIVE) -> dict[str, Any]:
    policy: dict[str, Any] = {"enabled": True, "policy": "required"}
    if fields != FIVE:
        policy["fields"] = list(fields)
    return policy


def read_block(workspace: Path, block_id: str) -> dict[str, Any] | None:
    """Read *block_id* back through the workspace's own configured store."""
    from mind_mem.storage import get_block_store

    return get_block_store(str(workspace)).get_by_id(block_id)


def all_ids(workspace: Path) -> set[str]:
    from mind_mem.storage import get_block_store

    return {str(block.get("_id")) for block in get_block_store(str(workspace)).get_all()}


@contextlib.contextmanager
def admin_mcp(workspace: Path, monkeypatch: Any, identity: str = "door-approver") -> Iterator[None]:
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.infra.workspace import use_workspace

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    # The identity an authenticated MCP transport binds; an approver differs from the proposal's stamp.
    with use_workspace(str(workspace)), bind_current_agent(identity):
        yield


def mcp_propose(workspace: Path, monkeypatch: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    """Door: MCP ``propose_update`` with *fields* supplied."""
    from mind_mem.mcp.tools import governance

    kwargs = {PARAM[field]: VALUES[field] for field in fields}
    with admin_mcp(workspace, monkeypatch, identity=VALUES["ActorId"]):
        raw = governance.propose_update.__wrapped__(
            block_type="decision",
            statement="Use SQLite for the store",
            rationale="chosen for durability reasons",
            **kwargs,
        )
    return dict(json.loads(raw))


def write_proposal(workspace: Path, proposal_id: str, block_id: str, fields: tuple[str, ...]) -> None:
    """Stage one ``append_block`` proposal whose block and proposal carry *fields*."""
    prov = [f"{field}: {VALUES[field]}" for field in fields]
    patch = [f"[{block_id}]", "Status: quarantined", "Statement: provenance door acceptance", *prov]
    ops = [{"op": "append_block", "file": "decisions/DECISIONS.md", "target": block_id, "patch": "\n".join(patch)}]
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": block_id, "Ops": ops})
    lines = [
        f"[{proposal_id}]",
        f"ProposalId: {proposal_id}",
        "Type: edit",
        f"TargetBlock: {block_id}",
        "Risk: low",
        "Status: staged",
        "ProposedBy: door-proposer",
        "Evidence:",
        "- provenance door acceptance",
        "Rollback: restore the snapshot",
        f"Fingerprint: {fingerprint}",
        "Ops:",
        "- op: append_block",
        "  file: decisions/DECISIONS.md",
        f"  target: {block_id}",
        "  patch: |",
        *[f"    {line}" for line in patch],
        "FilesTouched:",
        "- decisions/DECISIONS.md",
        "Sources:",
        "- provenance door acceptance fixture",
        *prov,
        "",
        "---",
        "",
    ]
    (workspace / "intelligence/proposed/DECISIONS_PROPOSED.md").write_text("\n".join(lines), encoding="utf-8")


def mcp_apply(workspace: Path, monkeypatch: Any, proposal_id: str) -> dict[str, Any]:
    """Door: MCP ``approve_apply``."""
    from mind_mem.mcp.tools import governance

    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["fixture preconditions: PASS"]))
    with admin_mcp(workspace, monkeypatch):
        return dict(json.loads(governance.approve_apply.__wrapped__(proposal_id, dry_run=False)))


@contextlib.contextmanager
def rest_client(workspace: Path, monkeypatch: Any) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    monkeypatch.setenv("MIND_MEM_TOKEN", USER_TOKEN)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["fixture preconditions: PASS"]))
    with TestClient(create_app(str(workspace)), raise_server_exceptions=False) as client:
        yield client


def rest_headers(purpose: bool) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {ADMIN_TOKEN}", "X-MindMem-Actor": "claimed-actor"}
    if purpose:
        headers["X-MindMem-Purpose"] = VALUES["Purpose"]
    return headers


def mm_import(workspace: Path, monkeypatch: Any) -> tuple[int, str]:
    """Door: ``mm import --from mem0`` on the shipped fixture dump; returns (exit code, stderr)."""
    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            code = mm_cli.main(["import", "--from", "mem0", str(MEM0_DUMP)])
        except SystemExit as exc:  # argparse and refusals may exit
            code = int(exc.code or 0)
    return int(code or 0), err.getvalue()


def corpus_bytes(workspace: Path) -> dict[str, bytes]:
    """Every corpus file's bytes, keyed by workspace-relative path."""
    out: dict[str, bytes] = {}
    for rel in ("memory/IMPORTED.md", "intelligence/SIGNALS.md", "decisions/DECISIONS.md"):
        path = workspace / rel
        out[rel] = path.read_bytes() if path.exists() else b""
    return out


def env_passphrase(monkeypatch: Any, backend: str) -> None:
    if backend == "encrypted":
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    else:
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    os.environ.pop("MIND_MEM_SCOPE", None)
