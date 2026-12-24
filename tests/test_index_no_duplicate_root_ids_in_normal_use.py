"""Normal use of a workspace never puts one block id in two corpus files.

The index keys its root rows by block id. A build guard against a second
holder of an id is only safe to add if normal use never makes one, so this
measures the count first: a new workspace, the shipped templates, and one
workspace after the governed flows (signals, staged and applied supersedes,
imports, inbox drops and an intelligence scan that writes findings), with
each flow run more than once. A planted duplicate shows the count can see one.
The vault door is not a normal flow and is measured apart.
"""

from __future__ import annotations

import collections
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem import apply_engine, storage
from mind_mem.block_parser import parse_file
from mind_mem.corpus_registry import discover_corpus_files
from mind_mem.governance_gate import config_path_for, evict_gate, get_gate
from mind_mem.init_workspace import TEMPLATE_DIR, init
from mind_mem.spec_binding import SpecBindingManager

pytestmark = pytest.mark.timeout(300)

FIXTURES = Path(__file__).parent / "fixtures" / "importers"
SEED = "D-20261201-001"


def duplicate_root_ids(ws: str) -> dict[str, list[str]]:
    """Each block id that more than one corpus file holds, with the files."""
    holders: dict[str, set[str]] = collections.defaultdict(set)
    for _label, rel in discover_corpus_files(ws):
        path = os.path.join(ws, rel)
        if os.path.isfile(path):
            for block in parse_file(path):
                if block.get("_id"):
                    holders[str(block["_id"])].add(rel)
    return {bid: sorted(files) for bid, files in holders.items() if len(files) > 1}


def _ids(ws: str) -> int:
    return len(
        {
            str(b["_id"])
            for _l, rel in discover_corpus_files(ws)
            if os.path.isfile(os.path.join(ws, rel))
            for b in parse_file(os.path.join(ws, rel))
            if b.get("_id")
        }
    )


def test_a_new_workspace_holds_no_duplicate(tmp_path: Path) -> None:
    init(str(tmp_path / "ws"))
    assert duplicate_root_ids(str(tmp_path / "ws")) == {}


def test_the_shipped_templates_hold_no_duplicate() -> None:
    holders: dict[str, set[str]] = collections.defaultdict(set)
    for folder, _dirs, files in os.walk(TEMPLATE_DIR):
        for name in files:
            if name.endswith(".md"):
                for block in parse_file(os.path.join(folder, name)):
                    if block.get("_id"):
                        holders[str(block["_id"])].add(name)
    assert {bid: files for bid, files in holders.items() if len(files) > 1} == {}


def test_control_a_planted_second_holder_is_counted(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    for rel in ("decisions/DECISIONS.md", "tasks/TASKS.md"):
        with open(ws / rel, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{SEED}]\nStatement: planted\nStatus: active\n")
    assert duplicate_root_ids(str(ws)) == {SEED: ["decisions/DECISIONS.md", "tasks/TASKS.md"]}


@pytest.fixture
def governed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws = str(tmp_path / "ws")
    init(ws)
    config = config_path_for(ws)
    data = json.loads(Path(config).read_text(encoding="utf-8"))
    Path(config).write_text(json.dumps({**data, "governance_mode": "propose"}, indent=2), encoding="utf-8")
    SpecBindingManager(config).rebind(config)
    # The validator and the cooldown between applies guard the operator, not the count measured here.
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["validate: PASS (patched by the test)"]))
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "patched by the test"))
    yield ws
    evict_gate(ws)


def test_the_governed_flows_make_no_duplicate(governed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mind_mem.mcp.tools.governance as gov
    from mind_mem import inbox, intel_scan
    from mind_mem.apply_engine import stage_supersede_decision
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.importers.engine import run_import
    from mind_mem.mcp.infra.workspace import use_workspace

    ws = governed
    seed = {"_id": SEED, "Statement": "The alpha service uses plan 1.", "Date": "2026-12-01", "Status": "active", "Type": "decision"}
    seed |= {"Scope": "global", "Rationale": "seed", "Supersedes": "none", "Tags": "seed", "Sources": ["seed"]}
    with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
        storage.get_block_store(ws).write_block(seed)
    counts = {}
    with use_workspace(ws):
        for i in range(2):
            assert (
                json.loads(
                    gov.propose_update(
                        block_type="decision", statement=f"The delta service uses plan {i}.", rationale="a rationale long enough", tags="d3"
                    )
                )["status"]
                == "proposed"
            )
        target = SEED
        for i in range(3):
            proposal = stage_supersede_decision(
                ws, target=target, statement=f"The alpha service now uses plan {i + 2}.", rationale="alpha rationale", tags=["x"]
            )
            with bind_current_agent("approver"):
                reply = json.loads(gov.approve_apply(proposal["ProposalId"], dry_run=False))
            assert reply["status"] == "applied", reply.get("message")
            target = reply["verified_records"][0]["block_id"]
    counts["signals and applies"] = duplicate_root_ids(ws)
    for system, name in (("chroma", "chroma_export.json"), ("mem0", "mem0_export.json"), ("chroma", "chroma_export.json")):
        run_import(ws, system, str(FIXTURES / name))
    counts["imports"] = duplicate_root_ids(ws)
    drop = tmp_path / "notes.txt"
    drop.write_text("Alpha notes. The gamma plan is on track.", encoding="utf-8")
    for _ in range(2):
        inbox.ingest_text_file(ws, str(drop))
    counts["inbox"] = duplicate_root_ids(ws)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:  # a contradicting pair for the scan to find
        for i, modality in ((1, "must"), (2, "must_not")):
            fh.write(f"\n[D-20261202-00{i}]\nDate: 2026-12-02\nStatus: active\nStatement: Auth rule {i}.\nConstraintSignatures:\n")
            fh.write(f"- id: CS-00{i}\n  domain: auth\n  subject: token\n  modality: {modality}\n  predicate: use\n  object: JWT\n")
    monkeypatch.setattr(sys, "argv", ["intel_scan", ws])
    for _ in range(2):
        try:
            intel_scan.main()
        except SystemExit:
            pass
    assert any(b.get("_id") for b in parse_file(os.path.join(ws, "intelligence", "CONTRADICTIONS.md")))  # the scan wrote findings
    counts["scan"] = duplicate_root_ids(ws)
    assert counts == {"signals and applies": {}, "imports": {}, "inbox": {}, "scan": {}}
    assert _ids(ws) >= 15
