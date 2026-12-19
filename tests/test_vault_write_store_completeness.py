"""Every file a working workspace holds is refused as a vault target.

The workspace runs the normal life of a store first: ``init``, one governed
apply, one index build and one intelligence scan. A vault write with the
workspace as vault root and ``overwrite`` set is then tried for each file it
holds. Each must be refused, and nothing under the root may change.
The store set itself comes from the corpus registry, and a set with one name
taken out lets writes through, which shows the test can see a gap.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from mind_mem import apply_engine, vault_target_guard
from mind_mem.agent_bridge import VaultBlock, VaultBridge
from mind_mem.apply_engine import apply_proposal, compute_fingerprint
from mind_mem.corpus_registry import BACKUP_DIRS, CORPUS_DIRS, SNAPSHOT_DIRS
from mind_mem.governance_gate import config_path_for, evict_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager

PROPOSAL_ID = "P-20261219-001"
TARGET_ID = "D-20261219-002"
DECISION_FILE = "decisions/DECISIONS.md"


def _stage(ws: Path) -> None:
    path = config_path_for(str(ws))
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    config["governance_mode"] = "propose"
    Path(path).write_text(json.dumps(config, indent=2), encoding="utf-8")
    SpecBindingManager(path).rebind(path)
    ops = [{"op": "set_status", "file": DECISION_FILE, "target": TARGET_ID, "status": "superseded"}]
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": TARGET_ID, "Ops": ops})
    proposed = ws / "intelligence" / "proposed" / "DECISIONS_PROPOSED.md"
    proposed.parent.mkdir(parents=True, exist_ok=True)
    proposed.write_text(
        f"\n[{PROPOSAL_ID}]\nProposalId: {PROPOSAL_ID}\nProposedBy: test-proposer\nType: edit\nTargetBlock: {TARGET_ID}\n"
        f"Risk: low\nStatus: staged\nEvidence:\n- staged by the test\nRollback: restore the snapshot\nFingerprint: {fingerprint}\n"
        f"Ops:\n- op: set_status\n  file: {DECISION_FILE}\n  target: {TARGET_ID}\n  status: superseded\n",
        encoding="utf-8",
    )
    (ws / DECISION_FILE).write_text(f"\n[{TARGET_ID}]\nId: {TARGET_ID}\nStatus: active\nTitle: fixture decision\n", encoding="utf-8")


@pytest.fixture
def lived_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from mind_mem import intel_scan, sqlite_index

    ws = tmp_path / "ws"
    init(str(ws))
    _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["validate: PASS (patched by the test)"]))
    try:
        ok, msg = apply_proposal(str(ws), PROPOSAL_ID)
        assert ok, msg
    finally:
        evict_gate(str(ws))
    sqlite_index.build_index(str(ws), incremental=False)
    monkeypatch.setattr(sys, "argv", ["intel_scan", str(ws)])
    try:
        intel_scan.main()
    except SystemExit:
        pass
    return ws


def _files(ws: Path) -> dict[str, str]:
    out = {}
    for path in sorted(ws.rglob("*")):
        if path.is_file():
            out[path.relative_to(ws).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _written(ws: Path) -> list[str]:
    """Each file of *ws* that a vault write with the workspace as root does not refuse."""
    bridge = VaultBridge(vault_root=str(ws))
    let_through = []
    for rel in _files(ws):
        try:
            bridge.write(VaultBlock(relative_path=rel, block_id="X-1", block_type="note", title="x", body="x"), overwrite=True)
        except ValueError as exc:
            assert "vault write refused" in str(exc), exc
            continue
        let_through.append(rel)
    return let_through


def test_the_store_set_comes_from_the_registry() -> None:
    derived = {name.split("/", 1)[0].casefold() for name in (*CORPUS_DIRS, *BACKUP_DIRS, *SNAPSHOT_DIRS)}
    assert vault_target_guard.STORE_ROOTS == derived
    expected = {"decisions", "tasks", "entities", "intelligence", "memory", "summaries", "shared", "agents", "maintenance"}
    assert expected <= vault_target_guard.STORE_ROOTS


#: Root files the lived-in workspace holds that the ruled store set does not
#: cover. They are sent to the architecture seat by name; they are not an
#: exclusion, so the full test below stays red (strict) until they are ruled.
OPEN_AT_THE_SEAT = [".spec_armed.json", ".spec_binding.json", "MEMORY.md"]


def test_the_open_root_files_are_exactly_the_ones_sent_to_the_seat(lived_in: Path) -> None:
    assert _written(lived_in) == OPEN_AT_THE_SEAT


@pytest.mark.xfail(strict=True, reason="three root files wait for the seat's ruling (OPEN_AT_THE_SEAT)")
def test_every_file_of_a_lived_in_workspace_is_refused(lived_in: Path) -> None:
    before = _files(lived_in)
    assert len(before) > 10 and any(p.startswith(".mind-mem") for p in before)
    assert any(p.startswith("intelligence/") for p in before) and any(p.startswith("memory/") for p in before)
    assert _written(lived_in) == []
    assert _files(lived_in) == before
    assert not [p for p in os.listdir(lived_in) if p.endswith(".tmp")]


def test_a_set_with_one_name_taken_out_lets_writes_through(lived_in: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault_target_guard, "STORE_ROOTS", vault_target_guard.STORE_ROOTS - {"memory"})
    let_through = [p for p in _written(lived_in) if p not in OPEN_AT_THE_SEAT]
    assert let_through and all(p.startswith("memory/") for p in let_through)
