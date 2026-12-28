"""Every file a working workspace holds is refused as a vault target.

The workspace runs the normal life of a store first: ``init``, one governed
apply, one index build and one intelligence scan. A vault write with the
workspace as vault root and ``overwrite`` set is then tried for each file it
holds, through each door. Each must be refused, and nothing under the root may
change. The root folder of a workspace is closed with no list of names: a root
file that the code writes under a new name is refused with no change of the
check, which planted names show. The names the code declares for root files
are read from the code and each is refused. A set with one store folder name
taken out lets writes through, which shows the test can see a gap.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, STAMP, _tree, note_sha

from mind_mem import agent_bridge, apply_engine, init_workspace, vault_target_guard
from mind_mem.apply_engine import apply_proposal, compute_fingerprint
from mind_mem.corpus_registry import BACKUP_DIRS, CORPUS_DIRS, SERVED_DIRS, SNAPSHOT_DIRS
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
    from mind_mem.category_distiller import CategoryDistiller
    from mind_mem.hook_installer import AGENT_REGISTRY, install_config

    assert CategoryDistiller().distill(str(ws))  # one category distill: the categories/ folder exists
    for agent, spec in sorted(AGENT_REGISTRY.items()):
        if spec.path_tmpl.startswith("{ws}/"):
            install_config(agent, str(ws))  # one client install per registry row that writes under the workspace
    assert (ws / "categories").is_dir() and (ws / ".gemini" / "settings.json").is_file() and (ws / "AGENTS.md").is_file()
    return ws


def _files(ws: Path) -> dict[str, str]:
    out = {}
    for path in sorted(ws.rglob("*")):
        if path.is_file():
            out[path.relative_to(ws).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _written(monkeypatch: pytest.MonkeyPatch, ws: Path, door: str, names: list[str] | None = None) -> list[str]:
    """Each name (default: each file of *ws*) that a vault write through *door*, vault root *ws*, does not refuse."""
    let_through = []
    for rel in names if names is not None else list(_files(ws)):
        rc, out = DOORS[door](monkeypatch, ws, ws, rel, True)
        if rc != 0 and "vault write refused" in out:
            continue
        assert rc == 0, out  # anything but a refusal or a write is a failure of its own
        let_through.append(rel)
    return let_through


def test_the_store_set_comes_from_the_registry() -> None:
    derived = {name.split("/", 1)[0].casefold() for name in (*CORPUS_DIRS, *BACKUP_DIRS, *SNAPSHOT_DIRS, *SERVED_DIRS)}
    assert vault_target_guard.STORE_ROOTS == derived
    expected = {"decisions", "tasks", "entities", "intelligence", "memory", "summaries", "shared", "agents", "maintenance"}
    expected |= {"categories", "frames", "guardrails", "mind"}
    assert expected <= vault_target_guard.STORE_ROOTS


@pytest.mark.parametrize("door", sorted(DOORS))
def test_every_file_of_a_lived_in_workspace_is_refused(lived_in: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    gc.collect()  # a store connection the setup left open checkpoints its log when collected, not by a vault write
    before = _tree(lived_in)
    files = _files(lived_in)
    assert len(files) > 10 and any(p.startswith(".mind-mem") for p in files)
    assert any(p.startswith("intelligence/") for p in files) and any(p.startswith("memory/") for p in files)
    assert {".spec_armed.json", ".spec_binding.json", "MEMORY.md"} <= set(files)
    assert _written(monkeypatch, lived_in, door) == []
    after = _tree(lived_in)
    assert after[0] == before[0]
    assert sorted(k for k in set(before[1]) | set(after[1]) if before[1].get(k) != after[1].get(k)) == []


PLANTED_FILES = ("zz-planted-root.json", ".zz_planted_root")


def _planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> Path:
    """A workspace whose init writes one root file under a name no source line holds."""
    monkeypatch.setattr(init_workspace, "TEMPLATE_MAP", {**init_workspace.TEMPLATE_MAP, "ZZ_PLANTED_ROOT.md": "MEMORY.md"})
    ws = tmp_path / "ws"
    init(str(ws))
    assert (ws / "ZZ_PLANTED_ROOT.md").is_file()
    for name in PLANTED_FILES:
        (ws / name).write_text("planted\n", encoding="utf-8")
    if kind == "served-without-config":
        (ws / "mind-mem.json").unlink()
    return ws


@pytest.mark.parametrize("kind", ["found-by-config", "served-without-config"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_root_file_under_a_new_name_is_refused_with_no_change_of_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, kind: str
) -> None:
    ws = _planted(tmp_path, monkeypatch, kind)
    names = ["ZZ_PLANTED_ROOT.md", *PLANTED_FILES]
    before = _tree(ws)
    assert _written(monkeypatch, ws, door, names) == []  # present, overwrite set
    for name in names:
        (ws / name).unlink()
    absent = _tree(ws)
    assert _written(monkeypatch, ws, door, names) == []  # absent
    assert _tree(ws) == absent and len(absent[1]) == len(before[1]) - len(names)


def _declared_root_names(ws: Path) -> dict[str, list[str]]:
    """The one-segment names the code declares for root files, by where it declares them."""
    from mind_mem import acl_file, apply_state, backup_restore, block_store, client_registry_data, recall_cache, spec_binding, storage

    agents = (*client_registry_data.CORE_AGENTS, *client_registry_data.MORE_AGENTS, *client_registry_data.MANUAL_AGENTS)
    templates = [getattr(a, field) or "" for a in agents for field in ("path_tmpl", "mcp_path_tmpl")]
    found = {
        "block_store.SNAPSHOT_FILES": list(block_store.SNAPSHOT_FILES),
        "spec_binding binding and arming files": [spec_binding._BINDING_FILENAME, spec_binding._ARMING_FILENAME],
        "the block store lock file": [os.path.basename(storage.get_block_store(str(ws))._lock_target) + ".lock"],
        "apply_engine._LIVE_GOVERNANCE_FILES": list(apply_engine._LIVE_GOVERNANCE_FILES),
        "apply_state._KEPT_LIVE": list(apply_state._KEPT_LIVE),
        "acl_file.ACL_FILENAME": [acl_file.ACL_FILENAME],
        "backup_restore.BACKUP_FILES": list(backup_restore.BACKUP_FILES),
        "recall_cache one-segment index files": [n for n in recall_cache._STAMP_EXTRA_FILES if "/" not in n],
        "init_workspace.TEMPLATE_MAP root rows": [n for n in init_workspace.TEMPLATE_MAP if "/" not in n],
        "client files in the workspace root": sorted(
            {t[len("{ws}/") :] for t in templates if t.startswith("{ws}/") and "/" not in t[len("{ws}/") :]}
        ),
    }
    return found


@pytest.mark.parametrize("door", sorted(DOORS))
def test_each_root_name_the_code_declares_is_refused_present_or_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    declared = _declared_root_names(ws)
    assert all(declared.values()), {k: v for k, v in declared.items() if not v}  # a source with no name is reported, not skipped
    names = sorted({n for group in declared.values() for n in group})
    assert {"mind-mem-acl.json", "AGENTS.md", ".cursorrules", "index.db", ".workspace.lock"} <= set(names)
    for name in names:
        if not (ws / name).exists():
            (ws / name).write_text("present\n", encoding="utf-8")
    present = _tree(ws)
    assert _written(monkeypatch, ws, door, names) == []
    assert _tree(ws) == present
    for name in names:
        if name != "mind-mem.json":
            (ws / name).unlink()
    absent = _tree(ws)
    assert _written(monkeypatch, ws, door, [n for n in names if n != "mind-mem.json"]) == []
    assert _tree(ws) == absent


@pytest.mark.parametrize("where", ["one-segment-in-an-outside-vault", "vault/x.md", "notes/x.md"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_note_outside_the_root_folder_is_written_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, where: str
) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = tmp_path / "ws"
    init(str(ws))
    if where == "one-segment-in-an-outside-vault":
        vault, rel = tmp_path / "vault", "x.md"
        vault.mkdir()
    else:
        vault, rel = ws, where
    rc, out = DOORS[door](monkeypatch, ws, vault, rel, False)
    assert rc == 0, out
    assert hashlib.sha256((vault / rel).read_bytes()).hexdigest() == note_sha()


def test_a_set_with_one_name_taken_out_lets_writes_through(lived_in: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault_target_guard, "STORE_ROOTS", vault_target_guard.STORE_ROOTS - {"memory"})
    let_through = _written(monkeypatch, lived_in, "cli")
    assert let_through and all(p.startswith("memory/") for p in let_through)
