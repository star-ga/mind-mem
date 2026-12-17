# Copyright 2026 STARGA, Inc.
"""Read-only Markdown view, read-only terminal browser and git-portable team sync, through ``mm``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, run_mm, set_flag, tree_digest

from mind_mem.causal_graph import EDGE_DEPENDS_ON, CausalGraph

D1, D2, DQ, T1 = "D-20261201-001", "D-20261201-002", "D-20261201-003", "T-20261201-001"


@pytest.fixture
def ws(tmp_path: Path) -> str:
    workspace = make_workspace(tmp_path)
    graph = CausalGraph(workspace)
    graph.add_edge(D2, D1, EDGE_DEPENDS_ON)
    graph.add_edge(D2, DQ, EDGE_DEPENDS_ON)  # an edge to a withheld block is never drawn
    return workspace


def _store_files(workspace: str) -> dict[str, bytes]:
    return {k: v for k, v in tree_digest(workspace).items() if k.endswith(".md")}


def test_markdown_view_holds_admitted_blocks_with_front_matter_and_links(ws: str, tmp_path: Path) -> None:
    view = tmp_path / "view"
    code, out, _ = run_mm(ws, "export", "--markdown", str(view))
    assert code == 0, out
    assert json.loads(out)["written"] == 3
    notes = sorted(p.name for p in view.glob("*.md"))
    assert notes == [f"{D1}.md", f"{D2}.md", f"{T1}.md"]
    d2 = (view / f"{D2}.md").read_text(encoding="utf-8")
    for key in ("id", "type", "status", "maturity", "supersedes", "superseded_by", "evidence_hash"):
        assert f"\n{key}: " in d2
    assert f"- depends_on [[{D1}]]" in d2
    assert DQ not in d2


def test_markdown_view_is_deterministic_and_never_read_back(ws: str, tmp_path: Path) -> None:
    view = tmp_path / "view"
    run_mm(ws, "export", "--markdown", str(view))
    first = tree_digest(str(view))
    before = _store_files(ws)
    (view / f"{D1}.md").write_text("edited in the view\n", encoding="utf-8")
    run_mm(ws, "export", "--markdown", str(view))
    assert tree_digest(str(view)) == first
    assert _store_files(ws) == before


def test_markdown_view_drops_a_note_whose_block_is_withheld(ws: str, tmp_path: Path) -> None:
    view = tmp_path / "view"
    run_mm(ws, "export", "--markdown", str(view))
    path = Path(ws, "decisions", "DECISIONS.md")
    path.write_text(path.read_text(encoding="utf-8").replace("Status: active", "Status: quarantined", 1), encoding="utf-8")
    code, out, _ = run_mm(ws, "export", "--markdown", str(view))
    assert code == 0 and json.loads(out)["removed"] == 1
    assert not (view / f"{D1}.md").exists()


def test_markdown_view_refuses_a_folder_it_did_not_make(ws: str, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.md").write_text("mine\n", encoding="utf-8")
    code, _, err = run_mm(ws, "export", "--markdown", str(other))
    assert code == 3 and "not empty" in err
    assert (other / "keep.md").read_text(encoding="utf-8") == "mine\n"
    code, _, err = run_mm(ws, "export", "--markdown", os.path.join(ws, "view"))
    assert code == 3 and "inside the workspace" in err


def test_terminal_browser_shows_four_panels_and_changes_nothing(ws: str) -> None:
    before = _store_files(ws)
    code, out, _ = run_mm(ws, "tui", "--once")
    assert code == 0
    for panel in ("blocks", "proposals", "contradictions", "evidence"):
        assert f"== {panel} (" in out
    assert D1 in out and T1 in out and DQ not in out
    assert _store_files(ws) == before


def test_team_sync_export_is_append_only_and_content_addressed(ws: str) -> None:
    code, out, _ = run_mm(ws, "sync", "export")
    assert code == 0 and json.loads(out) == {"live": 3, "retired": 0, "written": 3}
    chunks = Path(ws, ".mind-mem", "sync", "chunks")
    first = tree_digest(str(chunks))
    assert run_mm(ws, "sync", "export")[1] and json.loads(run_mm(ws, "sync", "export")[1])["written"] == 0
    path = Path(ws, "decisions", "DECISIONS.md")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("Use PostgreSQL", "Use SQLite").replace("Billing ledger rows", "Ledger rows", 1), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("Status: active\nTags: billing\n", "Status: superseded\nTags: billing\n"), encoding="utf-8")
    result = json.loads(run_mm(ws, "sync", "export")[1])
    assert result["written"] == 1 and result["retired"] == 1
    after = tree_digest(str(chunks))
    assert all(after[name] == data for name, data in first.items())
    import hashlib

    assert all(hashlib.sha256(data).hexdigest() + ".json" == name for name, data in after.items())


def test_team_sync_import_stages_proposals_and_applies_nothing(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_mm(ws, "sync", "export")
    receiver = make_workspace(tmp_path / "recv", blocks=())
    decisions_before = Path(receiver, "decisions", "DECISIONS.md").read_bytes()
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    code, out, _ = run_mm(receiver, "sync", "import", "--dir", os.path.join(ws, ".mind-mem", "sync"))
    result = json.loads(out)
    assert code == 0 and result["staged"] == 3 and result["refused"] == 0
    signals = Path(receiver, "intelligence", "SIGNALS.md").read_text(encoding="utf-8")
    assert "Use PostgreSQL for the billing ledger." in signals and "team sync" in signals
    assert Path(receiver, "decisions", "DECISIONS.md").read_bytes() == decisions_before
    assert DQ not in signals


def test_team_sync_refuses_a_tampered_chunk(ws: str) -> None:
    run_mm(ws, "sync", "export")
    chunk = sorted(Path(ws, ".mind-mem", "sync", "chunks").glob("*.json"))[0]
    chunk.write_bytes(chunk.read_bytes().replace(b"billing", b"b1lling"))
    code, _, err = run_mm(ws, "sync", "export")
    assert code == 3 and "does not match" in err


@pytest.mark.parametrize("argv", [("tui", "--once"), ("sync", "export"), ("export", "--markdown", "VIEW")])
def test_every_door_refuses_while_the_switch_is_off(tmp_path: Path, argv: tuple[str, ...]) -> None:
    ws = make_workspace(tmp_path, enabled=False)
    before = tree_digest(ws)
    argv = tuple(str(tmp_path / "view") if a == "VIEW" else a for a in argv)
    code, out, err = run_mm(ws, *argv)
    assert code == 2 and out == "" and "v4.agent_ergonomics.enabled" in err
    assert tree_digest(ws) == before and not (tmp_path / "view").exists()


def test_the_plain_export_command_answers_the_same_with_the_switch_on(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path, enabled=False)
    off = run_mm(ws, "export")
    set_flag(ws, True)
    on = run_mm(ws, "export")
    assert off[:2] == on[:2]
    set_flag(ws, False)
    assert run_mm(ws, "export")[:2] == off[:2]
