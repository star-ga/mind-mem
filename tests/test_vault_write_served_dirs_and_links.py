"""Folders the product reads back, hidden folders, configured sources and linked root entries are store state.

A vault write is refused in ``categories/``, ``frames/``, ``guardrails/`` and
``mind/`` of a workspace (the files there are read back into an agent's
context), in any hidden folder directly under a workspace root (client
configuration lives there, and a client loads some of it as its rules), and at
a file that the workspace configuration names. An entry of the served root
that is a link is followed once: a target at or below the link's goal is
judged as the entry it came from. A vault folder with hidden folders of its
own, and a root folder that a link takes elsewhere but holds no store state,
are written as before.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, STAMP, _tree, _ws, note_sha

from mind_mem import agent_bridge, vault_target_guard

SERVED = ("categories", "frames", "guardrails", "mind")
CLIENT = (".gemini/settings.json", ".roo/system-prompt.md", ".github/copilot-instructions.md", ".cody/config.json", ".codium/ai-rules.md")


def _refused(out: str, rel: str) -> bool:
    return "vault write refused" in out and repr(rel) in out


@pytest.mark.parametrize("present", [True, False], ids=["present", "absent"])
@pytest.mark.parametrize("folder", SERVED)
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_folder_the_product_reads_back_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, folder: str, present: bool
) -> None:
    ws = _ws(tmp_path)
    rel = f"{folder}/NOTE.md"
    if present:
        (ws / folder).mkdir(exist_ok=True)
        (ws / rel).write_text("kept\n", encoding="utf-8")
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, ws, rel, present)
    assert rc != 0 and _refused(out, rel) and f"the store directory {folder!r}" in out, out
    assert _tree(ws) == before


@pytest.mark.parametrize("rel", [*CLIENT, ".zz_planted/x.md"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_hidden_folder_under_the_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str) -> None:
    ws = _ws(tmp_path)
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, ws, rel, True)
    assert rc != 0 and _refused(out, rel) and f"the hidden folder {rel.split('/')[0]!r}" in out, out
    assert _tree(ws) == before


@pytest.mark.parametrize("present", [True, False], ids=["present", "absent"])
@pytest.mark.parametrize("rel", ["policy/GR.md", "policy/FRAMES.md"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_file_the_configuration_names_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str, present: bool
) -> None:
    ws = _ws(tmp_path)
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["guardrails"] = {"sources": ["policy/GR.md"]}
    config["frames"] = {"frame_sources": ["./policy/FRAMES.md"]}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    if present:
        (ws / "policy").mkdir()
        (ws / rel).write_text("kept\n", encoding="utf-8")
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, ws, rel, present)
    assert rc != 0 and _refused(out, rel) and "a file that the workspace configuration names" in out, out
    assert _tree(ws) == before


def _link_out(ws: Path, tmp_path: Path, name: str) -> Path:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    goal = data / name.strip(".")
    source = ws / name
    if not source.exists():
        source.mkdir()
    shutil.move(str(source), str(goal))
    os.symlink(goal, source)
    return goal


@pytest.mark.parametrize("name", [".mind-mem-index", ".zz_hidden"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_hidden_root_folder_linked_out_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, name: str) -> None:
    ws = _ws(tmp_path)
    goal = _link_out(ws, tmp_path, name)
    before, outside = _tree(ws), _tree(goal.parent)
    rc, out = DOORS[door](monkeypatch, ws, goal, "NOTE.md", False)
    assert rc != 0 and "(reached through a link)" in out, out
    assert _tree(ws) == before and _tree(goal.parent) == outside


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_root_file_linked_out_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    shutil.move(str(ws / "MEMORY.md"), str(data / "MEMORY.md"))
    os.symlink(data / "MEMORY.md", ws / "MEMORY.md")
    before, outside = _tree(ws), _tree(data)
    rc, out = DOORS[door](monkeypatch, ws, data, "MEMORY.md", True)
    assert rc != 0 and "the root folder" in out and "(reached through a link)" in out, out
    assert _tree(ws) == before and _tree(data) == outside


@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_linked_folder_itself_as_the_target_is_refused_with_one_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    shutil.move(str(ws / "decisions"), str(data / "dec"))
    os.symlink(data / "dec", ws / "decisions")
    before = _tree(data)
    rc, out = DOORS[door](monkeypatch, ws, data, "dec", True)
    assert rc != 0 and "(reached through a link)" in out and "IsADirectoryError" not in out, out
    if door == "cli":
        assert out.count("ERROR:") == 1 and "Traceback" not in out
    assert _tree(data) == before


@pytest.mark.parametrize("rel", ["vault/x.md", "notes/x.md", "vault/.obsidian/x.md"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_vault_folder_under_the_root_is_written_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = _ws(tmp_path)
    vault = ws / rel.split("/")[0]
    vault.mkdir()
    rc, out = DOORS[door](monkeypatch, ws, vault, rel.split("/", 1)[1], False)
    assert rc == 0, out
    assert hashlib.sha256((ws / rel).read_bytes()).hexdigest() == note_sha()


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_plain_root_folder_linked_out_is_written_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = _ws(tmp_path)
    goal = _link_out(ws, tmp_path, "notes")
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, goal, "x.md", False)
    assert rc == 0, out
    assert hashlib.sha256((goal / "x.md").read_bytes()).hexdigest() == note_sha()
    assert _tree(ws) == before


def test_each_default_source_folder_is_store_state() -> None:
    from mind_mem.guardrails import DEFAULT_GUARDRAIL_FILES
    from mind_mem.task_frames import DEFAULT_DEAD_END_FILES, DEFAULT_FRAME_FILES

    for rel in (*DEFAULT_FRAME_FILES, *DEFAULT_DEAD_END_FILES, *DEFAULT_GUARDRAIL_FILES):
        assert rel.split("/", 1)[0].casefold() in vault_target_guard.STORE_ROOTS, rel


def test_each_client_path_under_a_workspace_is_refused(tmp_path: Path) -> None:
    from mind_mem import client_registry_data as registry

    ws = _ws(tmp_path)
    rows = [*registry.CORE_AGENTS, *registry.MORE_AGENTS, *registry.MANUAL_AGENTS]
    paths = sorted({r.path_tmpl for r in rows if r.path_tmpl.startswith("{ws}/")})
    assert paths
    written = []
    for tmpl in paths:
        rel = tmpl.removeprefix("{ws}/")
        try:
            vault_target_guard.refuse_store_target(os.path.realpath(ws / rel), rel, workspace=str(ws))
        except ValueError:
            continue
        written.append(rel)
    assert written == []


def test_a_served_root_that_cannot_be_listed_refuses_the_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    real = os.scandir

    def refuse(path: str) -> object:
        if not isinstance(path, int) and os.path.realpath(path) == os.path.realpath(ws):
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", refuse)
    with pytest.raises(ValueError, match="cannot be listed"):
        vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(tmp_path / "absent"))
