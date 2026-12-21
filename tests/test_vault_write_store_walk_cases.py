"""Each part of the store folder walk has a cell that needs it.

The walk covers every workspace the door knows, not only the nearest one.
Store folder names are compared case-folded. A link's goal is resolved with
``realpath``, so a goal reached through a second link is still found. A hidden
entry inside a store folder is checked like any other. A store folder that is
itself a link at the root is resolved, never entered: a link inside its goal
is not followed (a stated limit).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, NOTE_SHA, STAMP, _tree, _ws

from mind_mem import agent_bridge
from mind_mem.init_workspace import init


def _refused(door: str, monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, roots: list[Path]) -> None:
    before = [_tree(r) for r in roots]
    rc, out = DOORS[door](monkeypatch, served, vault, rel, True)
    assert rc != 0 and "(reached through a link)" in out and "vault write refused" in out, out
    assert [_tree(r) for r in roots] == before


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_of_a_farther_workspace_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    outer = tmp_path / "outer"
    init(str(outer))
    ws = _ws(outer)
    (ws / "notes" / "arch").mkdir(parents=True)
    (outer / "decisions" / "archive").symlink_to(ws / "notes" / "arch")
    _refused(door, monkeypatch, ws, ws / "notes", "arch/NOTE.md", [outer])


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_folder_name_in_another_case_is_walked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "arch").mkdir(parents=True)
    os.rename(ws / "decisions", ws / "DECISIONS")
    (ws / "DECISIONS" / "archive").symlink_to(data / "arch")
    _refused(door, monkeypatch, ws, data, "arch/NOTE.md", [ws, data])


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_whose_goal_goes_through_another_link_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "arch").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(data)
    (ws / "decisions" / "archive").symlink_to(tmp_path / "alias" / "arch")
    _refused(door, monkeypatch, ws, data, "arch/NOTE.md", [ws, data])


@pytest.mark.parametrize("entry", [".mind-mem-ledger/.chain", "decisions/.archive"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_hidden_link_inside_a_store_folder_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, entry: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "ch").mkdir(parents=True)
    (ws / entry).parent.mkdir(exist_ok=True)
    (ws / entry).symlink_to(data / "ch")
    _refused(door, monkeypatch, ws, data, "ch/served.jsonl", [ws, data])


@pytest.mark.parametrize("door", sorted(DOORS))
def test_limit_a_root_store_link_is_resolved_and_never_entered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = _ws(tmp_path)
    data, data2 = tmp_path / "data", tmp_path / "data2"
    data.mkdir()
    (data2 / "x").mkdir(parents=True)
    shutil.move(str(ws / "decisions"), str(data / "dec"))
    (ws / "decisions").symlink_to(data / "dec")
    (data / "dec" / "x").symlink_to(data2 / "x")
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, data2, "x/n.md", False)
    assert rc == 0, out
    assert hashlib.sha256((data2 / "x" / "n.md").read_bytes()).hexdigest() == NOTE_SHA
    assert _tree(ws) == before
