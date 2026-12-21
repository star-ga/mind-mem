"""A link anywhere in the store's own folders is followed once, and its goal is store state.

The store's folders are the real directories of a known workspace's root whose
name is a store directory or starts with ``.mind-mem``. Each real directory
below them is listed; a link found there is resolved once and never entered.
A vault target at or below the link's goal is refused with the cause of that
store folder. Every workspace the door knows is walked: each workspace above
the target and the one the door serves. A link below a folder that is not the
store's, and a link inside a folder that a store link leads to, are not
followed (two stated limits); a hard link is no link, and the write is a
rename, so the store file keeps its bytes.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, NOTE_SHA, STAMP, _tree, _ws

from mind_mem import agent_bridge, vault_target_guard
from mind_mem.init_workspace import init

KINDS = ("configured", "unconfigured")


def _served(tmp_path: Path, kind: str) -> Path:
    ws = _ws(tmp_path)
    if kind == "unconfigured":
        (ws / "mind-mem.json").unlink()
    return ws


def _link(source: Path, goal: Path, *, move: bool = True) -> Path:
    """Make *source* a link to *goal*, moving what was at *source* there first."""
    goal.parent.mkdir(parents=True, exist_ok=True)
    source.parent.mkdir(parents=True, exist_ok=True)
    if move and source.exists():
        shutil.move(str(source), str(goal))
    os.symlink(goal, source)
    return goal


def _store_file(ws: Path, rel: str) -> Path:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("kept by the store\n", encoding="utf-8")
    return path


def _refused(door: str, monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, overwrite: bool, roots: list[Path]) -> str:
    before = [_tree(r) for r in roots]
    rc, out = DOORS[door](monkeypatch, served, vault, rel, overwrite)
    assert rc != 0 and "(reached through a link)" in out and "vault write refused" in out, out
    assert "Traceback" not in out and "IsADirectoryError" not in out, out
    assert [_tree(r) for r in roots] == before
    return out


def _red_cell(tmp_path: Path, ws: Path, cell: str) -> tuple[Path, str, bool, str]:
    """(vault, relative path, overwrite, store folder) with the vault at the link's goal."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    if cell == "store-file":
        _link(ws / "decisions" / "DECISIONS.md", data / "DECISIONS.md")
        return data, "DECISIONS.md", True, "decisions"
    if cell == "store-file-renamed":
        _link(ws / "decisions" / "DECISIONS.md", data / "other.md")
        return data, "other.md", True, "decisions"
    if cell in ("archive-absent", "archive-present", "archive-itself"):
        (ws / "decisions" / "archive").mkdir()
        _link(ws / "decisions" / "archive", data / "arch")
        if cell == "archive-present":
            (data / "arch" / "NOTE.md").write_text("kept\n", encoding="utf-8")
        return data, "arch" if cell == "archive-itself" else "arch/NOTE.md", cell != "archive-absent", "decisions"
    if cell == "dangling":
        _link(ws / "decisions" / "NEW.md", data / "new.md", move=False)
        return data, "new.md", False, "decisions"
    if cell == "namespace":
        _store_file(ws, "agents/a1/decisions/DECISIONS.md")
        _link(ws / "agents" / "a1" / "decisions" / "DECISIONS.md", data / "A1.md")
        return data, "A1.md", True, "agents"
    if cell in ("tracked", "guardrails", "ledger"):
        rel = {"tracked": "maintenance/tracked/T.md", "guardrails": "guardrails/GR.md", "ledger": ".mind-mem-ledger/served.jsonl"}[cell]
        _store_file(ws, rel)
        _link(ws / rel, data / Path(rel).name)
        return data, Path(rel).name, True, rel.split("/")[0]
    if cell == "depth-6":
        _link(ws / "decisions" / "a" / "b" / "c" / "d" / "e" / "deep", data / "deep", move=False)
        (data / "deep").mkdir()
        return data, "deep/NOTE.md", False, "decisions"
    raise AssertionError(cell)


RED = (
    "store-file",
    "store-file-renamed",
    "archive-absent",
    "archive-present",
    "archive-itself",
    "dangling",
    "namespace",
    "tracked",
    "guardrails",
    "ledger",
    "depth-6",
)


@pytest.mark.parametrize("cell", RED)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_below_the_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, kind: str, cell: str) -> None:
    ws = _served(tmp_path, kind)
    vault, rel, overwrite, folder = _red_cell(tmp_path, ws, cell)
    out = _refused(door, monkeypatch, ws, vault, rel, overwrite, [ws, tmp_path / "data"])
    cause = f"the store state folder {folder!r}" if folder.startswith(".") else f"the store directory {folder!r}"
    assert cause in out, out
    if door == "cli":
        assert out.count("ERROR:") == 1, out


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_whose_goal_is_in_the_same_workspace_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    (ws / "notes" / "arch").mkdir(parents=True)
    (ws / "decisions" / "archive").mkdir()
    _link(ws / "decisions" / "archive", ws / "notes" / "arch")
    _refused(door, monkeypatch, ws, ws / "notes", "arch/NOTE.md", False, [ws])


@pytest.mark.parametrize("depth", ["first-level", "below"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_in_a_configured_workspace_that_is_not_served_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, depth: str
) -> None:
    served = _ws(tmp_path)
    other = tmp_path / "w2"
    init(str(other))
    (other / "notes").mkdir()
    if depth == "first-level":
        _link(other / "decisions", other / "notes" / "dec")
        rel = "dec/DECISIONS.md"
    else:
        (other / "decisions" / "archive").mkdir()
        _link(other / "decisions" / "archive", other / "notes" / "arch")
        rel = "arch/NOTE.md"
    _refused(door, monkeypatch, served, other / "notes", rel, True, [served, other])


def _written(door: str, monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, overwrite: bool = False) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    before = _tree(served)
    rc, out = DOORS[door](monkeypatch, served, vault, rel, overwrite)
    assert rc == 0, out
    assert hashlib.sha256((vault / rel).read_bytes()).hexdigest() == NOTE_SHA
    assert _tree(served) == before


@pytest.mark.parametrize("cell", ["no-link", "not-store-below", "other-goal", "sibling"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_vault_outside_the_store_links_is_written_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, cell: str
) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    rel = "x.md"
    if cell == "not-store-below":
        (data / "n").mkdir()
        _link(ws / "notes" / "sub", data / "n", move=False)
        rel = "n/x.md"
    elif cell in ("other-goal", "sibling"):
        (ws / "decisions" / "archive").mkdir()
        _link(ws / "decisions" / "archive", data / ("other" if cell == "other-goal" else "arch"))
        (data / ("arch" if cell == "other-goal" else "arch2")).mkdir()
        rel = "arch/x.md" if cell == "other-goal" else "arch2/x.md"
    _written(door, monkeypatch, ws, data, rel)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_hard_link_of_a_store_file_is_written_and_the_store_file_keeps_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = _ws(tmp_path)
    store = ws / "decisions" / "DECISIONS.md"
    store_bytes = store.read_bytes()
    vault = tmp_path / "vault"
    vault.mkdir()
    os.link(store, vault / "D.md")
    rc, out = DOORS[door](monkeypatch, ws, vault, "D.md", True)
    assert rc == 0, out
    assert store.read_bytes() == store_bytes
    assert hashlib.sha256((vault / "D.md").read_bytes()).hexdigest() == NOTE_SHA


@pytest.mark.parametrize("door", sorted(DOORS))
def test_limit_a_link_below_a_hidden_folder_that_is_not_the_store_s_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "wf").mkdir(parents=True)
    _link(ws / ".github" / "workflows", data / "wf", move=False)
    _written(door, monkeypatch, ws, data, "wf/x.md")


@pytest.mark.parametrize("door", sorted(DOORS))
def test_limit_a_link_inside_a_folder_that_a_store_link_leads_to_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    ws = _ws(tmp_path)
    data, data2 = tmp_path / "data", tmp_path / "data2"
    (data / "arch").mkdir(parents=True)
    (data2 / "x").mkdir(parents=True)
    (ws / "decisions" / "archive").mkdir()
    _link(ws / "decisions" / "archive", data / "arch")
    _link(data / "arch" / "sub", data2 / "x", move=False)
    _written(door, monkeypatch, ws, data2, "x/n.md")


def _walked(ws: Path) -> int:
    """The real directories the walk lists: store folders at the root and each real directory below them."""
    count = 0
    for top in ws.iterdir():
        name = top.name.casefold()
        if top.is_symlink() or not top.is_dir():
            continue
        if name in vault_target_guard.STORE_ROOTS or name.startswith(".mind-mem"):
            count += 1 + sum(1 for p in top.rglob("*") if p.is_dir() and not p.is_symlink())
    return count


def _listings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = os.scandir

    def counted(path: str) -> object:
        seen.append(str(path))
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", counted)
    return seen


@pytest.mark.parametrize("layout", ["init", "lived-in"])
def test_one_outside_write_lists_the_root_and_each_walked_directory_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    ws = _ws(tmp_path)
    if layout == "lived-in":
        for rel in ("decisions/archive/2026", "agents/a1/decisions", "maintenance/tracked/x", ".mind-mem-ledger"):
            (ws / rel).mkdir(parents=True, exist_ok=True)
        (tmp_path / "elsewhere").mkdir()
        os.symlink(tmp_path / "elsewhere", ws / "decisions" / "archive" / "out")
    vault = tmp_path / "vault"
    vault.mkdir()
    expected = 1 + _walked(ws)
    seen = _listings(monkeypatch)
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    first = list(seen)
    seen.clear()
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=None)
    none = list(seen)
    monkeypatch.undo()
    assert len(first) == expected and len(set(first)) == len(first), first
    assert none == []


def test_a_store_link_that_points_back_into_its_folder_ends(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    os.symlink("../decisions", ws / "decisions" / "loop")
    vault = tmp_path / "vault"
    vault.mkdir()
    start = time.monotonic()
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    assert time.monotonic() - start < 10


def test_a_store_folder_that_cannot_be_listed_refuses_the_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    (ws / "decisions" / "locked").mkdir()
    vault = tmp_path / "vault"
    vault.mkdir()
    real = os.scandir

    def refuse(path: str) -> object:
        if os.path.realpath(path) == os.path.realpath(ws / "decisions" / "locked"):
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", refuse)
    with pytest.raises(ValueError, match="cannot be listed"):
        vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="mode 000 does not stop the root user")
def test_a_store_folder_with_mode_000_refuses_the_write(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    locked = ws / "decisions" / "locked"
    locked.mkdir()
    vault = tmp_path / "vault"
    vault.mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(ValueError, match="cannot be listed"):
            vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    finally:
        locked.chmod(0o700)


def test_a_store_folder_gone_when_the_walk_reaches_it_gives_no_cause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    real = os.scandir

    def gone(path: str) -> object:
        if os.path.realpath(path) == os.path.realpath(ws / "decisions"):
            raise FileNotFoundError(2, "gone")
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", gone)
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
