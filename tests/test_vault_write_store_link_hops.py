"""A link in a store folder is followed, and each folder it leads to is searched the same way.

The walk enters the goal of each store link, at each hop, wherever the goal
lies: inside the workspace, outside every known workspace, or above the store
folder. A target at or below any goal it reaches is refused with the cause of
the store folder the walk started from. A set of real paths ends the walk, so
a loop of links ends, and each real directory is listed once per write. The
goal of a root link with no store name is judged and not entered.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from test_vault_write_store_folder_links import _link, _listings, _walked, _written
from test_vault_write_store_target import DOORS, _ws

from mind_mem import vault_target_guard
from mind_mem.init_workspace import init


def _snap(root: Path) -> dict[str, str]:
    """Each entry under *root*, links not followed: a directory, a link and its goal, or a file and its bytes."""
    out = {}
    for base, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(base) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                out[rel] = "-> " + os.readlink(path)
            elif path.is_dir():
                out[rel] = "dir"
            else:
                out[rel] = path.read_bytes().hex()
    return out


def _chain(tmp_path: Path, start: Path, hops: int) -> Path:
    """Link *start* to ``d1/g``, ``d1/g/s`` to ``d2/g`` and so on; return the last goal."""
    goal = start
    for n in range(1, hops + 1):
        nxt = tmp_path / f"d{n}" / "g"
        nxt.mkdir(parents=True)
        _link(goal if n == 1 else goal / "s", nxt, move=False)
        goal = nxt
    return goal


def _case(tmp_path: Path, ws: Path, case: str) -> tuple[Path, str, bool, str]:
    """(vault, relative path, overwrite, store folder of the cause)."""
    data, data2 = tmp_path / "data", tmp_path / "data2"
    (data2 / "x").mkdir(parents=True, exist_ok=True)
    if case in ("R1", "R1-overwrite", "R4", "R5", "R5-dangling", "R6", "R10", "R11"):
        (data / "arch").mkdir(parents=True)
        _link(ws / "decisions" / "archive", data / "arch", move=False)
        inner = {"R4": data / "arch" / "p" / "q" / "r" / "s" / "sub", "R11": data / "arch" / ".sub"}.get(case, data / "arch" / "sub")
        if case in ("R5", "R5-dangling"):
            if case == "R5":
                (data2 / "N.md").write_text("kept\n", encoding="utf-8")
            _link(data / "arch" / "N.md", data2 / "N.md", move=False)
            return data2, "N.md", case == "R5", "decisions"
        if case == "R10":
            (tmp_path / "alias").symlink_to(data2)
            inner.symlink_to(tmp_path / "alias" / "x")
        else:
            _link(inner, data2 / "x", move=False)
        if case == "R1-overwrite":
            (data2 / "x" / "n.md").write_text("kept\n", encoding="utf-8")
        return data2, "x" if case == "R6" else "x/n.md", case == "R1-overwrite", "decisions"
    if case == "R2":
        data.mkdir()
        _link(ws / "decisions", data / "dec")
        _link(data / "dec" / "x", data2 / "x", move=False)
        return data2, "x/n.md", False, "decisions"
    if case == "R3":
        (ws / "decisions" / "archive").parent.mkdir(exist_ok=True)
        last = _chain(tmp_path, ws / "decisions" / "archive", 4)
        return last.parent, "g/n.md", False, "decisions"
    if case == "R7":
        (ws / "notes" / "arch").mkdir(parents=True)
        (ws / "notes" / "x").mkdir()
        _link(ws / "decisions" / "archive", ws / "notes" / "arch", move=False)
        _link(ws / "notes" / "arch" / "sub", ws / "notes" / "x", move=False)
        return ws / "notes", "x/n.md", False, "decisions"
    if case == "R8":
        (data / "n").mkdir(parents=True)
        (ws / "decisions" / "up").symlink_to(ws)
        _link(ws / "notes" / "sub", data / "n", move=False)
        return data, "n/x.md", False, "decisions"
    if case == "R9":
        (data / "ch").mkdir(parents=True)
        (data2 / "c").mkdir()
        _link(ws / ".mind-mem-ledger" / "chain", data / "ch", move=False)
        _link(data / "ch" / "sub", data2 / "c", move=False)
        return data2, "c/n.md", False, ".mind-mem-ledger"
    raise AssertionError(case)


def _refused(
    door: str, monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, overwrite: bool, folder: str, root: Path
) -> None:
    before = _snap(root)
    rc, out = DOORS[door](monkeypatch, served, vault, rel, overwrite)
    cause = f"the store state folder {folder!r}" if folder.startswith(".") else f"the store directory {folder!r}"
    assert rc != 0 and "vault write refused" in out and f"{cause} (reached through a link)" in out, out
    assert "Traceback" not in out, out
    if door == "cli":
        assert out.count("ERROR:") == 1, out
    assert _snap(root) == before


HOPS = ("R1", "R1-overwrite", "R2", "R3", "R4", "R5", "R5-dangling", "R6", "R7", "R8", "R9", "R10", "R11")


@pytest.mark.parametrize("case", HOPS)
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_target_that_a_second_hop_reaches_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, case: str) -> None:
    ws = _ws(tmp_path)
    vault, rel, overwrite, folder = _case(tmp_path, ws, case)
    _refused(door, monkeypatch, ws, vault, rel, overwrite, folder, tmp_path)


@pytest.mark.parametrize("case", ["R1", "R2"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_second_hop_of_a_served_workspace_with_no_configuration_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, case: str
) -> None:
    ws = _ws(tmp_path)
    (ws / "mind-mem.json").unlink()
    vault, rel, overwrite, folder = _case(tmp_path, ws, case)
    _refused(door, monkeypatch, ws, vault, rel, overwrite, folder, tmp_path)


@pytest.mark.parametrize("where", ["configured-not-served", "farther"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_second_hop_of_another_known_workspace_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, where: str) -> None:
    served = _ws(tmp_path)
    other = tmp_path / "w2"
    init(str(other))
    inner = other / "notes" / "inner"
    if where == "farther":
        init(str(inner))  # the nearest workspace above the target has no link
    notes = inner / "notes" if where == "farther" else other / "notes"
    (notes / "arch").mkdir(parents=True)
    (notes / "x").mkdir()
    _link(other / "decisions" / "archive", notes / "arch", move=False)
    _link(notes / "arch" / "sub", notes / "x", move=False)
    _refused(door, monkeypatch, served, notes, "x/n.md", False, "decisions", tmp_path)


def _positive(tmp_path: Path, ws: Path, case: str) -> tuple[Path, str]:
    data, data2 = tmp_path / "data", tmp_path / "data2"
    (data2 / "x").mkdir(parents=True)
    if case == "P5":
        (tmp_path / "data3").mkdir()
        data.mkdir()
        _link(ws / "decisions" / "DECISIONS.md", data / "D.md")
        return tmp_path / "data3", "n.md"
    if case == "P4":
        (data / "notes").mkdir(parents=True)
        _link(ws / "notes", data / "notes", move=False)
        _link(data / "notes" / "sub", data2 / "x", move=False)
        return data2, "x/n.md"
    (data / "arch").mkdir(parents=True)
    _link(ws / "decisions" / "archive", data / "arch", move=False)
    if case == "P1":
        (tmp_path / "vault").mkdir()
        return tmp_path / "vault", "n.md"
    _link(data / "arch" / "sub", data2 / "x", move=False)
    (data2 / "x2").mkdir()
    (data2 / "y").mkdir()
    return data2, "x2/n.md" if case == "P2" else "y/n.md"


@pytest.mark.parametrize("case", ["P1", "P2", "P3", "P4", "P5"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_vault_that_no_store_link_reaches_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, case: str) -> None:
    ws = _ws(tmp_path)
    vault, rel = _positive(tmp_path, ws, case)
    _written(door, monkeypatch, ws, vault, rel)


def _real_dirs(*tops: Path) -> int:
    seen = set()
    for top in tops:
        for base, dirs, _files in os.walk(top):
            seen.add(os.path.realpath(base))
            dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(base, d))]
    return len(seen)


@pytest.mark.parametrize("shape", ["self", "each-other", "parent", "back-into-its-folder"])
def test_a_loop_of_links_ends_and_lists_each_real_directory_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    tops: list[Path] = []
    if shape == "back-into-its-folder":
        os.symlink("../decisions", ws / "decisions" / "loop")
    else:
        (data / "a").mkdir(parents=True)
        _link(ws / "decisions" / "archive", data / "a", move=False)
        if shape == "self":
            (data / "a" / "self").symlink_to(data / "a")
            tops = [data / "a"]
        elif shape == "each-other":
            (data / "b").mkdir()
            (data / "a" / "b").symlink_to(data / "b")
            (data / "b" / "a").symlink_to(data / "a")
            tops = [data / "a", data / "b"]
        else:
            (data / "a" / "up").symlink_to(data)
            tops = [data]
    vault = tmp_path / "vault"
    vault.mkdir()
    expected = 1 + _walked(ws) + (_real_dirs(*tops) if tops else 0)
    seen = _listings(monkeypatch)
    start = time.monotonic()
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    elapsed = time.monotonic() - start
    monkeypatch.undo()
    assert elapsed < 10
    assert len(seen) == expected and len({os.path.realpath(p) for p in seen}) == len(seen), seen


def test_a_linked_store_lists_each_goal_directory_once_and_two_links_to_one_goal_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path)
    data, data2 = tmp_path / "data", tmp_path / "data2"
    for rel in ("arch/a", "arch/b/c"):
        (data / rel).mkdir(parents=True)
    (data2 / "x" / "y").mkdir(parents=True)
    _link(ws / "decisions" / "archive", data / "arch", move=False)
    _link(ws / "tasks" / "archive", data / "arch", move=False)  # a second link to the same goal
    _link(data / "arch" / "sub", data2 / "x", move=False)
    vault = tmp_path / "vault"
    vault.mkdir()
    seen = _listings(monkeypatch)
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    monkeypatch.undo()
    assert len(seen) == 1 + _walked(ws) + _real_dirs(data / "arch", data2 / "x"), seen  # 1 + D + G


def test_a_goal_that_cannot_be_listed_refuses_the_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "arch" / "locked").mkdir(parents=True)
    _link(ws / "decisions" / "archive", data / "arch", move=False)
    vault = tmp_path / "vault"
    vault.mkdir()
    real = os.scandir

    def refuse(path: str) -> object:
        if not isinstance(path, int) and os.path.realpath(path) == os.path.realpath(data / "arch" / "locked"):
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", refuse)
    with pytest.raises(ValueError, match="cannot be listed"):
        vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="mode 000 does not stop the root user")
def test_a_goal_folder_with_mode_000_refuses_the_write(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    locked = tmp_path / "data" / "arch" / "locked"
    locked.mkdir(parents=True)
    _link(ws / "decisions" / "archive", tmp_path / "data" / "arch", move=False)
    (tmp_path / "vault").mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(ValueError, match="cannot be listed"):
            vault_target_guard.refuse_store_target(str(tmp_path / "vault" / "x.md"), "x.md", workspace=str(ws))
    finally:
        locked.chmod(0o700)


def test_a_dangling_store_link_with_the_vault_elsewhere_writes(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    (ws / "decisions" / "gone").symlink_to(tmp_path / "nowhere")
    (tmp_path / "vault").mkdir()
    vault_target_guard.refuse_store_target(str(tmp_path / "vault" / "x.md"), "x.md", workspace=str(ws))


def test_a_root_link_with_no_store_name_is_judged_and_not_entered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    (tmp_path / "data" / "notes" / "a" / "b").mkdir(parents=True)
    _link(ws / "notes", tmp_path / "data" / "notes", move=False)
    vault = tmp_path / "vault"
    vault.mkdir()
    seen = _listings(monkeypatch)
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    monkeypatch.undo()
    assert len(seen) == 1 + _walked(ws), seen  # 1 + D: its goal is not listed
