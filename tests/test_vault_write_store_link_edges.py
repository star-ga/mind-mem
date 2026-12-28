"""The edges of the store link walk: a goal at the file system root, hidden and chained links, file goals, errors, cost.

A store link whose goal is the root folder of the file system makes every path
below it a path of the store, so a target anywhere is refused and the root is
never listed. The goal of a hidden link is entered like any other. A root
store link whose goal runs through another link is resolved to its real path.
A root store link to a file is judged and not listed. Every listing error of
a goal but "gone" refuses. The walk makes one stat per link it enters a goal
for and none for a store with no link, and each real directory is listed once
per write, across workspaces too.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from test_vault_write_store_folder_links import _link, _listings, _walked, _written
from test_vault_write_store_link_hops import _refused, _snap
from test_vault_write_store_target import DOORS, _ws

from mind_mem import vault_target_guard
from mind_mem.init_workspace import init


def _no_listing_of_the_root(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []
    real = os.scandir

    def guarded(path: str) -> object:
        if not isinstance(path, int) and os.path.realpath(path) == os.path.realpath(os.sep):
            asked.append(str(path))
            return real(os.path.join(os.path.dirname(__file__), "fixtures", "empty-dir-that-does-not-exist"))
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", guarded)
    return asked


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_link_to_the_file_system_root_refuses_every_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    (ws / "decisions" / "up").symlink_to(os.sep)
    (tmp_path / "data").mkdir()
    asked = _no_listing_of_the_root(monkeypatch)
    _refused(door, monkeypatch, ws, tmp_path / "data", "n.md", False, "decisions", tmp_path)
    assert asked == []  # judged at the link: the root is never listed


def test_the_goal_prefix_holds_for_the_file_system_root() -> None:
    root = os.path.realpath(os.sep)
    target = os.path.join(root, "a", "b.md")
    assert vault_target_guard._goal_cause("/w", "decisions/up", root, target) == "the store directory 'decisions' (reached through a link)"
    assert vault_target_guard._goal_cause("/w", "decisions/up", os.path.join(root, "a"), os.path.join(root, "ab.md")) is None
    assert vault_target_guard._workspaces_above(target, root)[-1:] == [root]  # a served workspace at the root


def _hidden_goal(tmp_path: Path, ws: Path) -> tuple[Path, str]:
    data, data2 = tmp_path / "data", tmp_path / "data2"
    (data / "a").mkdir(parents=True)
    (data2 / "x").mkdir(parents=True)
    _link(ws / "decisions" / ".a", data / "a", move=False)
    _link(data / "a" / "sub", data2 / "x", move=False)
    return data2, "x/n.md"


def _chained_root_link(tmp_path: Path, ws: Path) -> tuple[Path, str]:
    data = tmp_path / "data"
    data.mkdir()
    os.rename(ws / "decisions", data / "dec")
    (tmp_path / "alias").symlink_to(data)
    (ws / "decisions").symlink_to(tmp_path / "alias" / "dec")
    return data, "dec/n.md"


@pytest.mark.parametrize("case", ["hidden link goal", "root link through a link"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_hidden_or_chained_store_link_is_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, case: str) -> None:
    ws = _ws(tmp_path)
    vault, rel = (_hidden_goal if case == "hidden link goal" else _chained_root_link)(tmp_path, ws)
    _refused(door, monkeypatch, ws, vault, rel, False, "decisions", tmp_path)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_root_store_link_to_a_file_is_judged_and_not_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "s.json").write_text("{}", encoding="utf-8")
    (ws / ".mind-mem-state.json").symlink_to(tmp_path / "data" / "s.json")
    (tmp_path / "data3").mkdir()
    _written(door, monkeypatch, ws, tmp_path / "data3", "n.md")


@pytest.mark.parametrize("code", [errno.EIO, errno.ELOOP, errno.ENOTDIR, errno.EACCES], ids=["EIO", "ELOOP", "ENOTDIR", "EACCES"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_each_listing_error_of_a_goal_but_gone_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, code: int) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    (data / "arch" / "inner").mkdir(parents=True)
    _link(ws / "decisions" / "archive", data / "arch", move=False)
    (tmp_path / "vault").mkdir()
    real = os.scandir

    def failing(path: str) -> object:
        if not isinstance(path, int) and os.path.realpath(path) == os.path.realpath(data / "arch" / "inner"):
            raise OSError(code, os.strerror(code))
        return real(path)

    monkeypatch.setattr(vault_target_guard.os, "scandir", failing)
    before = _snap(tmp_path)
    rc, out = DOORS[door](monkeypatch, ws, tmp_path / "vault", "n.md", False)
    assert rc != 0 and "cannot be listed" in out, out
    assert _snap(tmp_path) == before


def _stats(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = os.stat

    def counted(path: object, *args: object, **kwargs: object) -> os.stat_result:
        seen.append(str(path))
        return real(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", counted)
    return seen


@pytest.mark.parametrize("layout", ["no link", "root link with no store name", "one store link"])
def test_the_walk_makes_one_stat_per_link_it_may_enter_and_none_without_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    ws = _ws(tmp_path)
    (tmp_path / "data" / "a").mkdir(parents=True)
    if layout == "root link with no store name":
        _link(ws / "notes", tmp_path / "data", move=False)
    elif layout == "one store link":
        _link(ws / "decisions" / "archive", tmp_path / "data", move=False)
    real = os.path.realpath(ws)
    seen = _stats(monkeypatch)
    vault_target_guard._linked_store_cause(os.path.realpath(tmp_path / "vault" / "x.md"), [real])
    monkeypatch.undo()
    expected = 1 if layout == "one store link" else 0
    # Windows from 3.12 answers os.path.isdir without os.stat, so there it is at most the count.
    assert len(seen) == expected if os.name == "posix" else len(seen) <= expected, seen


@pytest.mark.parametrize("shape", ["two workspaces, one goal", "two root store links, one goal"])
def test_each_real_directory_is_listed_once_per_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str) -> None:
    data = tmp_path / "data" / "arch"
    data.mkdir(parents=True)
    if shape == "two workspaces, one goal":
        outer = tmp_path / "outer"
        init(str(outer))
        ws = _ws(outer)
        _link(outer / "decisions" / "archive", data, move=False)
        _link(ws / "decisions" / "archive", data, move=False)
        vault = ws / "notes"
        vault.mkdir()
        roots = [ws, outer]
    else:
        ws = _ws(tmp_path)
        os.rename(ws / "tasks", data / "t")  # tasks and memory become links to one folder
        (ws / "tasks").symlink_to(data)
        os.rename(ws / "memory", tmp_path / "data" / "memory")
        (ws / "memory").symlink_to(data)
        vault = tmp_path / "vault"
        vault.mkdir()
        roots = [ws]
    seen = _listings(monkeypatch)
    vault_target_guard.refuse_store_target(str(vault / "x.md"), "x.md", workspace=str(ws))
    monkeypatch.undo()
    real = [os.path.realpath(p) for p in seen]
    assert real.count(os.path.realpath(data)) == 1, seen
    assert len(seen) == len(roots) + sum(_walked(r) for r in roots) + sum(1 for _ in os.walk(data)), seen
