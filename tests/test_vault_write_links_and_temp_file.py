"""A vault write follows no planted link, and a store folder linked out is still the store.

The note is written through a temporary file with a random name in the target
folder, so a link or a hard link planted at ``<note>.tmp`` or at the random
name itself is never opened and the store file it points at is unchanged. A store folder of the served
workspace that is a link to a folder elsewhere is still that workspace's
store: a vault whose root holds that folder cannot write into it. The served
workspace is resolved, so a served path that is itself a link is seen, and it
is checked also when a configuration file is found above the target.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, _tree, _ws


def _sha(path: Path) -> bytes:
    return path.read_bytes()


@pytest.mark.parametrize("planted", ["symlink", "hardlink"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_link_planted_at_the_temporary_name_is_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, planted: str
) -> None:
    ws = _ws(tmp_path)
    store_file = ws / "decisions" / "DECISIONS.md"
    before = store_file.read_bytes()
    vault = tmp_path / "vault"
    vault.mkdir()
    from mind_mem import vault_target_guard

    trap, forced = vault / "note.md.tmp", vault / f".mm-{'a' * 16}.tmp"
    for path in (trap, forced):
        (os.symlink if planted == "symlink" else os.link)(store_file, path)
    names = iter(["a" * 16, "b" * 16])  # the first random name is the planted one
    monkeypatch.setattr(vault_target_guard.secrets, "token_hex", lambda _n: next(names))
    rc, out = DOORS[door](monkeypatch, ws, vault, "note.md", False)
    assert rc == 0, out
    assert store_file.read_bytes() == before
    assert (vault / "note.md").read_text(encoding="utf-8").startswith("---")
    for path in (trap, forced):
        assert path.is_symlink() if planted == "symlink" else os.path.samefile(path, store_file)
    assert sorted(p.name for p in vault.iterdir()) == sorted([forced.name, "note.md", "note.md.tmp"])  # no temporary file is left


def test_a_failed_write_leaves_no_temporary_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import vault_target_guard

    folder = tmp_path / "vault"
    folder.mkdir()

    def _fail(*_a: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(vault_target_guard.os, "replace", _fail)
    with pytest.raises(OSError, match="disk full"):
        vault_target_guard.write_note(str(folder / "note.md"), "text")
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_folder_linked_out_of_the_workspace_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    shutil.move(str(ws / "decisions"), str(data / "dec"))
    os.symlink(data / "dec", ws / "decisions")
    before, outside = _tree(ws), _tree(data)
    rc, out = DOORS[door](monkeypatch, ws, data, "dec/DECISIONS.md", True)
    assert rc != 0 and "vault write refused" in out and "'decisions' (reached through a link)" in out, out
    assert _tree(ws) == before and _tree(data) == outside


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_served_path_that_is_a_link_is_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    (ws / "mind-mem.json").unlink()
    alias = tmp_path / "alias"
    os.symlink(ws, alias)
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, alias, ws, "decisions/X.md", False)
    assert rc != 0 and "vault write refused" in out, out
    assert _tree(ws) == before


@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_served_workspace_counts_when_a_configuration_is_found_above(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "mind-mem.json").write_text("{}", encoding="utf-8")
    ws = _ws(outer)  # outer/ws
    (ws / "mind-mem.json").unlink()
    before = _tree(outer)
    rc, out = DOORS[door](monkeypatch, ws, outer, "ws/decisions/DECISIONS.md", True)
    assert rc != 0 and "vault write refused" in out, out
    assert _tree(outer) == before
