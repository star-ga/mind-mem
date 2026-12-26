"""Each branch of the vault target guard has a cell that needs it.

The CLI standing in a configured workspace serves it, so a store folder that
the workspace links out is refused there with no variable set. The configured
file rule reads the nearest workspace's configuration, not a farther one. The
served root's listing checks every link entry, not only the first one. The
temporary file is made with ``O_EXCL``, so a file planted at its name is never
opened and the store file it shares an inode with keeps its bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from test_vault_write_cli_workspace_and_note_file import _cli_in
from test_vault_write_store_target import DOORS, _tree, _ws

from mind_mem import vault_target_guard
from mind_mem.init_workspace import init


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_cli_standing_in_a_configured_workspace_refuses_its_linked_store_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    shutil.move(str(ws / "decisions"), str(data / "dec"))
    os.symlink(data / "dec", ws / "decisions")
    before, outside = _tree(ws), _tree(data)
    rc, out = _cli_in(monkeypatch, ws, data, "dec/DECISIONS.md", overwrite=True)
    assert rc != 0 and "the store directory 'decisions' (reached through a link)" in out, out
    assert _tree(ws) == before and _tree(data) == outside


@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_configured_file_rule_reads_the_nearest_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "mind-mem.json").write_text("{}", encoding="utf-8")
    ws = _ws(outer)
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {})["guardrails"] = {"sources": ["policy/GR.md"]}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / "policy").mkdir()
    (ws / "policy" / "GR.md").write_text("kept\n", encoding="utf-8")
    before = _tree(outer)
    rc, out = DOORS[door](monkeypatch, ws, ws, "policy/GR.md", True)
    assert rc != 0 and "a file that the workspace configuration names" in out, out
    assert _tree(outer) == before


@pytest.mark.parametrize("door", sorted(DOORS))
def test_every_link_entry_of_the_served_root_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("aa", "bb", "cc", "notes", "zz"):
        (data / name).mkdir()
        os.symlink(data / name, ws / name)
    shutil.move(str(ws / "decisions"), str(data / "dec"))
    os.symlink(data / "dec", ws / "decisions")
    real = os.scandir

    class _Sorted(list):  # a listing in name order that works as the context manager pathlib also asks for
        def __enter__(self) -> _Sorted:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def sorted_listing(path: str) -> _Sorted:
        with real(path) as it:
            return _Sorted(sorted(it, key=lambda entry: entry.name))

    monkeypatch.setattr(vault_target_guard.os, "scandir", sorted_listing)
    before, outside = _tree(ws), _tree(data)
    rc, out = DOORS[door](monkeypatch, ws, data, "dec/DECISIONS.md", True)
    assert rc != 0 and "the store directory 'decisions' (reached through a link)" in out, out
    assert _tree(ws) == before and _tree(data) == outside


def test_a_file_planted_at_the_temporary_name_is_never_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    store = ws / "decisions" / "DECISIONS.md"
    store_sha = _sha(store)
    vault = tmp_path / "vault"
    vault.mkdir()
    planted = vault / f".mm-{'a' * 16}.tmp"
    os.link(store, planted)
    names = iter(["a" * 16, "b" * 16])
    monkeypatch.setattr(vault_target_guard.secrets, "token_hex", lambda _n: next(names))
    vault_target_guard.write_note(str(vault / "note.md"), "a note\n")
    assert _sha(store) == store_sha and _sha(planted) == store_sha
    assert (vault / "note.md").read_text(encoding="utf-8") == "a note\n"
    assert sorted(p.name for p in vault.iterdir()) == [planted.name, "note.md"]


@pytest.mark.skipif(os.sep != "/", reason="a backslash is a separator where it is the system's separator")
@pytest.mark.parametrize("rel", ["zz\\x.md", "notes\\x.md"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_root_file_whose_name_holds_a_backslash_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, rel: str) -> None:
    ws = _ws(tmp_path)
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, ws, rel, False)
    assert rc != 0 and "the root folder" in out and "vault write refused" in out, out
    assert _tree(ws) == before and not (ws / rel).exists()


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_vault_beside_the_workspace_whose_name_starts_with_its_name_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    from test_vault_write_store_folder_links import _written

    ws = _ws(tmp_path)
    beside = tmp_path / "ws-notes"
    beside.mkdir()
    _written(door, monkeypatch, ws, beside, "x.md")


def test_the_temporary_file_of_a_note_has_a_hidden_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    real = os.replace

    def replace(src: str, dst: str) -> None:
        seen.append(sorted(os.listdir(os.path.dirname(dst))))
        real(src, dst)

    monkeypatch.setattr(vault_target_guard.os, "replace", replace)
    vault_target_guard.write_note(str(tmp_path / "n.md"), "a note\n")
    monkeypatch.undo()
    assert len(seen) == 1 and len(seen[0]) == 1, seen
    name = seen[0][0]  # hidden, random, short, and holding no part of the note's name
    assert name.startswith(".mm-") and name.endswith(".tmp") and len(name) == 24 and "n.md" not in name, seen
    assert sorted(os.listdir(tmp_path)) == ["n.md"]
