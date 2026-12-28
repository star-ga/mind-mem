# Copyright 2026 STARGA, Inc.
"""A restore writes only what a backup holds: the folders of ``BACKUP_DIRS`` and the files of ``BACKUP_FILES``."""

from __future__ import annotations

import io
import json
import os
import pathlib
import tarfile

import pytest

from mind_mem.backup_restore import BACKUP_FILES, backup_workspace, restore_workspace
from mind_mem.corpus_registry import BACKUP_DIRS
from mind_mem.init_workspace import init

#: Names that no backup of ours writes, one for each kind of place.
OTHER = ("maintenance/validate.sh", ".git/config", "Makefile", "scripts/x.py", ".spec_binding.json", "decisions.md")
BLOCK = "[D-20260101-001]\nStatement: a restored line\nStatus: active\n"


def _archive(path: pathlib.Path, members: dict[str, str]) -> str:
    with tarfile.open(path, "w:gz") as tar:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return str(path)


def _ready(folder: pathlib.Path) -> pathlib.Path:
    init(str(folder))
    return folder


@pytest.mark.parametrize("prepared", [False, True], ids=["an empty folder", "a workspace"])
def test_a_member_that_no_backup_holds_is_blocked(tmp_path: pathlib.Path, prepared: bool) -> None:
    ws = tmp_path / "ws"
    if prepared:
        _ready(ws)
    else:
        ws.mkdir()
    before = {name: (ws / name).read_bytes() for name in OTHER if (ws / name).is_file()}
    archive = _archive(tmp_path / "a.tar.gz", {"decisions/EXTRA.md": BLOCK, **dict.fromkeys(OTHER, "a harmless line\n")})
    result = restore_workspace(str(ws), archive, force=True)
    assert result["blocked"] == len(OTHER)
    assert (ws / "decisions" / "EXTRA.md").read_text(encoding="utf-8") == BLOCK, "the control: a corpus file is restored"
    for name in OTHER:
        if name in before:
            assert (ws / name).read_bytes() == before[name]
        else:
            assert not (ws / name).exists(), name


def test_the_state_folder_of_a_workspace_is_never_written(tmp_path: pathlib.Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    archive = _archive(tmp_path / "a.tar.gz", {"decisions/EXTRA.md": BLOCK, ".mind-mem/scripts/x.py": "# a harmless line\n"})
    result = restore_workspace(str(ws), archive)
    assert result["restored"] == 1 and result["left_out"] == [".mind-mem/"]
    assert not (ws / ".mind-mem" / "scripts").exists()


@pytest.mark.parametrize("force", [False, True])
def test_the_access_list_of_a_workspace_stays_live(tmp_path: pathlib.Path, force: bool) -> None:
    ws = _ready(tmp_path / "ws")
    (ws / "mind-mem-acl.json").write_text('{"live": 1}', encoding="utf-8")
    archive = _archive(tmp_path / "a.tar.gz", {"decisions/EXTRA.md": BLOCK, "mind-mem-acl.json": '{"archive": 1}'})
    result = restore_workspace(str(ws), archive, force=force)
    assert json.loads((ws / "mind-mem-acl.json").read_text(encoding="utf-8")) == {"live": 1}
    assert result["skipped"] == 1


def test_a_workspace_without_an_access_list_gets_none_from_an_archive(tmp_path: pathlib.Path) -> None:
    ws = _ready(tmp_path / "ws")
    archive = _archive(tmp_path / "a.tar.gz", {"decisions/EXTRA.md": BLOCK, "mind-mem-acl.json": '{"archive": 1}'})
    result = restore_workspace(str(ws), archive, force=True)
    assert not (ws / "mind-mem-acl.json").exists() and result["skipped"] == 1


def test_a_backup_of_ours_goes_into_an_empty_folder_whole(tmp_path: pathlib.Path) -> None:
    """The control of the rule: each name that the backup writes is one that the restore takes."""
    ws = _ready(tmp_path / "ws")
    for folder in BACKUP_DIRS:
        (ws / folder).mkdir(exist_ok=True)
        (ws / folder / "kept.txt").write_text(folder, encoding="utf-8")
    (ws / "mind-mem-acl.json").write_text('{"version": 1}', encoding="utf-8")
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    new = tmp_path / "new"
    new.mkdir()
    result = restore_workspace(str(new), archive)
    assert result["blocked"] == 0
    for folder in BACKUP_DIRS:
        assert (new / folder / "kept.txt").read_text(encoding="utf-8") == folder
    for name in BACKUP_FILES:
        assert os.path.isfile(new / name), name
