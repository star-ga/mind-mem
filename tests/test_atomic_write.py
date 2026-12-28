# Copyright 2026 STARGA, Inc.
"""The shared writer of :mod:`mind_mem.file_share`: its temporary file, the mode of the result, what a failure leaves."""

from __future__ import annotations

import errno
import json
import os
import stat
import struct
from pathlib import Path

import pytest

from mind_mem import file_share, spec_binding, vector_sqlite_generation
from mind_mem.agent_bridge import VaultBlock, VaultBridge
from mind_mem.file_share import atomic_write, create_beside, stage_file
from mind_mem.mm_cli import config_set

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the test reads POSIX file modes")


@pytest.fixture(autouse=True)
def _umask():
    before = os.umask(0o022)
    yield
    os.umask(before)


def _mode(path: str | Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.mark.parametrize("data", ["é\n", b"\x00\r\n"], ids=["text", "bytes"])
def test_the_content_lands_and_no_temporary_file_stays(data, tmp_path: Path) -> None:
    path = tmp_path / "f"
    atomic_write(path, data, fsync=True)
    assert path.read_bytes() == (data.encode("utf-8") if isinstance(data, str) else data)
    assert os.listdir(tmp_path) == ["f"]


@pytest.mark.parametrize("new_mode", [file_share.OWNER_ONLY, None], ids=["state", "plain"])
def test_a_file_keeps_its_mode(new_mode, tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o640)
    atomic_write(path, "new", new_mode=new_mode)
    assert _mode(path) == 0o640


def test_a_new_file_is_for_its_owner_or_as_open_makes_it(tmp_path: Path) -> None:
    atomic_write(tmp_path / "state", "x")
    atomic_write(tmp_path / "plain", "x", new_mode=None)
    (tmp_path / "open").write_text("x", encoding="utf-8")
    assert _mode(tmp_path / "state") == 0o600
    assert _mode(tmp_path / "plain") == _mode(tmp_path / "open") == 0o644


@pytest.mark.parametrize("new_mode", [file_share.OWNER_ONLY, None], ids=["state", "plain"])
def test_a_link_at_the_target_is_replaced_and_its_file_is_neither_written_nor_asked(new_mode, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.write_text("stays", encoding="utf-8")
    other.chmod(0o666)
    link = tmp_path / "f"
    link.symlink_to(other)
    atomic_write(link, "new", new_mode=new_mode)
    assert other.read_text(encoding="utf-8") == "stays" and _mode(other) == 0o666
    assert stat.S_ISREG(os.lstat(link).st_mode) and link.read_text(encoding="utf-8") == "new"
    assert _mode(link) == (0o600 if new_mode else 0o644)


@pytest.mark.parametrize("new_mode", [file_share.OWNER_ONLY, None], ids=["state", "plain"])
def test_each_temporary_file_is_new_and_beside_its_target(new_mode, tmp_path: Path) -> None:
    made = [create_beside(tmp_path / "f", new_mode=new_mode) for _ in range(2)]
    for fd, _path in made:
        os.close(fd)
    names = [os.path.basename(path) for _fd, path in made]
    assert names[0] != names[1]
    assert all(os.path.dirname(path) == str(tmp_path) and os.path.basename(path).startswith(".f.") for _fd, path in made)
    assert all(name.endswith(".tmp") for name in names)


def test_a_long_name_still_gives_a_legal_temporary_name(tmp_path: Path) -> None:
    path = tmp_path / ("é" * 120 + ".md")  # 243 bytes: longer with any tail than a file name may be
    atomic_write(path, "x", new_mode=None)
    assert path.read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("broken", ["fsync", "replace"])
def test_a_failed_write_leaves_the_target_and_no_temporary_file(broken, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "f"
    path.write_text("old", encoding="utf-8")

    def full(*_args) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, broken, full)
    with pytest.raises(OSError, match="No space left"):
        atomic_write(path, "new", fsync=True)
    assert path.read_text(encoding="utf-8") == "old" and os.listdir(tmp_path) == ["f"]


def test_a_writer_keeps_the_mode_that_its_user_gave_the_file(tmp_path: Path) -> None:
    config = tmp_path / "mind-mem.json"
    config.write_text("{}", encoding="utf-8")
    config.chmod(0o600)
    config_set(str(config), "auto_recall", False)
    note = tmp_path / "notes" / "n.md"
    note.parent.mkdir()
    note.write_text("old", encoding="utf-8")
    note.chmod(0o664)
    VaultBridge(vault_root=str(tmp_path)).write(VaultBlock("notes/n.md", "D-1", "note", "t", "body"), overwrite=True)
    assert _mode(config) == 0o600 and _mode(note) == 0o664


def test_new_state_files_are_owner_only_and_a_new_note_is_not(tmp_path: Path) -> None:
    config = tmp_path / "mind-mem.json"
    config.write_text("{}", encoding="utf-8")
    spec_binding.SpecBindingManager(str(config)).bind(str(config))
    records = spec_binding.record_arming(str(config), spec_hash="h")
    note = VaultBridge(vault_root=str(tmp_path)).write(VaultBlock("notes/new.md", "D-1", "note", "t", "body"))
    assert [_mode(p) for p in (str(tmp_path / ".spec_binding.json"), *records)] == [0o600] * 3
    assert _mode(note) == 0o644


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
@pytest.mark.parametrize("answer", [errno.EPERM, errno.ENOTSUP])
@pytest.mark.parametrize("before", [None, 0o600, 0o644])
def test_a_file_system_that_sets_no_mode_takes_the_write(answer, before, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.json"
    if before is not None:
        target.write_text("old", encoding="utf-8")
        target.chmod(before)

    def refuses(*_args: object) -> None:
        raise OSError(answer, "no modes here")

    monkeypatch.setattr(os, "fchmod", refuses)
    file_share.atomic_write(target, "new")
    assert target.read_text(encoding="utf-8") == "new" and _mode(target) == 0o600


def test_the_sweep_of_old_vector_metadata_removes_what_an_interrupted_write_left(tmp_path: Path) -> None:
    folder = tmp_path / ".mind-mem-index"
    folder.mkdir()
    old = folder / f"vec_meta.{'a' * 32}.json"
    old.write_text(json.dumps({}), encoding="utf-8")
    left = [stage_file(old, "{"), stage_file(folder / "vec_meta.json", "{"), f"{old}.tmp"]
    Path(left[-1]).write_text("{", encoding="utf-8")
    other = stage_file(folder / "index.json", "{")
    kept = vector_sqlite_generation.meta_path(str(tmp_path), "b" * 32)
    atomic_write(kept, "{}")
    vector_sqlite_generation._drop_old_meta_files(str(tmp_path), {kept})
    assert sorted(os.listdir(folder)) == sorted([os.path.basename(kept), os.path.basename(other)])


def _list_for(user: int) -> bytes:
    """An access list: *user* reads and writes, the group of the file has nothing."""
    entries = ((1, 6, 0xFFFFFFFF), (2, 6, user), (4, 0, 0xFFFFFFFF), (0x10, 6, 0xFFFFFFFF), (0x20, 0, 0xFFFFFFFF))
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)


@pytest.mark.skipif(not hasattr(os, "setxattr"), reason="Linux access lists")
def test_the_limit_of_an_access_list_becomes_no_right_of_the_group(tmp_path: Path) -> None:
    from mind_mem.block_store import _atomic_write

    name = "system.posix_acl_access"
    for write in (lambda path: file_share.atomic_write(path, "new"), lambda path: _atomic_write(str(path), "new")):
        target = tmp_path / "DECISIONS.md"
        target.unlink(missing_ok=True)
        target.write_text("old", encoding="utf-8")
        target.chmod(0o600)
        try:
            os.setxattr(target, name, _list_for(4242))
        except OSError:
            pytest.skip("this file system has no access lists")
        assert _mode(target) == 0o660, "the bits of the group show the limit"
        write(target)
        assert target.read_text(encoding="utf-8") == "new"
        assert os.getxattr(target, name) == _list_for(4242) if _mode(target) & 0o070 else _mode(target) == 0o600
