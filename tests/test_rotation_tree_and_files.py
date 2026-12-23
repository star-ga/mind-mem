"""What the rotation and the seal run do with links, unreadable paths, modes, temp files and key files.

A rotation refuses when a sealed file that it was not given is reached through
a link, or when a path of the tree cannot be read or listed, because either
would be left under a key that no passphrase opens. The seal run leaves out a
link and a file outside the workspace, and names them. The staged file keeps
the mode of the file it replaces and never writes through a planted link; each
swapped folder is flushed to the disk before the new salt is written; the temp
key files of a stopped run go; a failed removal of the outgoing salt is an
error; and the state that an older release leaves gets its own message.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mind_mem import key_rotation
from mind_mem.encryption import EncryptionManager, has_magic

OLD, NEW = "old-pass-for-the-tree-cells", "new-pass-for-the-tree-cells"
FILES = ("decisions/DECISIONS.md", "tasks/TASKS.md")


def _block(bid: str, text: str) -> str:
    return f"[{bid}]\nStatement: {text}\nStatus: active\nDate: 2026-06-01\n\n---\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", OLD)
    root = tmp_path / "ws"
    for folder in ("decisions", "tasks", "memory"):
        (root / folder).mkdir(parents=True)
    (root / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "encrypted"}}), encoding="utf-8")
    (root / FILES[0]).write_text(_block("D-20260601-001", "alpha"), encoding="utf-8")
    (root / FILES[1]).write_text(_block("T-20260601-001", "beta"), encoding="utf-8")
    EncryptionManager(str(root), OLD).encrypt_file(str(root / FILES[1]))
    return root


def _rotate(ws: Path, files: tuple[str, ...] = FILES) -> int:
    return EncryptionManager(str(ws), OLD).rotate_key(NEW, [str(ws / f) for f in files])


@pytest.mark.parametrize("kind", ["file", "folder"])
def test_a_sealed_file_behind_a_link_that_is_not_listed_refuses(ws: Path, tmp_path: Path, kind: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "LINKED.md"
    target.write_text(_block("D-20260601-009", "behind a link"), encoding="utf-8")
    EncryptionManager(str(ws), OLD).encrypt_file(str(target))
    link = ws / "decisions" / ("LINKED.md" if kind == "file" else "linked")
    link.symlink_to(target if kind == "file" else outside)
    salt = (ws / ".mind-mem-keys" / "salt").read_bytes()
    with pytest.raises(RuntimeError, match="a link to"):
        _rotate(ws)
    assert (ws / ".mind-mem-keys" / "salt").read_bytes() == salt


def test_a_listed_file_behind_a_link_rotates(ws: Path, tmp_path: Path) -> None:
    target = tmp_path / "LINKED.md"
    target.write_text(_block("D-20260601-009", "behind a link"), encoding="utf-8")
    EncryptionManager(str(ws), OLD).encrypt_file(str(target))
    (ws / "decisions" / "LINKED.md").symlink_to(target)
    assert _rotate(ws, (*FILES, "decisions/LINKED.md")) == 3
    assert b"behind a link" in EncryptionManager(str(ws), NEW).decrypt(target.read_bytes())


def test_a_file_that_cannot_be_read_refuses_and_names_it(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (ws / "memory" / "NOTES.md").write_text("notes\n", encoding="utf-8")
    real = key_rotation.open_bytes

    def refused(path: str, *args: object, **kwargs: object) -> object:
        if str(path).endswith("NOTES.md"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(key_rotation, "open_bytes", refused)
    with pytest.raises(RuntimeError, match=r"could not be checked.*NOTES\.md \(PermissionError\)"):
        _rotate(ws)
    assert not (ws / ".mind-mem-keys" / "salt.next").exists()


def test_a_folder_that_cannot_be_listed_refuses_and_names_it(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = ws / "memory" / "closed"
    hidden.mkdir()
    real = os.scandir

    def scandir(path: object = ".") -> object:
        if os.fspath(path) == str(hidden):  # type: ignore[arg-type]
            raise PermissionError(13, "Permission denied", str(hidden))
        return real(path)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(RuntimeError, match=r"could not be checked.*closed \(PermissionError\)"):
        _rotate(ws)


def test_the_seal_run_leaves_out_links_and_files_outside_and_names_them(ws: Path, tmp_path: Path) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    outside = tmp_path / "OUTSIDE.md"
    outside.write_text(_block("D-20260601-008", "outside"), encoding="utf-8")
    (ws / "decisions" / "OUTSIDE.md").symlink_to(outside)
    report = encrypt_workspace(str(ws))
    assert report["left_out"] == ["decisions/OUTSIDE.md"]
    assert not has_magic(outside.read_bytes())
    assert has_magic((ws / FILES[0]).read_bytes())


@pytest.mark.parametrize("mode", [0o600, 0o664])
def test_a_staged_file_keeps_its_mode_and_never_writes_through_a_link(ws: Path, tmp_path: Path, mode: int) -> None:
    os.chmod(ws / FILES[1], mode)
    victim = tmp_path / "victim"
    victim.write_bytes(b"stays")
    (ws / (FILES[1] + key_rotation._TMP_SUFFIX)).symlink_to(victim)
    old_mask = os.umask(0o022)
    try:
        _rotate(ws)
    finally:
        os.umask(old_mask)
    assert stat.S_IMODE(os.stat(ws / FILES[1]).st_mode) == mode  # neither widened nor narrowed by the umask
    assert victim.read_bytes() == b"stays" and not (ws / FILES[1]).is_symlink()


def test_each_swapped_folder_is_flushed_before_the_new_salt(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    real_dir, real_key = key_rotation._fsync_dir, key_rotation._write_key_material
    monkeypatch.setattr(key_rotation, "_fsync_dir", lambda d: (events.append("dir " + os.path.relpath(d, ws)), real_dir(d))[1])
    monkeypatch.setattr(key_rotation, "_write_key_material", lambda p, d: (events.append("key " + os.path.basename(p)), real_key(p, d))[1])
    _rotate(ws)
    salt_at = events.index("key salt")
    assert {"dir decisions", "dir tasks"} <= set(events[:salt_at])


def test_the_temp_key_files_of_a_stopped_run_go(ws: Path) -> None:
    left = ws / ".mind-mem-keys" / ".salt-abc123"
    left.write_bytes(os.urandom(32))
    _rotate(ws)
    assert not left.exists()


def test_a_failed_removal_of_the_outgoing_salt_is_an_error(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.remove

    def remove(path: object, *args: object, **kwargs: object) -> None:
        if os.fspath(path).endswith("salt.previous"):  # type: ignore[arg-type]
            raise PermissionError(13, "Permission denied", os.fspath(path))  # type: ignore[arg-type]
        real(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "remove", remove)
    with pytest.raises(RuntimeError, match="stopped part way"):
        _rotate(ws)


def test_the_state_an_older_release_leaves_is_named(ws: Path, tmp_path: Path) -> None:
    keys = ws / ".mind-mem-keys"
    (keys / "salt.previous").write_bytes((keys / "salt").read_bytes())  # the old code kept the salt, swapped, never kept the new one
    other = tmp_path / "other"
    (other / "tasks").mkdir(parents=True)
    (other / FILES[1]).write_text(_block("T-20260601-001", "beta"), encoding="utf-8")
    EncryptionManager(str(other), NEW).encrypt_file(str(other / FILES[1]))
    (ws / FILES[1]).write_bytes((other / FILES[1]).read_bytes())
    with pytest.raises(RuntimeError, match="older release.*restore the files that do not open from a backup"):
        _rotate(ws)
