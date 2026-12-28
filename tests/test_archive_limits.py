# Copyright 2026 STARGA, Inc.
"""A restore checks each length of an archive before it reads on: nothing is written when the archive is over a limit."""

from __future__ import annotations

import gzip
import io
import tarfile
import types
from pathlib import Path

import pytest

from mind_mem import archive_limits
from mind_mem.archive_members import ArchiveRefused
from mind_mem.backup_restore import backup_workspace, main, restore_workspace
from mind_mem.context_core import CoreLoadError, load_core

GIB = 1 << 30


def _header_only(path: Path, *members: tarfile.TarInfo) -> str:
    """An archive with the headers of *members* and no data: a reader that stops at a size never misses it."""
    with gzip.open(path, "wb") as out:
        out.write(b"".join(member.tobuf() for member in members) + bytes(1024))
    return str(path)


def _member(name: str, size: int, kind: bytes = tarfile.REGTYPE) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.type = size, kind
    return info


def _full(path: Path, count: int, size: int) -> str:
    with tarfile.open(path, "w:gz") as tar:
        for index in range(count):
            tar.addfile(_member(f"decisions/D{index}.md", size), io.BytesIO(b"\0" * size))
    return str(path)


def test_a_small_archive_that_expands_over_its_limit_writes_nothing(tmp_path: Path) -> None:
    archive = _header_only(tmp_path / "a.tar.gz", _member("decisions/D.md", 2 * GIB))
    with pytest.raises(ArchiveRefused, match="expands to more than"):
        restore_workspace(str(tmp_path / "ws"), archive, force=True)
    assert not (tmp_path / "ws").exists()


def test_the_sizes_add_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archive_limits, "_BYTES", 1000)
    monkeypatch.setattr(archive_limits, "_RATIO", 1)
    archive = _full(tmp_path / "a.tar.gz", 5, 900)
    with pytest.raises(ArchiveRefused, match="expands to more than"):
        restore_workspace(str(tmp_path / "ws"), archive)
    assert not (tmp_path / "ws").exists()


def test_the_number_of_members_has_a_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archive_limits, "_MEMBERS", 3)
    monkeypatch.setattr(archive_limits, "_PACKED_MEMBER", GIB)
    archive = _full(tmp_path / "a.tar.gz", 5, 1)
    with pytest.raises(ArchiveRefused, match="more than 3 members"):
        restore_workspace(str(tmp_path / "ws"), archive)
    assert not (tmp_path / "ws").exists()


def test_a_restore_that_does_not_fit_on_the_disk_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = _full(tmp_path / "a.tar.gz", 2, 600)
    monkeypatch.setattr(archive_limits.shutil, "disk_usage", lambda _path: types.SimpleNamespace(free=1000))
    with pytest.raises(ArchiveRefused, match="1200 bytes and the disk of the workspace has 1000 free"):
        restore_workspace(str(tmp_path / "ws"), archive)
    assert not (tmp_path / "ws").exists()


@pytest.mark.parametrize("kind", [tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME])
def test_a_header_has_a_limit(tmp_path: Path, kind: bytes) -> None:
    archive = _header_only(tmp_path / "a.tar.gz", _member("x", 2 << 20, kind))
    with pytest.raises(ArchiveRefused, match="header of 2097152 bytes"):
        restore_workspace(str(tmp_path / "ws"), archive)


def test_a_sparse_member_is_refused(tmp_path: Path) -> None:
    archive = _header_only(tmp_path / "a.tar.gz", _member("decisions/D.md", 10, tarfile.GNUTYPE_SPARSE))
    with pytest.raises(ArchiveRefused, match="sparse"):
        restore_workspace(str(tmp_path / "ws"), archive)


def test_the_command_says_why_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = _header_only(tmp_path / "a.tar.gz", _member("decisions/D.md", 2 * GIB))
    monkeypatch.setattr("sys.argv", ["backup_restore", "restore", str(tmp_path / "ws"), "--input", archive])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 1
    assert "Restore refused, nothing was written" in capsys.readouterr().err
    assert not (tmp_path / "ws").exists()


def test_an_honest_backup_comes_back(tmp_path: Path) -> None:
    (tmp_path / "ws" / "decisions").mkdir(parents=True)
    text = "[D-20260101-001]\nStatement: " + "long " * 20_000 + "\nStatus: active\n"
    name = "decisions/" + "n" * 120 + ".md"  # a name that needs a long-name header
    (tmp_path / "ws" / name).write_text(text, encoding="utf-8")
    archive = backup_workspace(str(tmp_path / "ws"), str(tmp_path / "b.tar.gz"))
    assert restore_workspace(str(tmp_path / "new"), archive)["blocked"] == 0
    assert (tmp_path / "new" / name).read_text(encoding="utf-8") == text


def test_a_bundle_is_checked_before_it_is_unpacked(tmp_path: Path) -> None:
    with pytest.raises(CoreLoadError, match="exceeds"):
        load_core(_header_only(tmp_path / "a.mmcore", _member("blocks.jsonl", 2 * GIB)))
    with pytest.raises(CoreLoadError, match="header of"):
        load_core(_header_only(tmp_path / "b.mmcore", _member("x", 2 << 20, tarfile.XHDTYPE)))
