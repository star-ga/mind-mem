# Copyright 2026 STARGA, Inc.
"""The first start of an encrypted store: a folder that is not there, an empty one, one with plain files, one that no one reads.

The look for sealed files took a folder that does not exist for one that cannot be read, and told the user to put a key back.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD

from mind_mem import init_workspace, mm_cli
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_presence import WorkspaceUnreadable

SALT = Path(".mind-mem-keys", "salt")


def _library(ws: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    EncryptionManager(str(ws), GOOD)
    return 0


def _command(main: Callable[[], object], *argv: str) -> Callable[[Path, pytest.MonkeyPatch], int]:
    def run(ws: Path, monkeypatch: pytest.MonkeyPatch) -> int:
        monkeypatch.setattr(sys, "argv", ["command", *(str(ws) if a == "$WS" else a for a in argv)])
        try:
            return int(main() or 0)  # type: ignore[call-overload]
        except SystemExit as exc:
            return int(exc.code or 0)

    return run


MM = [_command(mm_cli.main, *argv) for argv in (("recall", "plank"), ("doctor",), ("index",))]
INIT = _command(init_workspace.main, "$WS")


def _folder(ws: Path, kind: str) -> Path:
    if kind != "none":
        (ws / "decisions").mkdir(parents=True) if kind != "empty" else ws.mkdir()
    if kind in ("plain files", "unreadable"):
        (ws / "decisions" / "DECISIONS.md").write_text("[D-20260101-001]\nStatement: the plank service uses plan 1\n", encoding="utf-8")
    return ws


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path / "ws"))
    return tmp_path / "ws"


def _nobody_reads(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.scandir

    def scandir(path="."):  # type: ignore[no-untyped-def]
        if os.fspath(path) == str(folder):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)


@pytest.mark.parametrize("door", [_library, *MM], ids=["library", "mm recall", "mm doctor", "mm index"])
@pytest.mark.parametrize("kind", ["none", "empty", "plain files"])
def test_a_first_start_makes_its_key(ws: Path, monkeypatch, capsys, kind: str, door) -> None:
    code = door(_folder(ws, kind), monkeypatch)
    assert code == 0, capsys.readouterr().err
    assert len((ws / SALT).read_bytes()) == 32


@pytest.mark.parametrize("kind", ["none", "empty", "plain files"])
def test_a_start_after_the_init_makes_its_key(ws: Path, monkeypatch, capsys, kind: str) -> None:
    assert INIT(_folder(ws, kind), monkeypatch) == 0, capsys.readouterr().err
    assert _library(ws, monkeypatch) == 0 and len((ws / SALT).read_bytes()) == 32


def test_a_folder_below_one_that_is_not_there_starts_too(ws: Path, monkeypatch) -> None:
    assert _library(ws / "a" / "b", monkeypatch) == 0 and (ws / "a" / "b" / SALT).is_file()


@pytest.mark.parametrize("where", [".", "decisions", ".mind-mem-wal/unsealed"])
def test_a_folder_that_cannot_be_read_refuses_with_that_cause(ws: Path, monkeypatch, where: str) -> None:
    folder = _folder(ws, "unreadable") / where
    folder.mkdir(parents=True, exist_ok=True)
    _nobody_reads(folder, monkeypatch)
    with pytest.raises(WorkspaceUnreadable) as said:
        EncryptionManager(str(ws), GOOD)
    text = str(said.value)
    assert repr(str(folder)) in text and "Permission denied" in text and "salt" not in text and "backup" not in text
    assert not (ws / ".mind-mem-keys").exists()


@pytest.mark.parametrize("door", MM, ids=["mm recall", "mm doctor", "mm index"])
def test_a_command_names_the_folder_that_it_cannot_read(ws: Path, monkeypatch, capsys, door) -> None:
    _nobody_reads(_folder(ws, "unreadable") / "decisions", monkeypatch)
    assert door(ws, monkeypatch) == 1
    said = capsys.readouterr().err
    assert "cause: workspace_unreadable" in said and str(ws / "decisions") in said and "backup" not in said
    assert not (ws / ".mind-mem-keys").exists()


def test_the_init_makes_no_key_in_a_folder_that_it_cannot_read(ws: Path, monkeypatch) -> None:
    _nobody_reads(_folder(ws, "unreadable") / "decisions", monkeypatch)
    INIT(ws, monkeypatch)
    assert not (ws / SALT).exists()
    with pytest.raises(WorkspaceUnreadable):
        EncryptionManager(str(ws), GOOD)


def test_a_folder_that_went_away_holds_nothing_sealed(ws: Path, monkeypatch) -> None:
    """Its parent named it, and it is gone when the look opens it."""
    from mind_mem import sealed_presence

    gone = ws / "decisions" / "old"
    gone.mkdir(parents=True)
    real = os.scandir

    def scandir(path):
        if str(path) == str(gone):
            raise FileNotFoundError(str(path))
        return real(path)

    monkeypatch.setattr(sealed_presence.os, "scandir", scandir)
    assert sealed_presence.find_sealed(str(ws), str(ws / ".mind-mem-keys")) is None
