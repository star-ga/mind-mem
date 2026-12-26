"""The temporary name holds no part of the note's name, so a note name that the file system takes is written.

A note name of up to 255 bytes, the common limit of one name, is written; the
first version of the temporary name held the whole note name and so failed
from 234 bytes. A name of 256 bytes is refused by the file system, as it is for
the writer on main, and no temporary file is left.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from test_vault_write_store_folder_links import _written
from test_vault_write_store_target import DOORS, _ws


def _name(length: int) -> str:
    return "n" * (length - 3) + ".md"


@pytest.mark.skipif(os.name != "posix", reason="the 255-byte limit of one name is the POSIX file systems' limit")
@pytest.mark.parametrize("length", [238, 255])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_long_note_name_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, length: int) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    name = _name(length)
    assert len(name.encode("utf-8")) == length
    _written(door, monkeypatch, ws, vault, name)
    assert sorted(p.name for p in vault.iterdir()) == [name]


@pytest.mark.skipif(os.name != "posix", reason="the 255-byte limit of one name is the POSIX file systems' limit")
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_note_name_past_the_limit_is_refused_with_no_temporary_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    try:
        rc, out = DOORS[door](monkeypatch, ws, vault, _name(256), False)
    except OSError as exc:  # the file system refuses the name, as it does for the writer on main
        assert exc.errno == errno.ENAMETOOLONG, exc
    else:
        assert rc != 0, out
    assert list(vault.iterdir()) == []
