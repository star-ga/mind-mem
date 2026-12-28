# Copyright 2026 STARGA, Inc.
"""One file has one name in a restore, however the packer of the archive spelled it.

``./decisions/X.md`` and ``decisions/X.md`` were two files for the check and one for the write: a live text was written
over without a copy, and a second salt closed every file after the check had passed.
"""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

import pytest
from _sealed_ws import FILES, GOOD, KEYS, SEALED, backup, extra, make, other_keys, read, repack, text, tree

from mind_mem import archive_members
from mind_mem.archive_members import ArchiveRefused, fold, ignores_case, normal_name, read_members
from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import EncryptionManager


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return make(tmp_path / "ws", "first")


@pytest.mark.parametrize(
    "spell", [lambda n: n, lambda n: "./" + n, lambda n: ".//" + n.replace("/", "/./")], ids=["as-made", "dot", "dots"]
)
def test_an_archive_packed_by_hand_moves_the_same_files_aside(ws: Path, tmp_path: Path, spell) -> None:
    archive = repack(backup(ws), tmp_path / "hand.tar.gz", spell)
    (ws / FILES[2]).write_bytes(b"# a later day\n")
    other_keys(ws)
    got = restore_workspace(str(ws), archive, force=True)
    aside = Path(got["moved_aside"])
    assert (aside / FILES[2]).read_bytes() == b"# a later day\n", "a live text was written over and is in no folder"
    assert [read(ws, rel) for rel in FILES] == [text(rel, "first") for rel in FILES]
    assert [read(aside, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


@pytest.mark.parametrize("name", [f"./{KEYS}/salt", f"{KEYS}//salt", f"{KEYS}/salt", "./decisions/DECISIONS.md"])
@pytest.mark.parametrize("force", [True, False])
def test_two_members_that_are_one_file_are_refused_by_name(ws: Path, tmp_path: Path, name: str, force: bool) -> None:
    """The first salt passed the check, and the second one was written over it: nothing opened, "restored 33"."""
    archive = extra(backup(ws), tmp_path / "two.tar.gz", (name, os.urandom(32)))
    before = tree(ws)
    with pytest.raises(ArchiveRefused, match="one file here") as said:
        restore_workspace(str(ws), archive, force=force)
    assert repr(name) in str(said.value) and tree(ws) == before
    there = tmp_path / "there"
    with pytest.raises(ArchiveRefused):
        restore_workspace(str(there), archive, force=force)
    assert not there.exists()


def test_only_the_key_folder_that_opened_a_file_goes_in_place(ws: Path, tmp_path: Path) -> None:
    archive = extra(backup(ws), tmp_path / "planted.tar.gz", (f"decisions/{KEYS}/salt", os.urandom(32)))
    there = tmp_path / "there"
    got = restore_workspace(str(there), archive)
    assert not (there / "decisions" / KEYS).exists() and got["left_out"] == [f"decisions/{KEYS}/"]
    assert read(there, SEALED[0]) == text(SEALED[0], "first")


def test_a_key_folder_below_the_root_that_opened_a_file_goes_in_place(ws: Path, tmp_path: Path) -> None:
    sub = make(ws / "agents" / "coder", "own")
    there = tmp_path / "there"
    archive = backup(ws)
    assert restore_workspace(str(there), archive)["left_out"] == []
    assert read(there / "agents" / "coder", SEALED[0]) == text(SEALED[0], "own")
    assert (there / "agents" / "coder" / KEYS / "salt").read_bytes() == (sub / KEYS / "salt").read_bytes()


@pytest.mark.parametrize("one_case", [True, False])
@pytest.mark.parametrize(
    "name", [".MIND-MEM-KEYS/salt", ".Mind-Mem-Keys/salt", f"{KEYS} /salt", f"{KEYS}./salt", ".mind-mem\u200b-keys/salt"]
)
def test_a_key_folder_in_another_spelling_is_never_written(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, one_case: bool
) -> None:
    """Such a name reaches the key folder on Windows and on macOS: refused where it is one file with the salt, left out elsewhere."""
    archive, before = extra(backup(ws), tmp_path / "case.tar.gz", (name, b"y" * 32)), tree(ws)
    monkeypatch.setattr(archive_members, "ignores_case", lambda _folder: one_case)
    if one_case and normal_name(name) is not None:  # Windows refuses the dot and the space at the end of a name before that
        with pytest.raises(ArchiveRefused, match="one file here"):
            restore_workspace(str(ws), archive, force=True)
        assert tree(ws) == before, "a refusal wrote something"
    else:
        got = restore_workspace(str(ws), archive, force=True)
        assert len(got["left_out"] + ["x"] * got["blocked"]) == 1
    assert not any(data == b"y" * 32 for data in tree(ws).values())
    assert read(ws, SEALED[0]) == text(SEALED[0], "first")


@pytest.mark.parametrize("one_case", [True, False])
def test_names_that_differ_in_case_are_one_file_where_the_file_system_says_so(
    ws: Path, tmp_path: Path, monkeypatch, one_case: bool
) -> None:
    archive = extra(backup(ws), tmp_path / "case.tar.gz", ("memory/2026-01-01.MD", b"# another file\n"))
    monkeypatch.setattr(archive_members, "ignores_case", lambda _folder: one_case)
    with tarfile.open(archive) as tar:
        if one_case:
            with pytest.raises(ArchiveRefused, match="2026-01-01.MD"):
                read_members(tar, str(ws))
        else:
            assert "memory/2026-01-01.MD" in [m.name for m in read_members(tar, str(ws)).write]


def test_the_file_system_is_asked_and_not_guessed(tmp_path: Path) -> None:
    (tmp_path / "Abc").mkdir()
    assert ignores_case(str(tmp_path / "Abc" / "not-there")) is (tmp_path / "aBC").exists()


@pytest.mark.parametrize(
    "name",
    [
        ".mind-mem-wal/x.undo.jsonl",
        "./.mind-mem-aside/restore-20260101-000000/a.md",
        "agents/a/.mind-mem-wal/x",
        ".mind-mem-index/recall.db",
    ],
)
def test_the_state_of_another_workspace_is_left_out_and_named(ws: Path, tmp_path: Path, name: str) -> None:
    """An undo journal that an archive brought ran at the next start."""
    archive = extra(backup(ws), tmp_path / "state.tar.gz", (name, b"{}\n"))
    got = restore_workspace(str(ws), archive, force=True)
    folder = normal_name(name)
    assert len(got["left_out"]) == 1 and folder.startswith(got["left_out"][0])
    assert not (ws / folder).exists()


def test_a_name_that_leads_through_a_link_into_the_state_is_left_out(ws: Path, tmp_path: Path) -> None:
    try:
        os.symlink(ws / KEYS, ws / "memory" / "k", target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    salt = (ws / KEYS / "salt").read_bytes()
    clean = make(tmp_path / "clean", "first", sealed=False)
    archive = extra(backup(clean), tmp_path / "link.tar.gz", ("memory/k/salt", b"y" * 32))
    assert restore_workspace(str(ws), archive, force=True)["left_out"] and (ws / KEYS / "salt").read_bytes() == salt


@pytest.mark.parametrize("name", ["memory/2026-01-01.md/below.md", "decisions"])
def test_a_file_in_the_place_of_a_folder_is_refused_before_the_first_write(ws: Path, tmp_path: Path, name: str) -> None:
    archive, there = extra(backup(ws), tmp_path / "way.tar.gz", (name, b"x\n")), tmp_path / "there"
    with pytest.raises(ArchiveRefused):
        restore_workspace(str(there), archive, force=True)
    assert not there.exists()


def test_a_folder_of_the_workspace_is_never_taken_for_a_file(ws: Path, tmp_path: Path) -> None:
    archive = extra(backup(ws), tmp_path / "way.tar.gz", ("entities", b"x\n"))
    (ws / "entities").mkdir()
    before = tree(ws)
    with pytest.raises(ArchiveRefused, match="a file on one side and a folder on the other"):
        restore_workspace(str(ws), archive, force=True)
    assert tree(ws) == before


def test_the_spellings() -> None:
    assert normal_name("./a//b/./c.md") == "a/b/c.md" and normal_name("./") == "" and normal_name(".") == ""
    assert normal_name("/a") is None and normal_name("a/../../b") is None
    assert fold("A/B.MD") == fold("a/b.md. ") and fold("e\u0301") == fold("\u00e9")


def test_every_step_reads_the_one_list(ws: Path, tmp_path: Path, monkeypatch) -> None:
    """The names of an archive are read one time in a restore."""
    archive, calls = backup(ws), []
    real = tarfile.TarFile.getmembers
    monkeypatch.setattr(tarfile.TarFile, "getmembers", lambda self: calls.append(1) or real(self))
    restore_workspace(str(ws), archive, force=True)
    assert len(calls) == 1
    assert EncryptionManager(str(ws), GOOD).is_encrypted(str(ws / SEALED[0]))
