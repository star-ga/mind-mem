# Copyright 2026 STARGA, Inc.
"""Four points of a sealed workspace that each check comes before the first change of a file.

* An undo window that cannot seal a file again at its end (its caller holds the lock of the file and not the rotation
  lock) refuses before it opens the file: the file stays sealed and no marker is left.
* A record of graph rows sealed by a manager that does not hold the workspace's key refuses also when the workspace has
  no check value yet, and the record keeps its bytes.
* The look at a sealed file's first bytes waits out a refused open, as the other reads of a shared file do.
* A sealed file in a workspace whose root is not known (no ``mind-mem.json``) refuses by name: no key folder is made in
  a folder of the corpus, and no second salt.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_file_share import _refuse_open, clock  # noqa: F401 - a fixture
from test_sealed_proposal_append import GOOD, NEW, _seal, sealed_workspace

from mind_mem import key_check
from mind_mem.encryption import EncryptionManager
from mind_mem.mind_filelock import FileLock
from mind_mem.sealed_text import text_of
from mind_mem.storage.refusal import StoreRefused

WRONG = "another passphrase long enough for the kdf"


def _sealed_bytes(path: str) -> bytes:
    from mind_mem.encryption import _MAGIC, has_magic

    raw = Path(path).read_bytes()
    assert has_magic(raw[: len(_MAGIC)]), "the file is not sealed"
    return raw


def test_an_undo_window_that_cannot_seal_again_refuses_before_it_opens_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import rollback_window
    from mind_mem.apply_restore_record import held_paths

    ws, path = sealed_workspace(tmp_path, monkeypatch)
    before = _sealed_bytes(path)
    marks = os.path.join(ws, ".mind-mem-wal", "unsealed")
    with FileLock(path), held_paths([path]), pytest.raises(key_check.WorkspaceKeyError, match="rotation lock"):  # the file's lock alone
        with rollback_window.keyed(ws, [path], rollback_window._encryption_of(ws)):
            pass
    assert _sealed_bytes(path) == before
    assert not os.path.isdir(marks) or os.listdir(marks) == []


def test_an_undo_window_with_another_passphrase_refuses_before_it_opens_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import rollback_window
    from mind_mem.apply_restore_record import held_paths

    ws, path = sealed_workspace(tmp_path, monkeypatch)
    before = _sealed_bytes(path)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", WRONG)
    em = EncryptionManager(ws, WRONG)
    with key_check.sealing(em), FileLock(path), held_paths([path]), pytest.raises(key_check.WorkspaceKeyError):
        with rollback_window.keyed(ws, [path], rollback_window._encryption_of(ws)):
            pass
    marks = os.path.join(ws, ".mind-mem-wal", "unsealed")
    assert _sealed_bytes(path) == before and (not os.path.isdir(marks) or os.listdir(marks) == [])


def test_an_undo_window_in_the_right_order_opens_and_seals_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: under the rotation lock and then the file's lock, the window reads the file, which stays sealed on disk."""
    from mind_mem import rollback_window
    from mind_mem.apply_restore_record import held_paths

    ws, path = sealed_workspace(tmp_path, monkeypatch)
    em = EncryptionManager(ws, GOOD)
    with (
        key_check.sealing(em),
        FileLock(path),
        held_paths([path]),
        rollback_window.keyed(ws, [path], rollback_window._encryption_of(ws)),
    ):
        assert "Proposed Edits" in text_of(path)
        _sealed_bytes(path)
    _sealed_bytes(path)


def test_a_record_with_the_wrong_key_refuses_when_the_workspace_has_no_check_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_graph_rows import RECORD_REL, SealedRecordError, _append

    ws, _path = sealed_workspace(tmp_path, monkeypatch)
    os.remove(os.path.join(ws, ".mind-mem-keys", key_check.CHECK_NAME))  # as an earlier release left the keys
    record = Path(ws, RECORD_REL)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_bytes(b"")
    with pytest.raises(SealedRecordError):
        _append(ws, RECORD_REL, "decisions/DECISIONS.md", {"edges": [(1, {"src": "a"})]}, EncryptionManager(ws, WRONG))
    assert record.read_bytes() == b""
    assert not os.path.exists(os.path.join(ws, ".mind-mem-keys", key_check.CHECK_NAME))  # no check value of the wrong key


def test_the_look_at_a_sealed_file_waits_out_a_refused_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock) -> None:  # noqa: F811
    from mind_mem.sealed_text import _sealed, sealed_key

    _ws, path = sealed_workspace(tmp_path, monkeypatch)
    opened = _refuse_open(monkeypatch, path, 2)
    assert sealed_key(path) is not None
    assert len(opened) == 2 and clock.sleeps == 2
    opened.clear()
    opened = _refuse_open(monkeypatch, path, 2)
    assert _sealed(path) is True
    assert len(opened) == 2


def test_a_sealed_log_of_a_workspace_with_no_config_opens_under_its_keys_and_makes_no_key_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No config anywhere, one key folder above: the log is a file of that workspace (the keys decide)."""
    from mind_mem.sealed_text import append_text, write_lock

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    log = ws / "memory" / "2026-12-23.md"
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    _seal(str(ws), str(log))
    with write_lock(str(log)):
        append_text(str(log), NEW)
    assert EncryptionManager(str(ws), GOOD).decrypt_file(str(log)).decode("utf-8") == "# 2026-12-23\n" + NEW
    assert not os.path.exists(ws / "memory" / ".mind-mem-keys")
    assert sorted(os.listdir(ws)) == [".mind-mem-keys", "memory"]


def test_a_plain_file_of_a_workspace_with_no_config_is_written_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: with no key folder anywhere, a plain file is appended to as it always was."""
    from mind_mem.sealed_text import append_text

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    log = tmp_path / "ws" / "memory" / "2026-12-23.md"
    log.parent.mkdir(parents=True)
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    append_text(str(log), NEW)
    assert log.read_text(encoding="utf-8") == "# 2026-12-23\n" + NEW


def _nested(tmp_path: Path, *, above: str, own_keys: bool, folder: str) -> Path:
    """``notes/<folder>/`` (a corpus folder of ``notes/``) is a workspace with its own ``mind-mem.json``.

    *above* is what makes ``notes/`` a workspace: ``"config"``, ``"keys"``, or ``""`` (a plain folder).
    """
    outer = tmp_path / "notes"
    inner = outer / folder
    (inner / "memory").mkdir(parents=True)
    (inner / "mind-mem.json").write_text("{}", encoding="utf-8")
    if above == "config":
        (outer / "mind-mem.json").write_text("{}", encoding="utf-8")
    if above == "keys":
        (outer / ".mind-mem-keys").mkdir(mode=0o700)
    if own_keys:
        EncryptionManager(str(inner), GOOD)
    log = inner / "memory" / "2026-12-23.md"
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    return log


FOLDERS = pytest.mark.parametrize("folder", ["decisions", "tasks"])


@FOLDERS
def test_rule_1_a_workspace_with_its_own_config_and_keys_is_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    from mind_mem.sealed_text import key_root

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    log = _nested(tmp_path, above="config", own_keys=True, folder=folder)
    _seal(str(log.parent.parent), str(log))
    assert key_root(str(log)) == os.path.realpath(log.parent.parent)


def test_rule_2_a_workspace_with_nothing_above_it_is_the_workspace_and_may_make_its_first_salt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.sealed_text import key_root

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    log = ws / "memory" / "2026-12-23.md"
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    assert key_root(str(log)) == os.path.realpath(ws)
    EncryptionManager(str(ws), GOOD)
    assert (ws / ".mind-mem-keys" / "salt").is_file()


@FOLDERS
@pytest.mark.parametrize("above", ["config", "keys"])
def test_rule_3_a_workspace_in_a_corpus_folder_with_a_key_in_question_refuses_and_names_both_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, above: str
) -> None:
    from mind_mem.sealed_text import key_root

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    log = _nested(tmp_path, above=above, own_keys=False, folder=folder)
    with pytest.raises(
        StoreRefused, match=f"'{folder}' is a workspace and also the '{folder}' folder of the corpus of the workspace 'notes'"
    ):
        key_root(str(log))
    assert not (log.parent.parent / ".mind-mem-keys").exists()


@FOLDERS
def test_rule_4_the_same_workspace_with_no_key_in_question_is_a_plain_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    from mind_mem.sealed_text import append_text, key_root

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    log = _nested(tmp_path, above="keys", own_keys=False, folder=folder)
    append_text(str(log), NEW)
    assert log.read_text(encoding="utf-8") == "# 2026-12-23\n" + NEW
    assert key_root(str(log)) == os.path.realpath(log.parent.parent)


def test_a_folder_name_above_never_makes_a_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``work/tasks/team/ws`` beside a plain ``work/decisions``: ``work`` has no config and no keys, so ``ws`` writes."""
    from mind_mem.sealed_text import key_root

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    work = tmp_path / "work"
    (work / "decisions").mkdir(parents=True)
    ws = work / "tasks" / "team" / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    log = ws / "memory" / "2026-12-23.md"
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    assert key_root(str(log)) == os.path.realpath(ws)
