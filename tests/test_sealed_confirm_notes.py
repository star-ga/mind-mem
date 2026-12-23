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
        with rollback_window.unsealed(ws, [path], rollback_window._encryption_of(ws)):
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
        with rollback_window.unsealed(ws, [path], rollback_window._encryption_of(ws)):
            pass
    marks = os.path.join(ws, ".mind-mem-wal", "unsealed")
    assert _sealed_bytes(path) == before and (not os.path.isdir(marks) or os.listdir(marks) == [])


def test_an_undo_window_in_the_right_order_opens_and_seals_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: under the rotation lock and then the file's lock, the window opens the file and seals it at its end."""
    from mind_mem import rollback_window
    from mind_mem.apply_restore_record import held_paths

    ws, path = sealed_workspace(tmp_path, monkeypatch)
    em = EncryptionManager(ws, GOOD)
    with (
        key_check.sealing(em),
        FileLock(path),
        held_paths([path]),
        rollback_window.unsealed(ws, [path], rollback_window._encryption_of(ws)),
    ):
        assert "Proposed Edits" in Path(path).read_text(encoding="utf-8")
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


def test_a_sealed_file_of_a_workspace_with_no_config_refuses_by_name_and_makes_no_key_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.sealed_text import append_text

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    log = ws / "memory" / "2026-12-23.md"
    log.write_text("# 2026-12-23\n", encoding="utf-8")
    _seal(str(ws), str(log))
    before = _sealed_bytes(str(log))
    with pytest.raises(StoreRefused, match="2026-12-23.md") as info:
        append_text(str(log), NEW)
    assert "workspace" in str(info.value) and "mind-mem.json" in str(info.value)
    assert _sealed_bytes(str(log)) == before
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
