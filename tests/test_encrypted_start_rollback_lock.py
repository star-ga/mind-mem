# Copyright 2026 STARGA, Inc.
"""``apply_engine.rollback`` called directly names the cause of a failed start, never "an apply holds the lock".

In a workspace root that cannot be written, the lock file and the key folder
both fail. The store starts before the lock, so the cause of the start is the
answer: the lost keys of the sealed files, not the mode of the root. With a store that starts, a lock file that cannot be made is named as
that, and only a held lock is reported as a running apply.
"""

from __future__ import annotations

import os
import shutil

import pytest
from test_encrypted_start_refuses_doors import REASON, _sealed, _state, templates  # noqa: F401 - the fixture

from mind_mem import apply_engine
from mind_mem.mind_filelock import FileLock
from mind_mem.storage.refusal import StoreRefused

_ACQUIRE = FileLock.acquire


def _no_lock_file(self: FileLock) -> None:
    """The workspace apply lock cannot be made; every other lock works."""
    if ".mind-mem-apply" in self.lock_path:
        raise PermissionError(13, "Permission denied", self.lock_path)
    _ACQUIRE(self)


def test_a_failed_start_is_named_before_a_lock_file_that_cannot_be_made(templates, tmp_path, monkeypatch, capsys) -> None:  # noqa: F811
    env = _sealed(templates, tmp_path, monkeypatch, "backend")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short1")
    monkeypatch.setattr(FileLock, "acquire", _no_lock_file)
    before = _state(env["ws"])
    with pytest.raises(StoreRefused) as raised:
        apply_engine.rollback(env["ws"], env["ts"], reason=REASON)
    assert raised.value.cause == "passphrase_too_short" and _state(env["ws"]) == before
    assert "lock" not in capsys.readouterr().out


def test_with_a_good_start_a_lock_file_that_cannot_be_made_is_not_a_running_apply(templates, tmp_path, monkeypatch, capsys) -> None:  # noqa: F811
    env = _sealed(templates, tmp_path, monkeypatch, "backend")
    monkeypatch.setattr(FileLock, "acquire", _no_lock_file)
    before = _state(env["ws"])
    assert apply_engine.rollback(env["ws"], env["ts"], reason=REASON) is False
    out = capsys.readouterr().out
    assert "the apply lock cannot be taken" in out and "Permission denied" in out and "holds the lock" not in out, out
    assert _state(env["ws"]) == before


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, reason="needs a folder that this user cannot write")
def test_in_a_read_only_root_with_no_key_folder_the_cause_is_the_lost_salt(templates, tmp_path, monkeypatch) -> None:  # noqa: F811
    env = _sealed(templates, tmp_path, monkeypatch, "backend")
    shutil.rmtree(os.path.join(env["ws"], ".mind-mem-keys"))
    os.chmod(env["ws"], 0o500)
    try:
        with pytest.raises(StoreRefused) as raised:
            apply_engine.rollback(env["ws"], env["ts"], reason=REASON)
    finally:
        os.chmod(env["ws"], 0o700)
    assert raised.value.cause == "salt_missing"
