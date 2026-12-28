# Copyright 2026 STARGA, Inc.
"""The end of a passphrase rotation that stopped: each way to it works, and nothing goes on before the disk has the last step."""

from __future__ import annotations

import base64
import errno
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, NEXT, SEALED, forget
from _stops import stops_at
from test_key_rotation import ALL, THIRD, _clean, _opens, needs_fork, ws  # noqa: F401 - the fixture

from mind_mem import encryption, key_pending, key_rotation
from mind_mem.encryption import EncryptionManager

pytestmark = needs_fork


def _stopped(ws: Path, when: Callable[[Path], bool]) -> None:  # noqa: F811
    """Rotate *ws* to ``NEXT`` in a child that ends dead at the first moment at which *when* holds."""
    start, at = ws.parent / "start", 0
    shutil.copytree(ws, start)
    while True:
        at += 1
        shutil.rmtree(ws)
        shutil.copytree(start, ws)
        forget(ws)
        assert stops_at(lambda: EncryptionManager(str(ws), GOOD).rotate_key(NEXT), at), "the rotation never stood at that moment"
        if when(ws):
            break
    shutil.rmtree(start)
    for lock in ws.rglob("*.lock"):
        lock.unlink()


def _replaced(ws: Path) -> int:  # noqa: F811
    pending = key_rotation.read_pending((ws / KEYS / "salt.next").read_bytes(), NEXT) if (ws / KEYS / "salt.next").exists() else None
    return 0 if pending is None else sum(encryption._form_with(pending.new[0], (ws / rel).read_bytes()) is not None for rel in ALL)


def _every_file_and_no_salt(ws: Path) -> bool:  # noqa: F811
    return _replaced(ws) == len(ALL) and (ws / KEYS / "salt.next").read_bytes()[:32] != (ws / KEYS / "salt").read_bytes()


def _the_salt_and_no_clean_up(ws: Path) -> bool:  # noqa: F811
    left = ws / KEYS / "salt.next"
    return left.exists() and left.read_bytes()[:32] == (ws / KEYS / "salt").read_bytes()


def _flushes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The folders that are flushed and the files that are replaced, in order."""
    seen: list[str] = []
    real_sync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        seen.append("flush " + os.path.realpath(f"/proc/self/fd/{fd}"))
        real_sync(fd)

    def replace(src: str, dst: str) -> None:
        seen.append("replace " + os.path.realpath(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    return seen


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the names of open files are read from /proc")
def test_the_second_end_flushes_the_folders_of_the_first_run_before_the_new_salt(ws: Path, monkeypatch) -> None:  # noqa: F811
    _stopped(ws, _every_file_and_no_salt)
    seen = _flushes(monkeypatch)
    EncryptionManager(str(ws), NEXT)
    salt = seen.index("replace " + str(ws / KEYS / "salt"))
    for rel in ALL:
        assert "flush " + str((ws / rel).parent) in seen[:salt], rel


def test_a_folder_that_cannot_be_flushed_stops_the_rotation_before_the_new_salt(ws: Path, monkeypatch) -> None:  # noqa: F811
    before, real, shut = (ws / KEYS / "salt").read_bytes(), os.open, str((ws / SEALED[0]).parent)

    def refuses(path, flags, *args, **kwargs):
        if os.path.isdir(path) and os.path.realpath(path) == shut:
            raise OSError(errno.EIO, "Input/output error")
        return real(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", refuses)
        with pytest.raises(key_rotation.RotationStopped, match="No file is lost"):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert (ws / KEYS / "salt").read_bytes() == before and (ws / KEYS / "salt.next").exists()
    assert _opens(ws, NEXT) == list(ALL) and _clean(ws)


def test_the_same_rotation_run_again_in_a_new_process_ends_it(ws: Path) -> None:  # noqa: F811
    _stopped(ws, lambda at: 0 < _replaced(at) < len(ALL))
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert _opens(ws, NEXT) == list(ALL) and _clean(ws)


def test_a_start_with_the_key_service_turned_on_since_the_stop_ends_it(ws: Path, monkeypatch) -> None:  # noqa: F811
    pytest.importorskip("cryptography")
    _stopped(ws, lambda at: 0 < _replaced(at) < len(ALL))
    shutil.copytree(ws, ws.parent / "service")
    service = ws.parent / "service"
    monkeypatch.setenv("MIND_MEM_KMS_MASTER_KEY_B64", base64.b64encode(bytes(range(32))).decode())
    (service / "mind-mem.json").write_text(json.dumps({"v4": {"tenant_kms": {"enabled": True}}}), encoding="utf-8")
    record = encryption._kms_envelope_cipher(str(service / KEYS)).seal(b"of the data key")
    (ws / "mind-mem.json").write_bytes((service / "mind-mem.json").read_bytes())
    shutil.copy2(service / KEYS / "tenant-default.dek", ws / KEYS)
    (ws / "memory" / "service.md").write_bytes(record)
    manager = EncryptionManager(str(ws), NEXT)
    assert _clean(ws) and _opens(ws, NEXT) == list(ALL)
    assert manager.decrypt((ws / "memory" / "service.md").read_bytes()) == b"of the data key"


def test_a_start_after_the_new_salt_takes_what_is_left_of_the_rotation_away(ws: Path) -> None:  # noqa: F811
    _stopped(ws, _the_salt_and_no_clean_up)
    EncryptionManager(str(ws), GOOD)  # the old passphrase changes nothing
    assert (ws / KEYS / "salt.next").exists()
    manager = EncryptionManager(str(ws), NEXT)
    assert _clean(ws) and _opens(ws, NEXT) == list(ALL)
    data = bytearray((ws / SEALED[0]).read_bytes())
    data[-1] ^= 1
    with pytest.raises(ValueError, match="tampered"):
        manager.decrypt(bytes(data))


def test_a_pending_rotation_that_no_file_waits_for_blocks_no_other_one(ws: Path) -> None:  # noqa: F811
    _stopped(ws, lambda at: (at / KEYS / "salt.next").exists())
    kept = (ws / KEYS / "salt.next").read_bytes()
    assert _replaced(ws) == 0
    assert EncryptionManager(str(ws), GOOD).rotate_key(THIRD) == len(ALL)
    assert _opens(ws, THIRD) == list(ALL) and _clean(ws)
    assert [p.read_bytes() for p in (ws / KEYS).glob("salt.next.*.aside")] == [kept], "a file outside of the workspace can need it"


@pytest.mark.parametrize("there", [True, False], ids=["there", "on a disk that is not there"])
def test_a_file_outside_that_waits_for_the_first_rotation_stops_another_one(ws: Path, tmp_path: Path, there: bool) -> None:  # noqa: F811
    outside = ws.parent / "a.md"  # its path is before those of the workspace, so it is replaced first
    shutil.copy2(ws / SEALED[0], outside)
    manager = EncryptionManager(str(ws), GOOD)
    pending = key_pending.Pending(bytes(32), encryption._derive_pair(NEXT, bytes(32)), manager._pair, (str(outside),))
    (ws / KEYS / "salt.next").write_bytes(key_pending.bytes_of(pending))
    outside.write_bytes(encryption._seal_with(pending.new, b"replaced by the first rotation"))
    if not there:
        outside.rename(tmp_path / "away")
    with pytest.raises(RuntimeError, match="stopped part way.*a.md"):
        EncryptionManager(str(ws), GOOD).rotate_key(THIRD)
    if not there:
        (tmp_path / "away").rename(outside)
    assert EncryptionManager(str(ws), NEXT).decrypt_file(str(outside)) == b"replaced by the first rotation"
    assert EncryptionManager(str(ws), NEXT).rotate_key(THIRD) and _opens(ws, THIRD) == list(ALL)


@pytest.mark.parametrize("data", [b"", bytes(68), bytes(64) + b"\xff" * 90, bytes(64) + b"\0\0\0\x02{}" + bytes(9)])
def test_a_damaged_pending_file_names_no_file(data: bytes) -> None:
    assert key_pending.outside_of(data) == ()


def test_what_stands_in_the_clear_makes_no_record() -> None:
    pending = key_rotation.Pending(bytes(32), (b"m" * 32, b"s" * 32), (b"o" * 32, b"p" * 32))
    make = getattr(key_rotation, "bytes_of", None) or key_rotation._pending_bytes
    check = make(pending)[32:64]
    body = b"mind-mem pending rotation"
    assert encryption._form_with(pending.new[0], b"MMENC1" + body + check) is None
