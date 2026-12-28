# Copyright 2026 STARGA, Inc.
"""A small sealed workspace and hand-made archives of it, for the cells on backup and restore."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from collections.abc import Callable
from pathlib import Path

from test_backup_keys import FILES, NEXT, SEALED, _make, _read, _text, _tree
from test_sealed_proposal_append import GOOD

from mind_mem.backup_restore import backup_workspace
from mind_mem.encryption import EncryptionManager

__all__ = [
    "FILES",
    "GOOD",
    "KEYS",
    "NEXT",
    "SEALED",
    "backup",
    "extra",
    "fewer_rounds",
    "forget",
    "make",
    "other_keys",
    "read",
    "repack",
    "sealed_again",
    "text",
    "tree",
]

KEYS = ".mind-mem-keys"
make, read, text, tree = _make, _read, _text, _tree


def fewer_rounds(monkeypatch) -> None:
    """Ten key rounds in place of the real number, for a cell that starts many stores in this process."""
    from mind_mem import encryption

    def few(passphrase: str, salt: bytes) -> bytes:  # not by the default of the real one: another test may have wrapped it
        return hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, 10, dklen=32)

    monkeypatch.setattr(encryption, "_pbkdf2", few)


def forget(ws: Path) -> None:
    """This account never saw a list of the workspace *ws*: a test puts another one at the path, or a list of another release."""
    try:
        from mind_mem.workspace_registry import state_file
    except ImportError:  # a tree with no such record
        return
    Path(state_file(str(ws), "sealed")).unlink(missing_ok=True)


def backup(ws: Path, name: str = "b.tar.gz") -> str:
    return backup_workspace(str(ws), str(ws.parent / name))


def repack(archive: str, out: Path, name: Callable[[str], str]) -> str:
    """A copy of *archive* with each member under another spelling of its name."""
    with tarfile.open(archive) as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            data = src.extractfile(member) if member.isfile() else None
            member.name = name(member.name)
            dst.addfile(member, data)
    return str(out)


def extra(archive: str, out: Path, *more: tuple[str, bytes]) -> str:
    """A copy of *archive* with the files *more* at its end."""
    with tarfile.open(archive) as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        for name, data in more:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
    return str(out)


def sealed_again(ws: Path, rel: str, data: bytes) -> None:
    """Put *data* in the place of the sealed file *rel* as its owner does: open it, write it, seal it."""
    manager = EncryptionManager(str(ws), GOOD)
    manager.decrypt_file_in_place(str(ws / rel))
    (ws / rel).write_bytes(data)
    manager.encrypt_file(str(ws / rel))


def other_keys(ws: Path) -> None:
    """Seal the workspace under another salt with the same passphrase, as a rotation to it does."""
    EncryptionManager(str(ws), GOOD).rotate_key(GOOD, [os.path.join(ws, rel) for rel in SEALED])
