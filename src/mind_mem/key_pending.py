# Copyright 2026 STARGA, Inc.
"""``salt.next``: what a rotation of the passphrase writes down before it replaces the first file (:mod:`mind_mem.key_rotation`).

The new salt, a check value of the new passphrase, and the keys of the old one, sealed with the new ones. With it the new
passphrase opens every file of a rotation that stopped.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass

from .durable import flush_folder
from .file_share import open_bytes, replace_file
from .observability import get_logger

__all__ = ["PENDING", "Keys", "Pending", "bytes_of", "check_value", "pending_bytes_of", "put_aside", "read_pending"]

_log = get_logger("key_rotation")

PENDING = "salt.next"
_LABEL, _CHECK_LABEL = b"mind-mem pending rotation", b"key of the check value"

Keys = tuple[bytes, bytes]  # the key of the MAC, the key of the stream


@dataclass(frozen=True)
class Pending:
    """What ``salt.next`` holds, opened with the new passphrase."""

    salt: bytes
    new: Keys
    old: Keys
    #: The files outside of the workspace that the rotation was given: no walk finds them.
    outside: tuple[str, ...] = ()


def check_value(keys: Keys) -> bytes:
    """It stands in the clear, so it has a key of its own: with the key of the records it would be the MAC of one."""
    return hmac.new(hmac.new(keys[0], _CHECK_LABEL, hashlib.sha256).digest(), _LABEL, hashlib.sha256).digest()


def bytes_of(pending: Pending) -> bytes:
    from .encryption import _seal_with

    held = json.dumps({"mac": pending.old[0].hex(), "stream": pending.old[1].hex(), "outside": list(pending.outside)})
    return pending.salt + check_value(pending.new) + _seal_with(pending.new, held.encode("utf-8"))


def read_pending(data: bytes, passphrase: str) -> Pending | None:
    """The rotation that *data*, the bytes of ``salt.next``, tells of; ``None`` when *passphrase* is not its new one."""
    from .encryption import _SALT_SIZE, _derive_pair, _open_with

    size = _SALT_SIZE + hashlib.sha256().digest_size
    if len(data) <= size:
        return None
    new = _derive_pair(passphrase, data[:_SALT_SIZE])
    if not hmac.compare_digest(data[_SALT_SIZE:size], check_value(new)):
        return None
    held = _open_with(new, data[size:])
    if held is None:
        return None
    said = json.loads(held)
    return Pending(data[:_SALT_SIZE], new, (bytes.fromhex(said["mac"]), bytes.fromhex(said["stream"])), tuple(said["outside"]))


def pending_bytes_of(keys_dir: str) -> bytes | None:
    """The bytes of ``salt.next`` in *keys_dir*, or ``None`` when no rotation stands there."""
    try:
        with open_bytes(os.path.join(keys_dir, PENDING)) as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def put_aside(keys_dir: str) -> None:
    """Rename a ``salt.next`` that no file of the workspace waits for. It is kept: a file outside of it can need it."""
    kept = f"{PENDING}.{secrets.token_hex(4)}.aside"
    replace_file(os.path.join(keys_dir, PENDING), os.path.join(keys_dir, kept))
    flush_folder(keys_dir)
    _log.warning("old_key_rotation_put_aside", kept_as=kept)
