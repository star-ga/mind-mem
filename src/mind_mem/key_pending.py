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
from .salt_file import SALT_SIZE

__all__ = [
    "PENDING",
    "Keys",
    "Pending",
    "bytes_of",
    "check_value",
    "outside_in_words",
    "outside_of",
    "pending_bytes_of",
    "put_aside",
    "read_pending",
]

_log = get_logger("key_rotation")

PENDING = "salt.next"
#: Where the names of the files outside of the workspace start: behind the salt and the check value.
_NAMES_AT = SALT_SIZE + hashlib.sha256().digest_size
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
    names = json.dumps(list(pending.outside)).encode("ascii")  # in the clear: a rotation to a third passphrase asks for them
    return pending.salt + check_value(pending.new) + len(names).to_bytes(4, "big") + names + _seal_with(pending.new, held.encode("utf-8"))


def _names_in(data: bytes) -> tuple[bytes, bytes]:
    """The names in the clear in *data*, and the sealed rest."""
    start = _NAMES_AT + 4
    end = start + int.from_bytes(data[_NAMES_AT:start], "big")
    return data[start:end], data[end:]


def outside_of(data: bytes) -> tuple[str, ...]:
    """The files outside of the workspace that the rotation of *data* was given, read with no key. None when *data* is damaged."""
    try:
        names = json.loads(_names_in(data)[0])
    except (ValueError, RecursionError):
        return ()
    return tuple(name for name in names if isinstance(name, str)) if isinstance(names, list) else ()


def outside_in_words(data: bytes) -> str:
    """The end of a refusal that has to name the files of :func:`outside_of`; empty when there are none."""
    names = outside_of(data)
    some = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    return f". It had these files outside of the workspace, and they count too: {some}" if names else ""


def read_pending(data: bytes, passphrase: str) -> Pending | None:
    """The rotation that *data*, the bytes of ``salt.next``, tells of; ``None`` when *passphrase* is not its new one."""
    from .encryption import _SALT_SIZE, _derive_pair, _open_with

    size = _SALT_SIZE + hashlib.sha256().digest_size
    if len(data) <= size:
        return None
    new = _derive_pair(passphrase, data[:_SALT_SIZE])
    if not hmac.compare_digest(data[_SALT_SIZE:size], check_value(new)):
        return None
    held = _open_with(new, _names_in(data)[1])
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
