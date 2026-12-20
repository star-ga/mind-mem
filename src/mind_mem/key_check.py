"""The key check value of a sealed workspace: which key the workspace seals under.

``salt.check`` beside the salt holds the salt and an HMAC, under the
workspace's MAC key, of a fixed label and that salt. A new salt gets its check
value when it is made, and a passphrase rotation writes the incoming value
just before the incoming salt. Before a manager seals a file or appends a
sealed line, :func:`problem` checks that the manager's salt is the salt on
disk and that its key gives the stored check value. A manager made before a
rotation, one made after it with the outgoing passphrase, and one with any
other passphrase are refused, and nothing is sealed.

Limits: a workspace whose salt was made before the check value existed has
none until its next rotation, and there only the salt is compared. A check
value whose salt is not the salt on disk is what a rotation that stopped
between its two key writes leaves; there too only the salt is compared until
the rotation is run again.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any

CHECK_NAME = "salt.check"
_LABEL = b"mind-mem workspace key check"


class WorkspaceKeyError(ValueError):
    """A manager that does not hold the workspace's key now was asked to seal."""


def value(salt: bytes, mac_key: bytes) -> bytes:
    """The check value of the key whose MAC key is *mac_key*, under *salt*."""
    return salt + hmac.new(mac_key, _LABEL + salt, hashlib.sha256).digest()


def write(keys_dir: str, salt: bytes, mac_key: bytes) -> None:
    """Store the check value of *mac_key* under *salt* beside the salt, as the salt is written."""
    from .encryption import _write_key_material

    _write_key_material(os.path.join(keys_dir, CHECK_NAME), value(salt, mac_key))


def problem(em: Any) -> str | None:
    """Why the manager *em* may not seal now, or None when it holds the workspace's key."""
    try:
        with open(os.path.join(em._keys_dir, "salt"), "rb") as fh:
            current = fh.read()
    except OSError as exc:
        return f"the workspace key cannot be read ({type(exc).__name__}); nothing was sealed"
    if current != em._salt:
        return (
            "the passphrase was rotated after this manager was made: open the workspace again with the new passphrase; nothing was sealed"
        )
    try:
        with open(os.path.join(em._keys_dir, CHECK_NAME), "rb") as fh:
            stored = fh.read()
    except FileNotFoundError:
        return None  # keys made before the check value existed: the salt was compared
    except OSError as exc:
        return f"the workspace key check cannot be read ({type(exc).__name__}); nothing was sealed"
    if stored[: len(current)] != current:
        return None  # a rotation stopped between its two key writes: the salt was compared
    if not hmac.compare_digest(stored, value(current, em._mac_key)):
        return "this manager's passphrase is not the workspace's passphrase: open the workspace with its passphrase; nothing was sealed"
    return None


def refuse(em: Any) -> None:
    """Raise :class:`WorkspaceKeyError` when the manager *em* does not hold the workspace's key now."""
    message = problem(em)
    if message is not None:
        raise WorkspaceKeyError(message)


__all__ = ["CHECK_NAME", "WorkspaceKeyError", "problem", "refuse", "value", "write"]
