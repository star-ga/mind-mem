# Copyright 2026 STARGA, Inc.
"""The check of a recall answer that left the process: an HMAC over cache key and value with a local key file.

Whoever can write to Redis could otherwise put text of their own in front of a
caller. The key file is created for its owner only, at
``~/.mind-mem/recall-cache.key``; ``MIND_MEM_RECALL_CACHE_KEY_FILE`` (an
absolute path, environment only) names another one, such as a copy that hosts
share. Without a usable key nothing is read from or written to Redis.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import secrets
import stat
import tempfile

__all__ = ["KEY_FILE_ENV", "load_key", "open_sealed", "seal"]

KEY_FILE_ENV = "MIND_MEM_RECALL_CACHE_KEY_FILE"
_KEY_BYTES = 32
_MAC_CHARS = 64


def _key_path() -> str:
    named = os.environ.get(KEY_FILE_ENV, "").strip()
    return named or os.path.join(os.path.expanduser("~"), ".mind-mem", "recall-cache.key")


def _create(path: str) -> None:
    """Put a new key at *path*, whole or not at all; a file that is already there stays."""
    folder = os.path.dirname(path)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=folder, prefix=".recall-cache-")  # mkstemp makes it 0600
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(secrets.token_bytes(_KEY_BYTES))
        with contextlib.suppress(FileExistsError):
            os.link(part, path)  # never over another process's key
    finally:
        os.unlink(part)


def load_key() -> bytes:
    """The bytes of the key file, which is created when it is missing.

    Raises:
        OSError: no file can be made or read there, or the file is not one to
            trust: a link or no regular file, readable by others, or shorter
            than 32 bytes. The message names the file and no byte of it.
    """
    path = _key_path()
    if not os.path.isabs(path):
        raise OSError(f"the recall cache key file needs an absolute path: {path!r}")
    if not os.path.lexists(path):
        _create(path)
    if os.path.islink(path):
        raise OSError(f"the recall cache key file is a link: {path}")
    with open(path, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and info.st_mode & 0o077):
            raise OSError(f"the recall cache key file must be a regular file of mode 0600: {path}")
        key = handle.read(4096)
    if len(key) < _KEY_BYTES:
        raise OSError(f"the recall cache key file is shorter than {_KEY_BYTES} bytes: {path}")
    return key


def _mac(key: bytes, name: str, value: str) -> str:
    # The length of the name goes in first, so no other split of the same bytes gives the same input.
    coded = name.encode("utf-8", "surrogatepass")
    body = len(coded).to_bytes(8, "big") + coded + value.encode("utf-8", "surrogatepass")
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def seal(key: bytes, name: str, value: str) -> str:
    """*value* as it is stored under the cache key *name*."""
    return f"{_mac(key, name, value)}:{value}"


def open_sealed(key: bytes, name: str, stored: str) -> str | None:
    """The value of *stored* when its MAC is the one of *name* and that value, else ``None``."""
    mac, mark, value = stored[:_MAC_CHARS], stored[_MAC_CHARS : _MAC_CHARS + 1], stored[_MAC_CHARS + 1 :]
    if mark != ":" or not mac.isascii() or not hmac.compare_digest(mac, _mac(key, name, value)):
        return None
    return value
