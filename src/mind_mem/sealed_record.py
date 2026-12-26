# Copyright 2026 STARGA, Inc.
"""One sealed record of the default form: an HMAC-SHA256 keystream under encrypt-then-MAC. See :mod:`mind_mem.encryption`.

``MMENC1(6) | nonce(16) | ciphertext | MAC(32)``. Pure functions of keys and bytes: no file, no passphrase.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
from typing import Literal

_NONCE_SIZE = 16
_MAC_SIZE = 32  # HMAC-SHA256
_MAGIC = b"MMENC1"  # mind-mem encrypted v1

# Hard cap on a single encrypt/decrypt payload. The keystream XOR is a
# pure-Python per-byte loop, so an unbounded input blocks the event loop /
# exhausts memory (DoS). 256 MiB is far above any real memory block while
# still bounding worst-case work. Override only with eyes open.
_MAX_PAYLOAD_BYTES = 256 * 1024 * 1024

#: The two forms of a record: the text alone, or with the path of its file before it.
Form = Literal["plain", "with its path"]


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """Generate a keystream using HMAC-SHA256 in counter mode.

    Pure-Python counter-mode keystream with HMAC-SHA256 as the PRF (NOT
    AES). Each block is HMAC(key, nonce || counter); blocks are concatenated
    and truncated to ``length``.
    """
    stream = bytearray()
    counter = 0
    while len(stream) < length:
        block_input = nonce + struct.pack(">Q", counter)
        block = hmac.new(key, block_input, hashlib.sha256).digest()
        stream.extend(block)
        counter += 1
    return bytes(stream[:length])


def _xor_bytes(data: bytes, keystream: bytes) -> bytes:
    """XOR two byte sequences."""
    return bytes(a ^ b for a, b in zip(data, keystream))


#: A record that carries the path of its file has a MAC key of its own, so the two forms are never read as one another.
#: An earlier version finds the header of a sealed file in both, and refuses the form that it does not know.
_PATH_LABEL = b"record with its path"


def _path_key(mac_key: bytes) -> bytes:
    return hmac.new(mac_key, _PATH_LABEL, hashlib.sha256).digest()


def _with_path(path: str, plaintext: bytes) -> bytes:
    name = path.encode("utf-8", "surrogateescape")  # a file system can hold a name that is no UTF-8
    return struct.pack(">H", len(name)) + name + plaintext


def _split_path(held: bytes) -> tuple[bytes, str]:
    end = 2 + struct.unpack(">H", held[:2])[0]
    return held[end:], held[2:end].decode("utf-8", "surrogateescape")


def _seal_with(pair: tuple[bytes, bytes], plaintext: bytes, path: str | None = None) -> bytes:
    """Seal *plaintext* with the keys *pair*: encrypt-then-MAC, the MAC covers the nonce and the ciphertext.

    With *path* the record carries it before the text, sealed and under the MAC (see :mod:`mind_mem.sealed_list`).
    """
    if len(plaintext) > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"plaintext exceeds {_MAX_PAYLOAD_BYTES} byte encrypt cap")
    nonce, held = os.urandom(_NONCE_SIZE), plaintext if path is None else _with_path(path, plaintext)
    ciphertext = _xor_bytes(held, _keystream(pair[1], nonce, len(held)))
    mac_key = pair[0] if path is None else _path_key(pair[0])
    return _MAGIC + nonce + ciphertext + hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()


def _form_with(mac_key: bytes, data: bytes) -> Form | None:
    """The form of the sealed *data* when *mac_key* made its MAC (compared in constant time), else ``None``."""
    if data[: len(_MAGIC)] != _MAGIC or len(data) < len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE:
        return None
    body, mac = memoryview(data)[len(_MAGIC) : -_MAC_SIZE], data[-_MAC_SIZE:]
    if hmac.compare_digest(mac, hmac.new(mac_key, body, hashlib.sha256).digest()):
        return "plain"
    if hmac.compare_digest(mac, hmac.new(_path_key(mac_key), body, hashlib.sha256).digest()):
        return "with its path"
    return None


def _open_record(pair: tuple[bytes, bytes], data: bytes) -> tuple[bytes, str | None] | None:
    """What the sealed *data* holds and the path that it carries, or ``None`` when its MAC is not one of the keys *pair*."""
    form = _form_with(pair[0], data)
    if form is None:
        return None
    nonce, ciphertext = data[len(_MAGIC) : len(_MAGIC) + _NONCE_SIZE], data[len(_MAGIC) + _NONCE_SIZE : -_MAC_SIZE]
    held = _xor_bytes(ciphertext, _keystream(pair[1], nonce, len(ciphertext)))
    return (held, None) if form == "plain" else _split_path(held)


def _open_with(pair: tuple[bytes, bytes], data: bytes) -> bytes | None:
    """What the sealed *data* holds, or ``None`` when its MAC is not one of the keys *pair*."""
    opened = _open_record(pair, data)
    return None if opened is None else opened[0]
