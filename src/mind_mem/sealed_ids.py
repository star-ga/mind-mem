# Copyright 2026 STARGA, Inc.
"""Which block ids a sealed file holds, remembered in this process, so a lookup does not decrypt a file it has read.

A create looks its id up in every corpus file. A plain file answers from its text; a sealed one had to be decrypted and
parsed each time, so a create cost one decrypt for each sealed file.

An entry is found by the file's own MAC under the key of the caller, and that MAC is checked against the bytes on every
lookup. So a changed file, a damaged one, another key and a file that only a retained salt opens are never answered from
here: they take the full read, which refuses where it has to. The ids are held in memory only and are never written.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

from .block_parser import _parse_content
from .encryption import _ENVELOPE_SIZE, _MAC_SIZE, _MAGIC, _MAX_PAYLOAD_BYTES
from .file_share import open_bytes

if TYPE_CHECKING:
    from .encryption import EncryptionManager

#: Files remembered at once; the one unused for the longest time goes first.
MAX_FILES = 20_000

_known: OrderedDict[bytes, frozenset[str]] = OrderedDict()
_lock = threading.Lock()


def _verified_mac(em: EncryptionManager, data: bytes) -> bytes | None:
    """The MAC of the sealed record *data* when it verifies under the current key of *em*, else ``None``."""
    if not data.startswith(_MAGIC) or not _ENVELOPE_SIZE <= len(data) <= _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE:
        return None
    mac = hmac.new(em._mac_key, memoryview(data)[len(_MAGIC) : -_MAC_SIZE], hashlib.sha256).digest()
    return mac if hmac.compare_digest(mac, data[-_MAC_SIZE:]) else None


def _ids(em: EncryptionManager, data: bytes, mac: bytes, path: str) -> frozenset[str]:
    with _lock:
        found = _known.get(mac)
        if found is not None:
            _known.move_to_end(mac)
            return found
    text = em.decrypt(data).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    found = frozenset(str(block.get("_id")) for block in _parse_content(text, path))
    with _lock:
        _known[mac] = found
        while len(_known) > MAX_FILES:
            _known.popitem(last=False)
    return found


def absent(em: EncryptionManager, path: str, block_id: str) -> bool:
    """True when the sealed file *path* verifies under the key of *em* and holds no block *block_id*.

    False says only that the caller has to read the file: it may hold the block, be plain, be gone or not open.
    """
    try:
        with open_bytes(path) as fh:
            head = fh.read(len(_MAGIC))
            if head != _MAGIC:
                return False
            data = head + fh.read(_MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE)
    except FileNotFoundError:
        return False
    mac = _verified_mac(em, data)
    return mac is not None and block_id not in _ids(em, data, mac, path)
