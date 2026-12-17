# Copyright 2026 STARGA, Inc.
"""Does ``mind-mem.json`` name the recall replay sampler (P7390)? A byte scan, remembered per file state.

The serving path asks this on every recall. With the flag off it must stay free: a hit
costs one ``stat``, no open, no read, no parse, no log and no clock. A scan is trusted
again only when it ran at least ``_SETTLED_NS`` after the file was last written, so an
edit inside one file-time tick (same size, same mtime) is never hidden by a stale entry.
"""

from __future__ import annotations

import os
import threading
import time

#: Prefix of mind-mem.json that is scanned for the sampler key; a config larger than this is not scanned past it.
CONFIG_PEEK_BYTES = 1 << 20
_SETTLED_NS = 2_000_000_000
_MAX_ENTRIES = 64
_scans: dict[str, tuple[tuple[int, int, int], bool]] = {}
_lock = threading.Lock()


def config_names_sampler(workspace: str) -> bool:
    """True when ``<workspace>/mind-mem.json`` mentions the sampler key; False when it is absent or unreadable."""
    path = os.path.join(workspace, "mind-mem.json")
    try:
        info = os.stat(path)
    except OSError:
        return False
    stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
    with _lock:
        cached = _scans.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    try:
        with open(path, "rb") as handle:
            found = b"replay_sample" in handle.read(CONFIG_PEEK_BYTES)
    except OSError:
        return False
    if time.time_ns() - info.st_mtime_ns >= _SETTLED_NS:
        with _lock:
            _scans.pop(path, None)
            while len(_scans) >= _MAX_ENTRIES:
                _scans.pop(next(iter(_scans)))
            _scans[path] = (stamp, found)
    return found
