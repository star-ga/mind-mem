# Copyright 2026 STARGA, Inc.
"""What is wrong with the header of a ``.safetensors`` file: read as its loader reads it, before any loader does.

A name that stands two times is refused. JSON readers keep the last of the two,
so a second ``__metadata__`` hid the keys of the first one from this check. The
tensors must cover the data of the file from its first byte to its last, one
after the other, as the format asks.
"""

from __future__ import annotations

import json
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any

MAX_HEADER_BYTES = 100 * 1024 * 1024
_EXECUTABLE = ("code", "script", "exec", "eval", "python")


def problems_of(path: Path) -> list[str]:
    """One text for each problem of the header of *path*; empty when it is well formed. A read error reaches the caller."""
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        prefix = f.read(8)
        if len(prefix) != 8:
            return ["truncated header length"]
        (length,) = struct.unpack("<Q", prefix)
        if length > MAX_HEADER_BYTES:
            return [f"header size {length} bytes (suspicious, >100MB)"]
        raw = f.read(length)
    if len(raw) != length:
        return [f"truncated header: {len(raw)} of {length} bytes"]
    repeated: list[str] = []

    def held(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        repeated.extend(name for name, count in Counter(name for name, _value in pairs).items() if count > 1)
        return dict(pairs)

    header = json.loads(raw, object_pairs_hook=held)
    if repeated:
        return [f"repeated name in the header: the name {name[:120]!r} stands two times or more" for name in repeated[:5]]
    if not isinstance(header, dict):
        return [f"the header is no JSON object ({type(header).__name__})"]
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict):
        return [f"__metadata__ is no JSON object ({type(meta).__name__})"]
    found = [f"suspicious metadata key {key}" for key in meta if any(word in key.lower() for word in _EXECUTABLE)]
    return found + _place_problems(header, size - 8 - length)


def _place_problems(tensors: dict[str, Any], data_size: int) -> list[str]:
    """The tensors whose place in the data is wrong; the first gap or overlap, because each later place depends on it."""
    places: list[tuple[int, int, str]] = []
    for name, entry in tensors.items():
        place = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not isinstance(place, list) or len(place) != 2 or not all(type(n) is int for n in place) or not 0 <= place[0] <= place[1]:
            return [f"tensor {name[:120]!r} has no valid data_offsets"]
        places.append((place[0], place[1], name))
    end = 0
    for start, stop, name in sorted(places):
        if start != end:
            return [f"tensor {name[:120]!r} starts at byte {start} of the data, not at {end} where the one before it ends"]
        end = stop
    return [] if end == data_size else [f"the tensors cover {end} bytes, the file holds {data_size}"]
