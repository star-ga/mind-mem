# Copyright 2026 STARGA, Inc.
"""The records and gaps a corpus write can change, scanned from the first header before the change.

``apply_writes.note_file_write`` compares the segments and gaps of a file's
text before and after each write. A full scan of both texts is Python work
per record, so seeding N records into one file cost O(N^2). The lines both
texts share up to a record header give both scans the same entries and the
same state at that header, so only the tails from that header are scanned.

:func:`write_parts` returns ``(segments_before, segments_after, gaps_before,
gaps_after)``. They are either the full maps or the tail maps. A tail map
holds every key whose value differs, and agrees with the full map on each key
it holds and on whether each *stamp* id is in the text after. When that cannot
be shown cheaply (no shared header, an id of the tail or of *stamp* also named
in the shared head), the full maps are returned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .record_gaps import GAP, gaps

_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")
#: Non-header ``[`` lines looked at, and head probes made, before the full scan is used instead.
_MAX_PROBES = 64

Parts = tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]


def _full(before: str, after: str) -> Parts:
    from .apply_writes import record_segments

    return record_segments(before), record_segments(after), gaps(before), gaps(after)


def _shared_prefix(a: str, b: str) -> int:
    """The length of the longest common prefix of *a* and *b* (binary search on C-speed compares of the open window)."""
    lo, hi = 0, min(len(a), len(b))
    if b.startswith(a[:hi]):  # an append, the common case: one compare, no search
        return hi
    while lo < hi:  # a[:lo] == b[:lo]; only the window [lo, mid) is copied, so the copies total O(len)
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _last_shared_header(text: str, shared: int) -> int:
    """The start of the last header line whose text and newline lie in ``text[:shared]``; ``-1`` when there is none."""
    end = shared
    for _ in range(_MAX_PROBES):
        nl = text.rfind("\n[", 0, end)
        start = nl + 1 if nl >= 0 else (0 if text.startswith("[") else -1)
        if start < 0:
            return -1
        line_end = text.find("\n", start)
        if 0 <= line_end < shared and _HEADER.match(text[start:line_end].strip()):
            return start
        if start == 0:
            return -1
        end = nl
    return -1


def write_parts(before: str, after: str, stamp: Iterable[str] = ()) -> Parts:
    """The segment and gap maps of *before* and *after* that :func:`note_file_write` compares (see the module text)."""
    start = _last_shared_header(before, _shared_prefix(before, after))
    if start < 0:
        return _full(before, after)
    from .apply_writes import record_segments

    tail_b, tail_a = before[start:], after[start:]
    parts = (record_segments(tail_b), record_segments(tail_a), gaps(tail_b), gaps(tail_a))
    keys = {key[len(GAP) :] if key.startswith(GAP) else key for part in parts for key in part} | set(stamp)
    # keep: the "" guard and the strict < in _last_shared_header both say "the tail starts at a header"; no test can see them
    if "" in keys or _named_in_head(before, start, keys):
        return _full(before, after)  # an entry of the head may hold the key first (setdefault order): scan it all
    return parts


def _named_in_head(text: str, start: int, keys: set[str]) -> bool:
    """Whether ``text[:start]`` names any of *keys* as ``[<key>]`` (a superset of holding it as a header)."""
    if len(keys) > _MAX_PROBES:  # a wide change: the full scan costs about what the probes would
        return True
    return any(text.find(f"[{key}]", 0, start) >= 0 for key in keys)
