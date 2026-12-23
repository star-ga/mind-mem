# Copyright 2026 STARGA, Inc.
"""The frame rule and the order rule of the good-passphrase run-time pin (see ``tests/_f6_sweep.py``).

FRAME RULE: for each open of a file of the set, the hook records the reader
frame: the innermost ``src/mind_mem`` frame outside the PASS files
(``_f6_sweep.PASS_FILES``). The reader frame is allowed when it is a frame of a
store file, of ``storage/``, or a row of ``READER_ROWS`` or ``RAW_OPEN_ROWS``.

ORDER RULE: for each open whose reader frame is a row, the STARTER of the row
started the store of a root that holds the file before the open, in the same
entry run. The starter is the row itself, or the one function that
:data:`STARTERS` names for it ("store" for a helper of a store: any start of
that root). The door start is not the starter of a row. A start that an open
``starts_once`` block shares (a ``shared`` event) is a start of its frame only
when the run did start that root before it.
"""

from __future__ import annotations

import os
from typing import Any

from _f6_lists import RAW_OPEN_ROWS, READER_ROWS

#: Files whose frames read for a store or the seam: allowed with no order rule.
#: ``sealed_ids.py`` is the id lookup of the encrypted store, which alone calls it.
STORE_FRAMES = ("block_store.py:", "block_store_encrypted.py:", "sealed_ids.py:", "storage/")
#: The starter of a row, when it is not the row itself: row -> ``file:function`` that starts the store, or "store".
_VALIDATOR = "validate_py.py:__init__"  # a method of the Validator: the constructor starts the root, one time for the run
STARTERS: dict[str, str] = {
    "admissibility.py:_parse_statuses": "admissibility.py:live_statuses",
    "proposal_sink.py:write_proposal_status": "store",  # under the proposal's lock, after the find of the proposal started
    "sqlite_index.py:_index_file": "sqlite_index.py:build_index",
    "sqlite_index.py:_file_hash": "sqlite_index.py:build_index",
    "capture.py:plan": "store",  # the store that land_signals starts, or the one that the open call holds
    "apply_writes.py:note_file_write": "store",
    "block_lookup.py:_content": "store",
    "block_lookup.py:_of_sealed": "store",
    # get_block's walk: its callers pass the reader that ``_direct_reader`` started for the walk, one start for all files.
    "mcp/tools/memory_ops.py:_read_direct_source": "mcp/tools/memory_ops.py:_direct_reader",
    "derivation_corpora.py:_files": "store",  # the reader of the store that the corpus of the erase plan started
    **{f"validate_py.py:{m}": _VALIDATOR for m in ("_check_blocks", "_check_provenance", "_check_signatures_v11")},
    **{f"validate_py.py:{m}": _VALIDATOR for m in ("_check_cross_refs", "_check_file_structure", "_check_proposed_fingerprints")},
}


def src_name(path: str, src: str, paths=os.path) -> str:
    """*path* as a row spells it: relative to *src*, with ``/`` on every system (*paths*: its path rules); empty outside *src*."""
    return paths.relpath(path, src).replace(paths.sep, "/") if path.startswith(src + paths.sep) else ""


def handed(name: str, frame, src: str) -> bool:
    """True for the per-file reader that the encrypted store hands out, called from outside the stores.

    The walk above it chose the file, so that walk is the reader frame of the open.
    """
    up = frame.f_back
    stores = ("block_store.py", "block_store_encrypted.py")
    called = src_name(os.path.realpath(up.f_code.co_filename), src) if up is not None else "block_store.py"
    return (name, frame.f_code.co_name) == ("block_store_encrypted.py", "_parse_maybe_encrypted") and called not in stores


def pin_problems(seen: dict[str, Any]) -> list[str]:
    """Each open of the run that breaks the frame rule or the order rule, by reader frame (empty: the pin holds)."""
    problems: list[str] = []
    starts: list[tuple[str, str]] = []
    for event in seen.get("events", []):
        kind, where, frame = event
        if kind == "start":
            starts.append((where, frame))
            continue
        if kind == "shared":
            if any(where == root for root, _f in starts):
                starts.append((where, frame))
            continue
        if frame.startswith(STORE_FRAMES):
            continue
        if frame not in READER_ROWS and frame not in RAW_OPEN_ROWS:
            problems.append(f"frame: {frame} is not a store, the seam or a row")
            continue
        starter = STARTERS.get(frame, frame)
        held = [f for root, f in starts if where == root or where.startswith(root + os.sep)]
        if not (held if starter == "store" else starter in held):
            problems.append(f"order: {frame} opened {os.path.basename(where)} before its starter {starter} started the root")
    return sorted(set(problems))
