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
that root). The door start is not the starter of a row.
Inside ``corpus_files.starts_once`` a row that asks for a store that its search
started takes that start: it counts for the row when the run did start the root.
"""

from __future__ import annotations

import os
from typing import Any

from _f6_lists import RAW_OPEN_ROWS, READER_ROWS

#: Files whose frames read for a store or the seam: allowed with no order rule.
STORE_FRAMES = (
    "block_store.py:",
    "block_store_encrypted.py:",
    "storage/",
    "sealed_list.py:",
    "sealed_list_whole.py:",
    "sealed_file.py:",
    "sealed_walk.py:",
    "key_rotation.py:",
)
#: The starter of a row, when it is not the row itself: row -> ``file:function`` that starts the store, or "store".
_VALIDATOR = "validate_py.py:__init__"  # a method of the Validator: the constructor starts the root, one time for the run
STARTERS: dict[str, str] = {
    "admissibility.py:_parse_statuses": "admissibility.py:live_statuses",
    "proposal_ids.py:first_holder": "apply_engine.py:find_proposal",
    "sqlite_index.py:_index_file": "sqlite_index.py:build_index",
    "sqlite_index.py:_file_hash": "sqlite_index.py:build_index",
    "file_stamp.py:digest_of": "store",
    "capture.py:plan": "capture.py:land_signals",
    "tree_files.py:read_inside": "agent_bridge.py:scan",
    "apply_writes.py:note_file_write": "store",
    "block_lookup.py:get_by_id_in_file": "store",
    **{f"validate_py.py:{m}": _VALIDATOR for m in ("_check_blocks", "_check_provenance", "_check_signatures_v11")},
    **{f"validate_py.py:{m}": _VALIDATOR for m in ("_check_cross_refs", "_check_file_structure", "_check_proposed_fingerprints")},
}


def src_name(path: str, src: str, paths=os.path) -> str:
    """*path* as a row spells it: relative to *src*, with ``/`` on every system (*paths*: its path rules); empty outside *src*."""
    return paths.relpath(path, src).replace(paths.sep, "/") if path.startswith(src + paths.sep) else ""


class SharedStarts:
    """``corpus_files._STARTED`` for the pin: it calls *tell* with the root when a reader takes a start that its search made."""

    def __init__(self, real, tell, held=None):
        self.real, self.tell, self.held = real, tell, held
        self.set, self.reset = real.set, real.reset

    def get(self):
        held = self.real.get()
        return None if held is None else SharedStarts(self.real, self.tell, held)

    def add(self, key):
        self.held.add(key)

    def __contains__(self, key):
        if key in self.held:
            self.tell(key[1] or key[0])
        return key in self.held


def share_starts(tell) -> None:
    """Install :class:`SharedStarts` in the seam, and *tell* too when a reader opens files with the store that its door started."""
    import mind_mem.storage.corpus_files as corpus_files

    corpus_files._STARTED = SharedStarts(corpus_files._STARTED, tell)
    real = corpus_files.opened_store

    def opened_store(workspace, start):
        made = []
        store = real(workspace, lambda: made.append(1) or start())
        if not made:
            tell(workspace)
        return store

    corpus_files.opened_store = opened_store


def pin_problems(seen: dict[str, Any]) -> list[str]:
    """Each open of the run that breaks the frame rule or the order rule, by reader frame (empty: the pin holds)."""
    problems: list[str] = []
    starts: list[tuple[str, str]] = []
    for event in seen.get("events", []):
        kind, where, frame = event
        if kind == "start":
            starts.append((where, frame))
            continue
        if kind == "shared":  # a start that the run did not make is no start
            starts.extend([(where, frame)] if any(root == where for root, _ in starts) else [])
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
