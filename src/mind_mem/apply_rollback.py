# Copyright 2026 STARGA, Inc.
"""The fourth door of the one undo (:mod:`mind_mem.apply_undo`): the operator rollback of a committed apply, all or nothing.

The sealed journal of the apply says what to put back. It must be the one that
the apply recorded, no record may have changed since, and its journal goes back
into the WAL folder before the first write, so a crash is completed by a replay.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from . import undo_journal
from .apply_undo import _named, _scope, _target, _with_rows
from .journal_check import names_outside
from .record_undo import ALL_OR_NONE, UndoResult, UndoWindowBusy, undo_records
from .undo_journal import COMMITTED, UNDONE


def _altered(ws: str, snap_dir: str) -> str:
    """Why the sealed state of *snap_dir* does not match the evidence chain; empty when it does, or the apply recorded none."""
    from .evidence_objects import EvidenceChain
    from .landed_text import sealed_states

    chain = os.path.join(ws, "memory", "evidence_chain.jsonl")
    if not os.path.isfile(chain):
        return ""
    recorded = sealed_states(EvidenceChain(store_path=chain)).get(os.path.basename(os.path.normpath(snap_dir)))
    return undo_journal.altered_state(snap_dir, recorded) if recorded else ""


def rollback_applied(ws: str, snap_dir: str, metadata: dict[str, Any], reason: str = "") -> str | None:
    """The operator rollback of the applied apply of *snap_dir*: ``None`` when done, else the refusal (nothing changed)."""
    from .apply_writes import note_kept

    journal, why = undo_journal.load_sealed(snap_dir)
    if journal is None:
        snap = os.path.basename(os.path.normpath(snap_dir))
        return (
            f"{why}; snapshot {snap} cannot be undone record by record. Correct its records with a new proposal, which keeps later writes"
        )
    if journal.status != COMMITTED:
        return f"the apply of this snapshot is {journal.status}, not committed; nothing to roll back"
    if outside := names_outside(ws, journal):
        return f"{outside}; nothing was changed"
    full = _with_rows(ws, journal)
    if not full.records:
        return "the apply changed no record, so a rollback would change nothing"
    if altered := _altered(ws, snap_dir):
        return f"{altered}. A rollback would write its text into the corpus; correct the records with a new proposal"
    base, opened = _scope(ws, snap_dir, "ROLLBACK", "rollback", metadata), []

    @contextmanager
    def scope(plan: UndoResult) -> Iterator[None]:
        with base(plan):
            opened.append(undo_journal.reopen(ws, journal, "rollback", reason))  # before the first write, fsynced
            yield

    try:
        result = undo_records(ws, full, ALL_OR_NONE, target=_target(ws), scope=scope)
    except UndoWindowBusy as busy:
        for path in opened:  # nothing was written (the Postgres transaction runs first and rolled back)
            undo_journal.close_rollback(path, snap_dir, "refused")
        return f"no undo is pending and the apply stays committed, because {busy}; run the rollback again later"
    note_kept(result.kept)
    if result.refused:
        named = _named([f"{bid} ({reason})" for bid, reason in sorted(result.kept.items())])
        if set(result.kept.values()) == {"duplicate_id"}:
            return f"a file holds an id two times since this apply, so it is not clear which record to undo: {named}"
        return f"records changed after this apply (later writes); a rollback would undo them: {named}"
    for path in opened:  # pending until rollback_finish has written the receipt and the proposal status
        undo_journal.set_status(path, UNDONE)
    return None
