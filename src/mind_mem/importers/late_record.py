# Copyright 2026 STARGA, Inc.
"""The audit record of an import that ended before it wrote one.

``mm import`` writes its blocks, then one row of the audit chain that names them. A process that ends between the two
leaves quarantined blocks with no record, and the next run finds the blocks there and has nothing to import. So a run
leaves a note before its first block, and takes it away after its record (:func:`noted_run`). The next import finishes
each note of a run that ended (:func:`finish_notes`): a new row with the blocks that the run landed, which says that it was
written later and gives the time of the run.

A row that says something false is worse than a missing one. The note alone proves nothing of the ledgers here: a restore
and a copy can leave them behind. So a record is written only when this evidence chain admitted the batch after the note was
made, and when the audit chain here is the one that the run began with. In a database another node can land the same blocks:
there the evidence chain must name them as landed too. Every other note is listed as not known, and nothing is written.
Blocks with no note (an import of 5.0.7 or older, or a workspace without its ledgers) say nothing of a missing record.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Final

from ..deletion_journal import parse_time
from ..file_share import atomic_write, read_text
from ..observability import get_logger
from ..private_files import make_dirs, owner_only
from ..step_owner import has_ended, mark, running
from .quarantine import BATCH_FIELD, ImportQuarantineError, record_import_in_chain

__all__ = ["batches_in", "finish_notes", "noted_run"]

_log = get_logger("importers.late_record")
_NOTES: Final = os.path.join("memory", "import_pending")
_AUDIT: Final = os.path.join(".mind-mem-audit", "chain.jsonl")


def batches_in(blocks: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """``{id: batch}`` of *blocks*; an empty batch for a block that names none."""
    return {str(block["_id"]): str(block.get(BATCH_FIELD) or "") for block in blocks if block.get("_id")}


def _rows(path: str, word: str = "") -> Iterator[dict[str, Any]]:
    """The rows of the ledger at *path* whose line holds *word*."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if word in line:
                try:
                    row = json.loads(line)
                except ValueError:  # the verifier names a line that does not parse
                    continue
                if isinstance(row, dict):
                    yield row


@contextmanager
def noted_run(workspace: str, *, system: str, source_path: str, batch: str, ids: list[str]) -> Iterator[None]:
    """The blocks and the record of one import run lie inside of this block. A run that ends early leaves its note."""
    from ..audit_chain import AuditChain

    AuditChain(workspace)  # makes its folder
    audit = os.path.join(workspace, _AUDIT)
    with open(audit, "a", encoding="utf-8", opener=owner_only):  # there from now on: a run that finds none has lost it
        pass
    head = ""
    for row in _rows(audit):
        head = str(row.get("entry_hash"))
    key = uuid.uuid4().hex
    note = {"system": system, "source_path": source_path, "batch": batch, "ids": ids, "audit_head": head, "owner": mark(), "key": key}
    path = os.path.join(workspace, _NOTES, f"{key}.json")
    make_dirs(os.path.dirname(path))
    with running(key):
        atomic_write(path, json.dumps({**note, "at": datetime.now(timezone.utc).isoformat()}))
        yield
        os.unlink(path)


def _landed_here(workspace: str, note: Mapping[str, Any], at: datetime) -> tuple[bool, set[str]]:
    """Whether this evidence chain admitted the run of *note*, and the ids that it names as landed by it."""
    from ..governance_gate import PHASE_CLOSED

    admitted, landed = "", set[str]()
    for row in _rows(os.path.join(workspace, "memory", "evidence_chain.jsonl"), str(note["batch"])):
        meta, time = row.get("metadata"), parse_time(row.get("timestamp"))
        if not isinstance(meta, dict) or time is None or time < at:
            continue
        if meta.get("batch") == note["batch"] and meta.get("scope_owner") == note["owner"]:
            admitted = str(row.get("evidence_id"))
        elif admitted and meta.get("write_phase") == PHASE_CLOSED and meta.get("admission_evidence_id") == admitted:
            whole = meta.get("landed_count") == len(note["ids"])
            landed = set(note["ids"] if whole else () if meta.get("landed_truncated") else map(str, meta.get("landed") or ()))
    return bool(admitted), landed


def _finish(workspace: str, path: str, corpus_file: str, held: Callable[[], dict[str, str]], shared: bool) -> str:
    """Finish the note at *path*; its batch when it is not known whether the record is missing, else an empty text."""
    note = json.loads(read_text(path))
    at, batch = parse_time(note["at"]), str(note["batch"])
    if at is None or not has_ended(note["owner"], note["key"], at):
        return ""
    audit = os.path.join(workspace, _AUDIT)
    after = [row for row in _rows(audit, batch) if (time := parse_time(row.get("timestamp"))) and time >= at]
    if any(batch in str(row.get("reason")) for row in after):  # the run ended behind its record
        os.unlink(path)
        return ""
    landed = [block_id for block_id in note["ids"] if held().get(block_id) == batch]
    if not landed:  # it ended before its first block
        os.unlink(path)
        return ""
    admitted, named = _landed_here(workspace, note, at)
    head = note["audit_head"]
    # The run found an empty chain: with rows in it now, nobody can say whether it is still the same one.
    known = any(row.get("entry_hash") == head for row in _rows(audit, head)) if head else not any(_rows(audit))
    same_audit = os.path.isfile(audit) and known
    if not admitted or not same_audit or (shared and not named.issuperset(landed)):
        return batch
    record_import_in_chain(
        workspace,
        system=note["system"],
        source_path=note["source_path"],
        batch=batch,
        block_ids=landed,
        corpus_file=corpus_file,
        late_for=note["at"],
    )
    os.unlink(path)
    _log.info("import_recorded_late", batch=batch, blocks=len(landed))
    return ""


def finish_notes(workspace: str, *, corpus_file: str, held: Callable[[], dict[str, str]], shared: bool) -> tuple[str, ...]:
    """Write the missing record of each run that ended early; the batches of which it is not known whether one is missing.

    *held* gives the batch of each imported block in the store, and is called only for such a note. *shared* is true for a
    store that other nodes can write to.

    Raises:
        ImportQuarantineError: a record is missing and could not be written.
    """
    from ..mind_filelock import FileLock, LockTimeout

    folder = os.path.join(workspace, _NOTES)
    if not os.path.isdir(folder) or not (names := sorted(name for name in os.listdir(folder) if name.endswith(".json"))):
        return ()
    not_known = []
    try:
        with FileLock(os.path.join(workspace, "memory", "late_rows")):  # two runs never write one record two times
            for name in names:
                path = os.path.join(folder, name)
                try:
                    batch = _finish(workspace, path, corpus_file, held, shared) if os.path.isfile(path) else ""
                except (ValueError, KeyError, TypeError) as exc:  # one note that does not parse stops no other one
                    _log.warning("import_note_not_read", note=name, error=type(exc).__name__)
                    batch = f"note {name}"
                not_known += [batch] if batch else []
    except LockTimeout as exc:
        raise ImportQuarantineError(f"the audit record of an earlier import is missing and could not be written ({exc})") from exc
    return tuple(not_known)
