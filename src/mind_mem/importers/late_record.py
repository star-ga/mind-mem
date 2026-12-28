# Copyright 2026 STARGA, Inc.
"""The audit record of an import that ended before it wrote one.

``mm import`` writes its blocks, then one row of the audit chain that names them. A process that ends between the two
leaves quarantined blocks with no record, and the next run finds the blocks there and has nothing to import. Each block
carries the batch that wrote it (``ImportBatch``). So a run that skips a block looks for the record of its batch, and
writes the missing one (:func:`record_missing`): a new row with the blocks that the store holds of that batch, which says
that it was written later and gives the time of the batch.

A row of 5.0.8 names its batch. One of an older release does not, and is found by its time: it follows the admission of
its batch, and no other import of the same source system lies between.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any, Final

from ..deletion_journal import parse_time
from ..observability import get_logger
from ..step_owner import has_ended
from .quarantine import BATCH_FIELD, ImportQuarantineError, record_import_in_chain

__all__ = ["batches_in", "record_missing"]

_log = get_logger("importers.late_record")

#: What a row says of the time of a batch whose admission the evidence chain does not hold.
UNKNOWN_TIME: Final = "unknown time"


def batches_in(blocks: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """``{id: batch}`` of *blocks*; an empty batch for a block that names none."""
    return {str(block["_id"]): str(block.get(BATCH_FIELD) or "") for block in blocks if block.get("_id")}


def _lines(path: str, word: str) -> Iterator[dict[str, Any]]:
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


def _admissions(workspace: str, system: str) -> list[tuple[datetime, str, dict[str, Any]]]:
    """``(time, batch, evidence row)`` of each import of *system* that the gate admitted, in order."""
    out = []
    for row in _lines(os.path.join(workspace, "memory", "evidence_chain.jsonl"), '"batch"'):
        meta = row.get("metadata")
        if isinstance(meta, dict) and meta.get("system") == system and (at := parse_time(row.get("timestamp"))):
            out.append((at, str(meta.get("batch")), row))
    return out


def _unrecorded(workspace: str, system: str, batches: Iterable[str]) -> dict[str, str]:
    """``{batch: its time}`` of those *batches* whose run ended and has no row in the audit chain."""
    rows = list(_lines(os.path.join(workspace, ".mind-mem-audit", "chain.jsonl"), f'"importer:{system}"'))
    reasons = [str(row.get("reason")) for row in rows]
    missing = [batch for batch in batches if not any(batch in reason for reason in reasons)]
    if not missing:
        return {}
    unnamed = [at for row, reason in zip(rows, reasons) if "IMPB-" not in reason and (at := parse_time(row.get("timestamp")))]
    admitted = _admissions(workspace, system)
    out: dict[str, str] = {}
    for batch in missing:
        runs = [n for n, (_at, name, _row) in enumerate(admitted) if name == batch]
        if not runs:  # imported before the gate admitted imports: any row that names no batch can be its record
            if not unnamed:
                out[batch] = UNKNOWN_TIME
            continue
        ends = {n: admitted[n + 1][0] if n + 1 < len(admitted) else datetime.max.replace(tzinfo=timezone.utc) for n in runs}
        if any(admitted[n][0] <= at < ends[n] for n in runs for at in unnamed):
            continue
        at, _name, row = admitted[runs[-1]]
        if has_ended(row["metadata"].get("scope_owner"), batch, at):
            out[batch] = at.isoformat()
    return out


def record_missing(workspace: str, *, system: str, source_path: str, corpus_file: str, kept: Iterable[str], held: Mapping[str, str]) -> int:
    """Write the record of each batch that wrote a block of *kept* and has none; how many were written.

    *kept* are the ids that this run found in the store, *held* the batch of every imported block (:func:`batches_in`).

    Raises:
        ImportQuarantineError: a record is missing and could not be written.
    """
    from ..mind_filelock import FileLock, LockTimeout

    wanted = sorted({held.get(block_id, "") for block_id in kept} - {""})
    if not wanted or not _unrecorded(workspace, system, wanted):
        return 0
    try:
        with FileLock(os.path.join(workspace, "memory", "late_rows")):  # two runs never write one record two times
            found = _unrecorded(workspace, system, wanted)
            for batch, time in found.items():
                ids = [block_id for block_id, of_batch in held.items() if of_batch == batch]
                record_import_in_chain(
                    workspace,
                    system=system,
                    source_path=source_path,
                    batch=batch,
                    block_ids=ids,
                    corpus_file=corpus_file,
                    late_for=time,
                )
                _log.info("import_recorded_late", batch=batch, blocks=len(ids))
    except LockTimeout as exc:
        raise ImportQuarantineError(f"the audit record of an earlier import is missing and could not be written ({exc})") from exc
    return len(found)
