# Copyright 2026 STARGA, Inc.
"""A lifecycle change and its ledger rows are one step: what the change did not record, the next sweep does.

A tier change is a row of a database, an archived block is a change of two files, and the receipt of each is a row in two
ledgers (:mod:`mind_mem.lifecycle_evidence`). A process that ends after the change left a block that lost its place with
nothing that says so. So the change is noted before its receipt is due, and the note goes when both rows are written:

* the tier ladder notes it in its own database, in the transaction of the change (:func:`note`);
* an archive run writes one file with all of its changes before it moves a block (:func:`begin_run`).

Only a change that is known to have happened gets a receipt later. The note of a tier change is in the transaction of the
change. The file of an archive run names the blocks that left their file, once they did. A block that is in the archive and
not in its file, and that the run does not name, can have been taken out by another hand: it is kept as not known.

The next sweep looks for notes of a process that ended (:func:`settle_tiers`, :func:`settle_runs`). Each change has an
id that both rows carry, so a sweep writes only the row that is missing. Such a row says ``recorded_late``, with the
time of the change in ``changed_at`` (``late_for`` in the audit chain).

All of it runs only with ``lifecycle_evidence.enabled``. Without it there is no table, no file and no note.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Final

from .deletion_journal import parse_time
from .file_share import atomic_write, read_text
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger
from .private_files import make_dirs
from .step_owner import has_ended, mark, running

if TYPE_CHECKING:
    from .connection_manager import ConnectionManager
    from .lifecycle_evidence import LifecycleRecorder

__all__ = ["ArchiveRun", "Change", "begin_run", "not_known", "note", "record_tier", "settle_runs", "settle_tiers"]

_log = get_logger("lifecycle_pending")

_SCHEMA: Final = "CREATE TABLE IF NOT EXISTS lifecycle_pending (change_id TEXT PRIMARY KEY, change TEXT NOT NULL)"
_NOT_KNOWN: Final = ".not_known"
_RUNS: Final = os.path.join("memory", "lifecycle_pending")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Change:
    """One lifecycle change: what :meth:`LifecycleRecorder.record` is told of it, its id, its time and its process."""

    verb: str
    block_id: str
    subject: str
    door: str
    reason: str
    detail: Mapping[str, Any]
    target_file: str = ""
    change_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    at: str = field(default_factory=_now)
    owner: str = field(default_factory=mark)

    @property
    def has_ended(self) -> bool:
        since = parse_time(self.at)
        return since is None or has_ended(self.owner, self.change_id, since)


def _record(workspace: str, recorder: LifecycleRecorder, change: Change, *, late: bool) -> bool:
    """Write the receipt of *change*; a *late* one only where a ledger does not hold it. True when both ledgers have it."""
    ledgers = (os.path.join("memory", "evidence_chain.jsonl"), os.path.join(".mind-mem-audit", "chain.jsonl"))
    evidence, sidecar = (not late or not _holds(os.path.join(workspace, name), change.change_id) for name in ledgers)
    return recorder.record(
        change.verb,
        change.block_id,
        subject=change.subject,
        door=change.door,
        target_file=change.target_file,
        reason=change.reason,
        detail=change.detail,
        change_id=change.change_id,
        late_for=change.at if late else "",
        rows=(evidence, sidecar),
    )


def _holds(path: str, change_id: str) -> bool:
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8", errors="replace") as handle:
        return any(change_id in line for line in handle)


@contextmanager
def _kept_for_later(what: str) -> Iterator[None]:
    """A receipt never stops the sweep that earned it. The note stays, so the next sweep tries again."""
    try:
        yield
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, LockTimeout) as exc:
        _log.warning("lifecycle_receipt_pending", what=what, error=type(exc).__name__)


@contextmanager
def _one_sweep(workspace: str) -> Iterator[None]:
    """Two sweeps never write one row two times."""
    make_dirs(folder := os.path.join(workspace, "memory"))
    with FileLock(os.path.join(folder, "late_rows")):
        yield


# --------------------------------------------------------------------------- The tier ladder


def note(conn: sqlite3.Connection, change: Change | None) -> None:
    """In the transaction of the tier change, before its commit."""
    if change is not None:
        conn.execute(_SCHEMA)
        conn.execute("INSERT INTO lifecycle_pending (change_id, change) VALUES (?, ?)", (change.change_id, json.dumps(asdict(change))))


def record_tier(workspace: str, recorder: LifecycleRecorder, db: ConnectionManager, change: Change, *, late: bool = False) -> None:
    """The receipt of a tier change that landed, then its note goes. A receipt that fails keeps the note."""
    if _record(workspace, recorder, change, late=late):
        with _kept_for_later("tier change"), db.write_lock:
            conn = db.get_write_connection()
            conn.execute("DELETE FROM lifecycle_pending WHERE change_id = ?", (change.change_id,))
            conn.commit()


def _noted(db: ConnectionManager) -> list[Change]:
    with db.write_lock:
        conn = db.get_write_connection()
        conn.execute(_SCHEMA)
        conn.commit()
        rows = [row[0] for row in conn.execute("SELECT change FROM lifecycle_pending ORDER BY rowid").fetchall()]
    out = []
    for row in rows:
        with _kept_for_later("tier change"):  # one note that does not parse stops no other one
            out.append(Change(**json.loads(row)))
    return out


def settle_tiers(workspace: str, recorder: LifecycleRecorder, db: ConnectionManager) -> None:
    """The receipts of the tier changes of a process that ended before it wrote them."""
    with _kept_for_later("tier changes"):
        if not any(change.has_ended for change in _noted(db)):
            return
        with _one_sweep(workspace):
            for change in _noted(db):
                if change.has_ended:
                    record_tier(workspace, recorder, db, change, late=True)


# --------------------------------------------------------------------------- The archive run


class ArchiveRun:
    """The changes of one archive run, in a file of its own until each of them has its receipt."""

    def __init__(self, workspace: str, recorder: LifecycleRecorder, changes: Iterable[Change]) -> None:
        self._workspace, self._recorder = workspace, recorder
        self._changes = {change.block_id: change for change in changes}
        self._complete = True
        self._moved: list[str] = []
        self._path = os.path.join(workspace, _RUNS, f"{uuid.uuid4().hex}.json")
        make_dirs(os.path.dirname(self._path))
        self._write()

    def _write(self) -> None:
        atomic_write(self._path, json.dumps({"changes": [asdict(c) for c in self._changes.values()], "moved": self._moved}))

    def moved(self, block_ids: list[str]) -> None:
        """*block_ids* left their file: the run says so first, then a receipt for each."""
        self._moved += block_ids
        with _kept_for_later("archive run"):
            self._write()
        for block_id in block_ids:
            self._complete &= _record(self._workspace, self._recorder, self._changes[block_id], late=False)

    def end(self) -> None:
        """The run is over: its file goes, unless a receipt could not be written."""
        if self._complete:
            with _kept_for_later("archive run"):
                os.unlink(self._path)


@contextmanager
def begin_run(workspace: str, recorder: LifecycleRecorder | None, changes: Callable[[], list[Change]]) -> Iterator[ArchiveRun | None]:
    """Note *changes* before the first block moves; ``None``, and nothing noted, for a workspace with no recorder."""
    if recorder is None:
        yield None
        return
    noted = changes()
    with running(noted[0].change_id):  # the first one stands for the run
        run = ArchiveRun(workspace, recorder, noted)
        yield run
        run.end()


def settle_runs(workspace: str, recorder: Callable[[], LifecycleRecorder | None], ids_of: Callable[[str], set[str]]) -> None:
    """The receipts of the blocks that an archive run moved before its process ended. *ids_of* reads the ids of a file.

    A block that is still in its file was not moved, and this sweep takes it again. One look at a folder when no run is open.
    """
    folder = os.path.join(workspace, _RUNS)
    if not os.path.isdir(folder) or not (names := sorted(n for n in os.listdir(folder) if n.endswith(".json"))):
        return
    if (writer := recorder()) is None:
        return
    with _kept_for_later("archive runs"), _one_sweep(workspace):
        for name in names:
            path = os.path.join(folder, name)
            with _kept_for_later("archive run"):  # one file that does not parse stops no other one
                if os.path.isfile(path) and _settle_run(workspace, writer, path, ids_of):  # another sweep can have done it
                    os.unlink(path)


def _settle_run(workspace: str, writer: LifecycleRecorder, path: str, ids_of: Callable[[str], set[str]]) -> bool:
    """True when the run at *path* ended and each block that it moved has its receipt."""
    run = json.loads(read_text(path))
    changes = [Change(**row) for row in run["changes"]]
    if changes and not changes[0].has_ended:
        return False
    moved = [change for change in changes if change.block_id in run["moved"]]
    held = {rel: ids_of(rel) for change in changes for rel in (change.detail["from_file"], change.detail["to_file"])}
    gone = [c for c in changes if c not in moved and c.block_id in held[c.detail["to_file"]] - held[c.detail["from_file"]]]
    if gone:
        atomic_write(f"{path}{_NOT_KNOWN}", json.dumps([[change.block_id, change.at] for change in gone]))
    return all([_record(workspace, writer, change, late=True) for change in moved])


def not_known(workspace: str) -> list[str]:
    """The archived blocks of which no run says that it took them out of their file, for ``mm anchor``."""
    folder = os.path.join(workspace, _RUNS)
    out: list[str] = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(_NOT_KNOWN):
            with _kept_for_later("archive run"):
                out += [str(block_id) for block_id, _at in json.loads(read_text(os.path.join(folder, name)))]
    return out
