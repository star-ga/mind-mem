# Copyright 2026 STARGA, Inc.
"""The undo journal of an apply: each record's before-image, taken at the apply's first write of it, under that write's lock.

Up to 5.0.3 a failed apply took its before-images from copies made
before its writes: the snapshot copy, the WAL-begin copy of a file, or the
Postgres snapshot row. A door write between that copy and the apply's write
was lost by the undo (B28, B33). The undo also compared content only, so a
same-content write by another door, or a door write between two writes of
the apply to one record, was undone too (B31, B32).

For each record R the apply writes, keyed by ``(where, id)`` (``where`` is the
file's path relative to the workspace on Markdown, so an undo in a copied
folder never writes the original one, and ``""`` for a Postgres row), the
journal holds:

* ``before``: R's text (Markdown) or row (Postgres), or ``None`` when absent,
  read from the live record at the apply's FIRST write of R, under that
  write's lock, and ``before_wid``, R's write id then;
* ``wrote`` and ``wrote_wid``: R as the apply left it after its LAST write;
* ``foreign``: set when, at a later apply write of R, the live write id or
  text is not what the apply's previous write of R left (another writer
  wrote R in between);
* ``created_files``: the files the apply's first write created.

Only writes inside an op span (:func:`begin_op` / :func:`end_op` around
``execute_op``) are journaled: the proposal status write, the receipts and
the check reports never are, so no undo reverts them.

On Markdown the journal is ``<ws>/.mind-mem-wal/<token>.undo.jsonl``: a header
line, capture lines, status lines (``running``, ``undo_pending``,
``committed``, ``undone``). A capture line is written and fsynced before the
write id is stamped and the file is replaced (the order of
``block_store._atomic_write``), so every crash order is safe; a torn last
line is a write that did not land, and is ignored. A journal an operator
rollback reopens has the ``done`` ids of its plan in its header and a
``first_write`` line, fsynced immediately before the rollback's first write
(:mod:`mind_mem.rollback_undo`); a reader that does not know a line kind
skips it. Postgres rows go to the
``apply_undo`` table in the write's own transaction (:mod:`undo_journal_pg`).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from .observability import get_logger
from .write_ids import ensure_wal_dir

_log = get_logger("undo_journal")
_WAL_DIR = ".mind-mem-wal"
SUFFIX = ".undo.jsonl"
#: The sealed journal inside a snapshot folder (the apply's record for an operator rollback).
SEALED = "APPLIED_STATE.json"
SEALED_VERSION = 2
RUNNING, UNDO_PENDING, COMMITTED, UNDONE = "running", "undo_pending", "committed", "undone"
#: The line kind a reopened rollback journal gets, fsynced, immediately before the rollback's first write.
FIRST_WRITE = "first_write"


@dataclass(frozen=True)
class Record:
    """One record the apply wrote: what it was before the apply's first write, and what the apply left."""

    where: str
    block_id: str
    before: Any
    before_wid: str
    wrote: str
    wrote_wid: str
    foreign: bool = False


@dataclass(frozen=True)
class Journal:
    """A loaded journal: header, records by ``(where, id)``, files the apply created, last status."""

    path: str
    header: dict[str, Any]
    records: dict[tuple[str, str], Record] = field(default_factory=dict)
    created_files: frozenset[str] = frozenset()
    status: str = RUNNING
    trails: dict[str, int] = field(default_factory=dict)  # each file's trailing newline count before the apply's first write
    first_write: bool = False  # a reopened rollback journal: its marker says a write of the rollback may have landed
    failed: str = ""  # the last status line's failure note: a close that raised after it reports the failure again

    @property
    def snap_id(self) -> str:
        return str(self.header.get("snap_id") or "")


def _state() -> dict[str, Any] | None:
    from .rollback_rows import _APPLY

    return _APPLY.get()


def journal_path(ws: str, token: str) -> str:
    return os.path.join(os.path.realpath(ws), _WAL_DIR, token + SUFFIX)


def _append(path: str, line: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def open_journal(ws: str, snap_id: str) -> None:
    """Inside an apply, once its snapshot id is claimed: start the journal (header line, status ``running``)."""
    state = _state()
    if state is None:
        return
    ensure_wal_dir(os.path.join(os.path.realpath(ws), _WAL_DIR))
    token = f"apply-{os.getpid()}-{snap_id}"
    path = journal_path(ws, token)
    header = {"k": "head", "token": token, "ws": os.path.realpath(ws), "snap_id": snap_id, "pid": os.getpid(), "start": _now()}
    header.update({k: state[k] for k in ("proposal_id", "source_file") if state.get(k)})
    _append(path, header)
    _append(path, {"k": "status", "status": RUNNING, "at": _now()})
    state.update(journal=path, mirror={})


def note_proposal(proposal_id: str, source_file: str) -> None:
    """Inside an apply, before its snapshot: name the proposal (the commit point is its ``applied`` status line)."""
    state = _state()
    if state is not None:
        state.update(proposal_id=proposal_id, source_file=os.path.realpath(source_file))


def begin_op(index: int) -> None:
    state = _state()
    if state is not None:
        state["op"] = index


def end_op() -> None:
    state = _state()
    if state is not None:
        state["op"] = None


def in_op_span() -> bool:
    """Whether a write now belongs to an op of the running apply (and so is journaled)."""
    state = _state()
    return state is not None and state.get("op") is not None and bool(state.get("journal"))


def capture_file(
    real: str,
    existed: bool,
    before: dict[str, str],
    after: dict[str, str],
    live_wids: dict[str, str],
    new_wids: dict[str, str],
    trail: int = 0,
) -> None:
    """Under the file lock, before the stamp and the replace: journal each changed record of *real* (fsynced)."""
    from .apply_writes import digest_of

    state = _state()
    if not in_op_span() or state is None:
        return
    mirror: dict[tuple[str, str], dict[str, Any]] = state.setdefault("mirror", {})
    path = str(state["journal"])
    where = os.path.relpath(real, os.path.realpath(str(state.get("ws") or os.path.dirname(os.path.dirname(path)))))
    if real not in state.setdefault("files_seen", set()):  # the apply's first write of this file
        state["files_seen"].add(real)
        _append(path, {"k": "file", "where": where, "created": not existed, "trail": trail})
    for bid in sorted(new_wids.keys() | (before.keys() - after.keys())):
        key = (real, bid)
        line: dict[str, Any] = {"k": "cap", "where": where, "id": bid, "wrote": digest_of(bid, after.get(bid))}
        line["wrote_wid"] = new_wids.get(bid, "")
        prior = mirror.get(key)
        if prior is None:
            line.update(first=True, before=before.get(bid), before_wid=live_wids.get(bid, ""))
        elif live_wids.get(bid, "") != prior["wrote_wid"] or digest_of(bid, before.get(bid)) != prior["wrote"]:
            line["foreign"] = True  # another writer wrote the record between two writes of this apply (B32)
        _append(path, line)
        mirror[key] = {"wrote": line["wrote"], "wrote_wid": line["wrote_wid"]}


def set_status(path: str, status: str, **extra: Any) -> None:
    _append(path, {"k": "status", "status": status, "at": _now(), **extra})


def load(path: str) -> Journal | None:
    """Read a journal file (the Markdown part); ``None`` when it has no readable header. A torn last line is ignored."""
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return None
    header: dict[str, Any] = {}
    records: dict[tuple[str, str], Record] = {}
    created: set[str] = set()
    trails: dict[str, int] = {}
    status, first_write, failed = RUNNING, False, ""
    for raw in lines:
        try:
            line = json.loads(raw) if raw.strip() else None
        except (RecursionError, ValueError):  # RecursionError: nested too deep for the parser
            continue  # a torn line: a write that did not land
        if not isinstance(line, dict):
            continue
        kind = line.get("k")
        if kind == "head":
            header = line
        elif kind == "status":
            status, failed = str(line.get("status")), str(line.get("failed") or "")
        elif kind == FIRST_WRITE:
            first_write = True
        elif kind == "file":
            trails[str(line.get("where"))] = int(line.get("trail") or 0)
            if line.get("created", True):
                created.add(str(line.get("where")))
        elif kind == "cap":
            key = (str(line["where"]), str(line.get("id", line.get("block_id"))))
            old = records.get(key)
            if old is None:
                records[key] = Record(
                    key[0],
                    key[1],
                    line.get("before"),
                    str(line.get("before_wid") or ""),
                    str(line["wrote"]),
                    str(line.get("wrote_wid") or ""),
                    bool(line.get("foreign")),
                )
            else:
                records[key] = replace(
                    old,
                    wrote=str(line["wrote"]),
                    wrote_wid=str(line.get("wrote_wid") or ""),
                    foreign=old.foreign or bool(line.get("foreign")),
                )
    if not header:
        return None
    return Journal(path, header, records, frozenset(created), status, trails, first_write, failed)


def with_rows(journal: Journal, rows: dict[str, Record]) -> Journal:
    """*journal* with the Postgres records of its apply added (``where`` is ``""``)."""
    return replace(journal, records={**journal.records, **{("", bid): rec for bid, rec in rows.items()}})


def pending(ws: str) -> list[str]:
    """The journal files in the workspace WAL folder (an apply that ran, or one whose undo is pending), oldest first."""
    folder = os.path.join(os.path.realpath(ws), _WAL_DIR)
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(SUFFIX))


class SnapshotMissing(FileNotFoundError):
    """The snapshot folder a journal is sealed into is gone: the journal is not sealed and stays pending."""


def seal(path: str, snap_dir: str) -> None:
    """Move a finished journal into its snapshot folder as ``APPLIED_STATE.json`` (version 2): the record of the apply.

    Raises :class:`SnapshotMissing` when the folder is gone and ``ValueError`` when the journal cannot be read: the
    journal then stays in the WAL folder, named, and no caller reports it closed."""
    name = os.path.basename(path)
    if not os.path.isdir(snap_dir):
        snap = os.path.basename(os.path.normpath(snap_dir))
        raise SnapshotMissing(f"the snapshot folder of {snap} is missing ({snap_dir}), so the journal {name} is not sealed")
    journal = load(path)
    if journal is None:
        raise ValueError(f"the journal {name} cannot be read, so it is not sealed")
    sealed = {
        "version": SEALED_VERSION,
        "status": journal.status,
        "header": journal.header,
        "journal": os.path.basename(path),
        "created_files": sorted(journal.created_files),
        "trails": journal.trails,
        "records": [vars(rec) for rec in journal.records.values()],
    }
    tmp = os.path.join(snap_dir, SEALED + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(sealed, handle, sort_keys=True, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, os.path.join(snap_dir, SEALED))
    shutil.move(path, os.path.join(snap_dir, "UNDO_JOURNAL.jsonl"))  # kept, not deleted: the raw lines stay with the snapshot


def held_snapshots(ws: str) -> set[str]:
    """The snapshot ids the pending journals name (from the file name when a journal cannot be read): never removed."""
    held = set()
    for path in pending(ws):
        journal = load(path)
        held.add(journal.snap_id if journal is not None else os.path.basename(path)[: -len(SUFFIX)].split("-", 2)[-1])
    return held


def load_sealed(snap_dir: str) -> tuple[Journal | None, str]:
    """The sealed journal of *snap_dir*, or ``(None, why)``: a snapshot before 5.0.4 or one made by a caller has none."""
    path = os.path.join(snap_dir, SEALED)
    if os.path.islink(path) or not os.path.isfile(path):
        return None, f"the snapshot has no {SEALED}, so it does not record what an apply wrote"
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, RecursionError, ValueError) as exc:  # every error the parser raises: a bad seal is named, never raised
        return None, f"{SEALED} is unreadable: {exc.__class__.__name__}: {exc}"
    if not isinstance(data, dict) or data.get("version") != SEALED_VERSION or not isinstance(data.get("records"), list):
        return None, f"{SEALED} is not a version {SEALED_VERSION} apply journal"
    try:  # a record, header or trail of the wrong shape: unreadable, named, never raised into a replay
        records = {(str(r["where"]), str(r["block_id"])): Record(**r) for r in data["records"]}
        header = dict(data.get("header") or {})
        trails = {str(k): int(v) for k, v in (data.get("trails") or {}).items()}
        return Journal(path, header, records, frozenset(data.get("created_files") or ()), str(data.get("status")), trails), ""
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        return None, f"{SEALED} is not a version {SEALED_VERSION} apply journal ({exc.__class__.__name__}: {exc})"


def mark_sealed(snap_dir: str, status: str) -> None:
    """Record a later status (``rolled_back``) in the sealed journal of *snap_dir*."""
    path = os.path.join(snap_dir, SEALED)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    data["status"] = status
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True, default=str)
    os.replace(tmp, path)


def reopen(ws: str, journal: Journal, door: str, done: Iterable[str] = ()) -> str:
    """Before an operator rollback's first write: its journal goes back into the WAL folder, ``undo_pending``, fsynced.

    A crash inside the rollback then leaves a pending journal that the next replay or
    ``mm apply-undo`` completes, and ``mm record-integrity`` names until it is settled.
    Only the Markdown records are written; the Postgres rows stay in ``apply_undo``.
    The header gets the ids that were ``done`` at the rollback's plan (*done*).
    """
    folder = os.path.join(os.path.realpath(ws), _WAL_DIR)
    ensure_wal_dir(folder)
    token = f"{door}-{os.getpid()}-{journal.snap_id}"
    path = journal_path(ws, token)
    head = {**journal.header, "k": "head", "token": token, "ws": os.path.realpath(ws), "door": door, "done": sorted(done)}
    lines: list[dict[str, Any]] = [head]
    for where in sorted(set(journal.trails) | set(journal.created_files)):
        lines.append({"k": "file", "where": where, "created": where in journal.created_files, "trail": journal.trails.get(where, 0)})
    for rec in journal.records.values():
        if rec.where:
            fields = {k: v for k, v in vars(rec).items() if k not in ("where", "block_id")}
            lines.append({"k": "cap", "where": rec.where, "id": rec.block_id, "first": True, **fields})
    lines.append({"k": "status", "status": UNDO_PENDING, "at": _now(), "door": door})
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(line, sort_keys=True, default=str) + "\n" for line in lines))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def mark_first_write(path: str) -> None:
    """The first-write marker of a reopened rollback journal (fsynced): from here a write of the rollback may have landed."""
    _append(path, {"k": FIRST_WRITE, "at": _now()})


def close_rollback(path: str, snap_dir: str, status: str) -> None:
    """Close a rollback's journal: the sealed state says *status*; the journal moves into the snapshot (kept, not deleted)."""
    set_status(path, UNDONE if status == "rolled_back" else status)
    if status == "rolled_back":
        mark_sealed(snap_dir, status)
    try:
        shutil.move(path, os.path.join(snap_dir, f"ROLLBACK_JOURNAL-{os.path.basename(path)}"))
    except Exception:
        if status != "rolled_back":
            set_status(path, UNDO_PENDING)  # a refused journal never stays in the WAL folder: it is the crashed rollback it was
        raise
