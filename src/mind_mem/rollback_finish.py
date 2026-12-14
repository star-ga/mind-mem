# Copyright 2026 STARGA, Inc.
"""The close of an operator rollback: the receipt first, then the proposal status, then the journal.

Up to 5.0.3 the rollback closed its journal (the sealed state said
``rolled_back`` and the journal moved into the snapshot) as soon as its undo
ran, and only then wrote the receipt and the proposal status. A crash between
the two left the records rolled back while the receipt and the proposal said
``applied``, and nothing named it: ``wal-status`` was empty,
``mm record-integrity`` gave 0 and a second rollback was refused.

Now the undo leaves its journal in ``.mind-mem-wal/`` with status ``undone``.
:func:`finish` appends the ``RolledBack`` lines to the receipt (once), sets the
proposal to ``rolled_back`` (once) and only then closes the journal. Until it
closes, ``wal-status`` and ``mm record-integrity`` name the journal, and the
next replay (``mm wal-replay``, the next apply) or ``mm apply-undo <snapshot>``
completes it with this same step. A step that cannot write (a receipt lock
that is not free, a proposal status that does not persist, a proposal file
that cannot be read) leaves the journal pending, so the next replay tries
again.

A proposal that is not on file (or none named by the receipt and the
journal) has no status any retry can write. :func:`mark_rolled_back`, the
one rule of every door (this close and :mod:`mind_mem.undo_finish`), says
so; the door then closes the journal and reports a failure that names the
proposal, once. It never stays pending for ever and never reads as done.
On Postgres the close sets the snapshot's ``apply_status`` first, then seals
the journal. A close that raises reports a failure; while the journal is in
the WAL folder the reply names ``mm apply-undo`` and ``mm wal-replay``, which
close it.
"""

from __future__ import annotations

import os
import sys

from ._fault_points import fire
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger

_log = get_logger("rollback_finish")
#: The reason a replay or ``mm apply-undo`` writes when it completes a rollback that crashed.
AFTER_CRASH = "operator rollback completed after a crash"
#: What :func:`mark_rolled_back` did: the status is written; it did not persist (a retry writes it); no retry can write it.
WRITTEN, LOST, MISSING = "written", "lost", "missing"


def pending_rollbacks(ws: str, snap_id: str) -> list[str]:
    """The rollback journals of *snap_id* still in the WAL folder (their undo ran or crashed, their close did not)."""
    from . import undo_journal

    out = []
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is not None and journal.snap_id == snap_id and journal.header.get("door") == "rollback":
            out.append(path)
    return out


def _receipt_written(receipt_path: str, reason: str) -> bool:
    """Append the ``RolledBack`` lines to the receipt once; ``False`` when its lock is not free (the journal stays pending)."""
    from . import apply_engine as ae

    with open(receipt_path, encoding="utf-8") as handle:
        if any(line.startswith("RolledBack:") for line in handle):
            return True  # a replay after a crash that came after this step
    try:
        with FileLock(receipt_path, timeout=5.0), open(receipt_path, "a", encoding="utf-8") as handle:
            handle.write(f"\nRolledBack: {ae._utc_stamp()}\n")
            handle.write("Result: rolled_back\n")
            if reason:  # sanitized as _mark_proposal_status does, so a reason cannot add key lines to the receipt
                first, *rest = ae._sanitize_reason_for_markdown(reason.strip()).split("\n")
                handle.write(f"Reason: {first}\n")
                for line in rest:
                    handle.write(f"  {line}\n")
    except LockTimeout as exc:
        print(f"WARNING: Could not acquire lock for rollback receipt {receipt_path}: {exc}", file=sys.stderr)
        return False
    return True


def _not_written(what: str) -> None:
    print(f"WARNING: {what}", file=sys.stderr)
    _log.warning("rollback_proposal_status_not_written", reason=what)


def _unreadable_proposals(ws: str) -> str:
    """The first proposal file that exists and cannot be parsed (``find_proposal`` skips it), or ``""``."""
    from . import apply_engine as ae

    for name in ae.PROPOSED_FILES:
        path = os.path.join(ws, name)
        if not os.path.isfile(path):
            continue
        try:
            ae.parse_file(path)
        except (OSError, UnicodeDecodeError, ValueError):
            return path
    return ""


def mark_rolled_back(ws: str, proposal_id: str, reason: str) -> tuple[str, str]:
    """Set *proposal_id* to ``rolled_back`` once, with its belief update: ``(WRITTEN | LOST | MISSING, why)``.

    ``LOST``: the status did not persist, or a proposal file cannot be read; a retry writes it. ``MISSING``: no
    proposal is named, or none with that id is on file; no retry can write it. Each is named on stderr."""
    from . import apply_engine as ae
    from . import proposal_status

    if not proposal_id:
        state, why = MISSING, "the rollback names no proposal, so no proposal status rolled_back was written"
    else:
        proposal, source_file = ae.find_proposal(ws, proposal_id)
        unreadable = _unreadable_proposals(ws) if proposal is None or not source_file else ""
        if unreadable:
            why = f"proposal {proposal_id} was not found and {unreadable} cannot be read; its status rolled_back is not written yet"
            state = LOST
        elif proposal is None or not source_file:
            state, why = MISSING, f"proposal {proposal_id} was not found, so its status rolled_back was not written"
        elif str(proposal.get("Status", "")).strip() == "rolled_back":
            return WRITTEN, ""  # a replay after a crash that came after this step: the status is written once
        elif not proposal_status._mark_proposal_status(source_file, proposal_id, "rolled_back", reason=reason):
            state, why = LOST, f"the proposal status rolled_back of {proposal_id} was not written (it did not persist)"
        else:
            ae._record_belief_update(ws, str(proposal.get("TargetBlock", "")), 0.0, "rollback")
            return WRITTEN, ""
    _not_written(why)
    return state, why


def _journal_proposal(paths: list[str]) -> str:
    """The proposal id the rollback journals name (their header is the apply's), or ``""``."""
    from . import undo_journal

    for path in paths:
        journal = undo_journal.load(path)
        if journal is not None and journal.header.get("proposal_id"):
            return str(journal.header["proposal_id"])
    return ""


_STATUS_LOST = (
    "WARNING: rollback completed on workspace but proposal status update failed "
    "(lock contention or I/O). The file system reflects the rollback; the "
    "Markdown status marker does not. The rollback journal stays pending until a replay sets it."
)


def _closed(ws: str, snap_dir: str, paths: list[str]) -> str:
    """Close the rollback journals *paths*: ``""``, or why the close raised (each journal not moved stays pending).

    The Postgres ``apply_status`` is written first: a journal is sealed only after every write it records."""
    from . import undo_journal
    from .apply_undo import pg_status

    try:
        pg_status(ws, snap_dir, "rolled_back")  # the one transition that skipped it
        for path in paths:
            undo_journal.close_rollback(path, snap_dir, "rolled_back")
    except Exception as exc:  # each write before the seal is repeatable: the retry or the replay completes it
        reason = f"{exc.__class__.__name__}: {exc}"
        _log.error("rollback_close_failed", snap_dir=snap_dir, reason=reason)
        return reason
    return ""


def _close_failed(ws: str, snap_dir: str, paths: list[str], reason: str) -> tuple[bool, str]:
    """The close raised: never ok; while a journal is in the WAL folder the reply names the commands that close it."""
    snap = os.path.basename(os.path.normpath(snap_dir))
    if any(os.path.isfile(path) for path in paths):
        again = f"`mm apply-undo {ws} {snap}` or `mm wal-replay {ws}`"
        print(f"WARNING: the close of the rollback of {snap} failed ({reason}); its journal stays pending: run {again}", file=sys.stderr)
        print(f"\n═══ ROLLBACK INCOMPLETE for {snap}: its close failed; its journal stays pending ═══")
        return False, f"its close failed ({reason})"
    print(f"WARNING: the close of the rollback of {snap} raised after its journal was closed ({reason})", file=sys.stderr)
    print(f"\n═══ ROLLBACK INCOMPLETE for {snap}: its close raised; its journal is closed ═══")
    return False, f"its close raised after its journal was closed ({reason})"


_RECEIPT_GONE = "its receipt is missing: no rollback record was appended"


def _receipt_vanished(ws: str, snap_dir: str, reason: str, paths: list[str]) -> tuple[bool, str]:
    """The receipt disappeared during the rollback: the proposal status (named by the journal), then the close; never ok."""
    msg = f"WARNING: APPLY_RECEIPT.md in {snap_dir} disappeared during the rollback; no rollback record was appended."
    print(msg)
    print(msg, file=sys.stderr)
    _log.warning("rollback_receipt_vanished", snap_dir=snap_dir)
    state, why = mark_rolled_back(ws, _journal_proposal(paths), reason)
    if state == LOST:
        print(_STATUS_LOST, file=sys.stderr)  # the journal is not sealed before the status it records
        return False, why
    failed = _closed(ws, snap_dir, paths)
    if failed:
        return False, _RECEIPT_GONE + (f"; {why}" if why else "") + "; " + _close_failed(ws, snap_dir, paths, failed)[1]
    return False, _RECEIPT_GONE + (f"; {why}" if why else "")


def finish(ws: str, snap_dir: str, reason: str) -> tuple[bool, str]:
    """After the rollback's undo of *snap_dir*: receipt, proposal status, then the journal. ``(False, why)``: the caller fails.

    The journal stays pending when a step a retry can complete did not write; it closes when every step wrote, or when
    the proposal is not on file (no retry can write its status)."""
    from . import apply_engine as ae

    fire("rollback_undone")
    try:
        receipt_path = ae._safe_resolve(snap_dir, "APPLY_RECEIPT.md")
    except ValueError as exc:
        print(f"ERROR: receipt path escaped snapshot dir: {exc}", file=sys.stderr)
        return False, f"the receipt path escaped the snapshot folder ({exc})"
    paths = pending_rollbacks(ws, os.path.basename(os.path.normpath(snap_dir)))
    if not os.path.isfile(receipt_path):  # the rollback's refusal checks proved it existed
        return _receipt_vanished(ws, snap_dir, reason, paths)
    receipt_ok = _receipt_written(receipt_path, reason)  # a busy receipt lock keeps the journal pending: the replay writes it
    if receipt_ok:
        fire("rollback_receipt")
    proposal_id = ae._proposal_id_from_receipt(receipt_path) or _journal_proposal(paths)
    state, why = mark_rolled_back(ws, proposal_id, reason)  # written even when the receipt was not: each step runs once
    if state == LOST:
        print(_STATUS_LOST, file=sys.stderr)
    if not receipt_ok:
        why = "its receipt was not written (the receipt lock was not free)" + (f"; {why}" if state == LOST else "")
        print(
            "WARNING: rollback completed on workspace but its receipt was not written (the receipt lock "
            "was not free). The rollback journal stays pending until a replay (mm wal-replay) writes it.",
            file=sys.stderr,
        )
    snap = os.path.basename(os.path.normpath(snap_dir))
    if not receipt_ok or state == LOST:
        print(f"\n═══ ROLLBACK INCOMPLETE for {snap}: its journal stays pending ═══")
        return False, why
    failed = _closed(ws, snap_dir, paths)  # last: until here the journal names this rollback
    if failed:  # a proposal not on file is named again by the retry that closes it
        return False, (f"{why}; " if why else "") + _close_failed(ws, snap_dir, paths, failed)[1]
    if state == MISSING:
        print(f"\n═══ ROLLBACK INCOMPLETE for {snap}: {why}; its journal is closed ═══")
        return False, why
    return True, ""
