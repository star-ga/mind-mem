# Copyright 2026 STARGA, Inc.
"""The receipt of an apply whose journal was settled as committed.

An apply writes its receipt as ``in_progress`` first and ``applied`` last, after its proposal reads ``applied``.
A process that ended in between leaves the journal ``running`` or ``committed`` and the receipt ``in_progress``; the
operator rollback refuses such a receipt. Every door that closes that journal as committed calls
:func:`complete_receipt` first, so the rollback its reply names (``undo it with rollback``) is accepted.

Every read here is of a regular file only (a link, a FIFO or a device is never opened), and every read or decode error of
one receipt is named for that snapshot: no receipt stops a replay, and so none stops an apply.
"""

from __future__ import annotations

import os
import re
import stat

#: A process that ended after ``commit_apply`` and before the receipt said ``applied`` left the newest snapshots like that.
#: shortcut: the replay that starts an apply reads the newest 32 snapshots, not all; ``mm wal-replay`` and ``mm wal-status``
#: read every snapshot, so neither says "nothing is pending" while a receipt waits.
_SWEEP = 32
_SNAP_ID = re.compile(r"\d{8}-\d{6}(?:-\d{1,2})?\Z")  # the snapshot id the rollback door accepts: never a path
HEALED = "completed from its sealed journal"  # a replay note: "receipt of <snap> completed from its sealed journal (<advice>)"
NOTE = "post-checks passed before the proposal was recorded as applied; receipt completed from its journal"
_LISTED = "that folder can be listed"  # the repair a reply names when intelligence/applied cannot be listed
_REPAIRED = "that fault is repaired"  # the repair a reply names for a fault no reader expects


def _read_result(receipt: str) -> tuple[str | None, str]:
    """``(the last Result: value or None, why it could not be read or "")``; anything but a regular file is not read."""
    try:
        if not stat.S_ISREG(os.lstat(receipt).st_mode):
            return None, ""  # a link, a FIFO, a device or a folder: no receipt this workspace wrote
        fd = os.open(receipt, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):  # replaced after the lstat
                return None, ""
            result = None
            for line in handle:
                if line.startswith("Result:"):
                    result = line.split(":", 1)[1].strip()
    except FileNotFoundError:
        return None, ""
    except (OSError, ValueError) as exc:  # ValueError: UnicodeDecodeError, bytes that are not UTF-8
        return None, f"its receipt {receipt} could not be read ({exc.__class__.__name__}: {exc})"
    return result, ""


def _complete(snap_dir: str) -> tuple[bool, str]:
    """``(written, why)``: *written* when an ``in_progress`` receipt of *snap_dir* now reads ``applied``; *why*: not written."""
    from .apply_engine import update_receipt

    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    state, why = _read_result(receipt)
    if why or state != "in_progress":
        return False, why
    try:
        update_receipt(receipt, [NOTE], {}, "applied")
    except (OSError, ValueError) as exc:
        return False, f"its receipt {receipt} could not be completed ({exc.__class__.__name__}: {exc})"
    return True, ""


def complete_receipt(snap_dir: str) -> str:
    """Set an ``in_progress`` receipt of *snap_dir* to ``applied``: ``""`` when it reads ``applied`` (or none) after, else why not.

    The post-checks of the apply ran before its proposal was recorded as applied, so a committed journal proves they passed."""
    return _complete(snap_dir)[1]


def rollback_refusal(ws: str, snap_id: str) -> str:
    """Why the operator rollback of *snap_id* refuses now (``""`` when it would run): a reply names rollback only when this is empty."""
    from .apply_engine import _rollback_refusal

    snap_dir = os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)
    return str(_rollback_refusal(ws, snap_dir, snap_id)[0] or "")  # it reads only, and names each read error as a refusal


def rollback_advice(ws: str, snap_id: str) -> str:
    """What a reply says about undoing a committed apply: ``undo it with rollback`` only when that rollback runs, else why it refuses."""
    refused = rollback_refusal(ws, snap_id)
    return f"rollback refuses it: {refused}" if refused else "undo it with rollback"


def _seal(snap_dir: str) -> tuple[bool, str]:
    """``(committed, why)``: *committed* when the sealed journal of *snap_dir* says ``committed``; *why* names a seal that is there
    but cannot be read. No seal (a refused apply) proves nothing and is not named."""
    from .undo_journal import COMMITTED, SEALED, load_sealed

    journal, why = load_sealed(snap_dir)
    if journal is not None:
        return journal.status == COMMITTED, ""
    seal = os.path.join(snap_dir, SEALED)
    there = os.path.isfile(seal) and not os.path.islink(seal)  # a linked seal is none this workspace wrote: never read
    return False, (f"its sealed journal {seal} could not be read ({why})" if there else "")


def _snap_dir(ws: str, snap_id: str) -> str:
    return os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)


def _gap(ws: str, snap_id: str) -> tuple[str, str]:
    """Reads only: ``(state, why)`` of the receipt of *snap_id*. ``in_progress``: under a ``committed`` seal, the heal completes it.
    ``unreadable``: *why* names the file (the seal first, then the receipt). ``""``: nothing of *snap_id* waits for the heal."""
    snap_dir = _snap_dir(ws, snap_id)
    if not _SNAP_ID.match(snap_id) or os.path.islink(snap_dir) or not os.path.isdir(snap_dir):
        return "", ""  # not a snapshot id, or a linked folder: nothing outside intelligence/applied is read or written
    committed, seal_why = _seal(snap_dir)
    if not committed and not seal_why:
        return "", ""  # a refused or undone apply: its receipt is not this door's to complete, and it is not read
    state, why = _read_result(os.path.join(snap_dir, "APPLY_RECEIPT.md"))
    if not why and state != "in_progress":
        return "", ""
    if seal_why or why:
        return "unreadable", seal_why or why
    return "in_progress", "its receipt reads in_progress under a committed journal"


def heal_one(ws: str, snap_id: str) -> tuple[bool, str]:
    """``(written, why not)`` for *snap_id*: its ``in_progress`` receipt is completed only if its sealed journal says ``committed``."""
    state, why = _gap(ws, snap_id)
    if state != "in_progress":
        return False, why
    return _complete(_snap_dir(ws, snap_id))


def _again(ws: str, repair: str = "that file can be read and written") -> str:
    """The step a reply or a ``mm wal-status`` row names: the repair first, then the command that completes the receipt."""
    return f"once {repair}, `mm wal-replay {ws}` completes it"


def _snapshots(ws: str, full: bool) -> list[str]:
    """The snapshot names in time order (the name is the UTC time): the newest :data:`_SWEEP`, or all when *full*."""
    root = os.path.join(os.path.realpath(ws), "intelligence", "applied")
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    return names if full else names[-_SWEEP:]


def heal_sealed_receipts(ws: str, notes: list[str], *, full: bool = False) -> tuple[int, list[str]]:
    """Under the apply locks: complete the ``in_progress`` receipt of each snapshot whose sealed journal says ``committed``.

    The crash between ``commit_apply`` and the receipt update leaves exactly that. Returns ``(healed, why not)``; *notes* gets one line per
    snapshot healed, with what the rollback does now. A snapshot with no sealed ``committed`` journal (a refused apply) is never touched.
    Each failure is named with the step that completes it, and the sweep goes on to the next snapshot."""
    healed, failed = 0, []
    try:
        names = _snapshots(ws, full)
    except OSError as exc:
        return 0, [f"the snapshot folder could not be listed ({exc.__class__.__name__}: {exc}); {_again(ws, _LISTED)}"]
    for name in names:
        try:
            written, why = heal_one(ws, name)
            if written:
                notes.append(f"receipt of {name} {HEALED} ({rollback_advice(ws, name)})")
            again = _again(ws)
        except Exception as exc:  # one snapshot never stops the replay: it is named, and the sweep goes on
            written, why, again = False, f"it could not be checked ({exc.__class__.__name__}: {exc})", _again(ws, _REPAIRED)
        if why:
            failed.append(f"{name}: {why}; {again}")
        elif written:
            healed += 1
    return healed, failed


def receipt_rows(ws: str) -> list[dict[str, str]]:
    """``mm wal-status``: one row per snapshot of *ws* whose receipt waits for the heal (every snapshot is read). Reads only."""
    try:
        names = _snapshots(ws, True)
    except OSError as exc:  # shown, never hidden: wal-status reads only
        listed = _again(ws, _LISTED)
        return [{"entry": "intelligence/applied", "kind": "receipt", "status": "unreadable", "why": str(exc), "settle": listed}]
    rows = []
    for name in names:
        try:
            state, why = _gap(ws, name)
            settle = f"mm wal-replay {ws}" if state == "in_progress" else _again(ws)  # a file that cannot be read: its repair first
        except Exception as exc:  # shown, never hidden
            state, why, settle = "unreadable", f"{exc.__class__.__name__}: {exc}", _again(ws, _REPAIRED)
        if why:
            rows.append({"entry": name, "kind": "receipt", "snapshot": name, "status": state, "why": why, "settle": settle})
    return rows
