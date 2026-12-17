# Copyright 2026 STARGA, Inc.
"""Operator steps for what a crash or a busy undo left: ``wal-replay``, ``wal-status``, ``wal-resolve``, ``apply-undo``.

Every step that can write runs under the workspace apply lock and the
database apply lock, or refuses (B34: up to 5.0.3 ``wal-replay``
ran with no apply lock, so a replay in one process could undo the pending op
of an apply running in another).

* ``wal-status`` lists each pending entry. For a per-op entry (5.0.3) it
  shows each record whose live text differs from the entry's copy; for an
  apply journal its status and records.
* ``wal-resolve <entry> --keep-live`` closes a refused per-op entry with no
  write. The entry and its copy move to ``.mind-mem-wal/resolved/<entry>/``:
  kept, not deleted. An entry file that cannot be read is named by its file
  name and settles with ``--keep-live`` alone; it moves there unchanged. Any
  other option on it refuses, names that step and changes nothing.
* ``wal-resolve <entry> --restore <id>=<live digest>[,...]`` puts back each
  named record from the copy, under the file lock and inside a RESTORE
  admission, only while its live digest still equals the given one
  (compare-and-set). The entry closes when every named record is done.
* ``apply-undo <snapshot>`` retries the pending undo of a failed apply.

A refusal prints why and exits 1 (``mm wal-replay`` too while anything is left pending).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from typing import Any

from .mind_filelock import FileLock


def _locked(ws: str, step: Callable[[], Any]) -> tuple[bool, Any]:
    """Run *step* under both apply locks: ``(False, reason)`` when an apply holds one."""
    from .apply_state import holding_apply_locks

    out: dict[str, Any] = {}

    @holding_apply_locks
    def run(_ws: str) -> bool:
        out["result"] = step()
        return True

    return (True, out["result"]) if run(ws) else (False, "an apply holds the workspace or database apply lock; nothing was done")


def wal_replay(ws: str) -> tuple[bool, str]:
    """``wal-replay``: settle journals and per-op entries under the apply locks."""
    from .write_ahead_log import WAL

    wal = WAL(ws)
    ok, replayed = _locked(ws, lambda: wal.replay(full=True))  # every snapshot: "nothing is pending" is said only after all are read
    if not ok:
        return False, str(replayed)
    pending, unreadable = wal._scan()
    from .apply_undo import FAILED
    from .apply_writes import unreadable_steps
    from .receipt_complete import HEALED
    from .undo_journal import pending as journals

    left = len(journals(ws))
    notes = getattr(wal, "notes", ())
    named = "".join(f"; {note}" for note in notes if "kept" in note or note.startswith(FAILED) or HEALED in note)  # kept, failed, healed
    unhealed = list(getattr(wal, "unhealed", ()))
    if pending or unreadable or left or unhealed:
        receipts = f"{len(unhealed)} receipt(s), " if unhealed else ""  # wal-status shows each receipt row too
        still = f"still pending: {pending} entry(ies), {left} undo journal(s), {receipts}{unreadable} unreadable — see wal-status"
        named += "".join(f"; {why}" for why in unhealed)  # a sealed apply whose receipt could not be completed, with its step
        named += "".join(f"; {step}" for step in unreadable_steps(ws))  # each entry that cannot be read, with its step
        return False, f"settled {replayed}{named}; {still}"
    if any(note.startswith(FAILED) for note in notes):  # closed, but not done: reported once, the next replay finds nothing
        return False, f"settled {replayed}{named}; nothing is pending"
    return True, f"settled {replayed}{named}; nothing is pending"


def _entries(ws: str) -> list[tuple[str, dict[str, Any]]]:
    folder = os.path.join(os.path.realpath(ws), ".mind-mem-wal")
    out = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                entry = json.load(handle)
        except (OSError, ValueError, RecursionError):  # named by its file name: nothing in it can be read
            entry = {"id": name, "status": "unreadable"}
        if isinstance(entry, dict) and entry.get("status") in ("pending", "unreadable"):
            out.append((os.path.join(folder, name), entry))
    return out


def _target(ws: str, entry: dict[str, Any]) -> str:
    target = os.path.realpath(os.path.join(ws, str(entry.get("target", ""))))
    if not target.startswith(os.path.realpath(ws) + os.sep):
        raise ValueError(f"entry target escapes the workspace: {entry.get('target')!r}")
    return target


def wal_status(ws: str, *, receipts: bool = True) -> list[dict[str, Any]]:
    """Each pending entry and undo journal, with what differs, then (*receipts*) each receipt the heal waits on. Reads only."""
    from .apply_writes import _digest, record_segments
    from .undo_journal import load, pending
    from .wal_legacy import _read_text, backup_of, differing

    rows: list[dict[str, Any]] = []
    for path, entry in _entries(ws):
        row: dict[str, Any] = {
            "entry": entry.get("id"),
            "kind": "per_op",
            "target": entry.get("target"),
            "refused": entry.get("replay_refused"),
        }
        if entry.get("status") == "unreadable":  # no target and no copy to compare; settles with --keep-live alone
            rows.append({**row, "status": "unreadable"})
            continue
        try:
            live = _read_text(_target(ws, entry))
            copy = _read_text(backup_of(os.path.dirname(path), entry)) if entry.get("backup") else None
            a, b = record_segments(live or ""), record_segments(copy or "")
            row["records"] = [{"id": bid, "live": _digest(a.get(bid)), "copy": _digest(b.get(bid))} for bid in differing(live, copy)]
        except (OSError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    for path in pending(ws):
        journal = load(path)
        if journal is None:  # named, never left out; settle with wal-resolve <journal> --keep-live
            rows.append({"entry": os.path.basename(path), "kind": "undo_journal", "status": "unreadable"})
            continue
        rows.append({"entry": os.path.basename(path), "kind": "undo_journal", "status": journal.status, "snapshot": journal.snap_id,
                     "door": journal.header.get("door", "apply"), "plan": _plan(ws, journal)})  # fmt: skip
    if receipts:
        from .receipt_complete import receipt_rows

        rows.extend(receipt_rows(ws))
    return rows


def _plan(ws: str, journal: Any) -> dict[str, str]:
    """What an undo of *journal* would decide now, per record (read only, no lock: the live state can move)."""
    from .apply_undo import _target, _with_rows
    from .record_undo import plan, resolved

    try:
        full, outside, _files = resolved(ws, _with_rows(ws, journal))
        return {**{bid: d for (_w, bid), d in plan(ws, full, _target(ws)).items()}, **outside}
    except Exception as exc:  # shown, never hidden: wal-status reads only
        return {"error": f"{exc.__class__.__name__}: {exc}"}


def _resolved(entry_path: str, entry: dict[str, Any]) -> None:
    """Close *entry*: the entry and its copy move to ``resolved/<id>/`` (kept, not deleted)."""
    folder = os.path.dirname(entry_path)
    dest = os.path.join(folder, "resolved", str(entry.get("id")))
    os.makedirs(dest, exist_ok=True)
    if entry.get("status") == "unreadable":  # its bytes move unchanged: a file or a folder, nothing in it was read
        shutil.move(entry_path, os.path.join(dest, os.path.basename(entry_path)))
        return
    if entry.get("backup") and os.path.isfile(os.path.join(folder, str(entry["backup"]))):
        shutil.move(os.path.join(folder, str(entry["backup"])), os.path.join(dest, str(entry["backup"])))
    with open(os.path.join(dest, "entry.json"), "w", encoding="utf-8") as handle:
        json.dump({**entry, "status": "resolved"}, handle, indent=2)
    os.remove(entry_path)


def _restore_named(ws: str, entry_path: str, entry: dict[str, Any], want: dict[str, str]) -> tuple[bool, str]:
    from .apply_writes import _digest, record_segments
    from .block_store import _atomic_write
    from .enums import IngestTier
    from .governance_gate import get_gate
    from .record_restore import _splice
    from .wal_legacy import _read_text, backup_of

    target = _target(ws, entry)
    copy = record_segments(_read_text(backup_of(os.path.dirname(entry_path), entry)) or "")
    with FileLock(target):
        live_text = _read_text(target) or ""
        live = record_segments(live_text)
        moved = sorted(bid for bid, digest in want.items() if _digest(live.get(bid)) != digest)
        if moved:
            return False, f"refused: the live record changed since you read it: {', '.join(moved)}; nothing was written"
        with get_gate(ws).admit_batch(
            action="RESTORE",
            batch_id=f"wal-resolve:{entry.get('id')}",
            block_ids=sorted(want),
            content=json.dumps(want, sort_keys=True),
            actor="operator",
            tier=IngestTier.RESTAMP,
            target_file=str(entry.get("target", "")),
            metadata={"door": "wal_resolve.restore", "entry": entry.get("id")},
        ):
            for bid in sorted(want):
                live_text = _splice(live_text, bid, copy.get(bid))
            _atomic_write(target, live_text)
    _resolved(entry_path, entry)
    return True, f"put back {', '.join(sorted(want))} from the copy; entry closed"


def _resolve_journal(ws: str, path: str) -> tuple[bool, str]:
    """``wal-resolve <journal> --keep-live``: close a pending undo journal with no write; it moves to ``resolved/``."""
    from .undo_journal import pending, set_status

    if path not in pending(ws):  # loaded under the locks: another step may have settled it
        return False, f"no pending undo journal {os.path.basename(path)!r}"
    set_status(path, "resolved_keep_live")
    dest = os.path.join(os.path.dirname(path), "resolved", os.path.basename(path))
    os.makedirs(dest, exist_ok=True)
    shutil.move(path, os.path.join(dest, "journal.jsonl"))
    return True, f"journal {os.path.basename(path)} closed; every record is kept as it is now; the journal is under resolved/"


def _journal_refusal(ws: str, path: str) -> str:
    """Why ``wal-resolve`` of an undo journal needs ``--keep-live`` alone, with the two commands that settle it."""
    from .undo_journal import load

    journal = load(path)
    keep = f"`mm wal-resolve {ws} {os.path.basename(path)} --keep-live`"
    undo = f" or `mm apply-undo {ws} {journal.snap_id}`" if journal is not None and journal.snap_id else ""
    return f"an undo journal settles with {keep} (no write; every record is kept as it is){undo}; --restore does not apply to it"


def _unreadable_refusal(ws: str, entry_id: str) -> str:
    """Why ``wal-resolve`` of an entry file that cannot be read needs ``--keep-live`` alone, with that step whole."""
    from .apply_writes import _settle_with

    step = _settle_with(ws, {"entry": entry_id, "kind": "per_op", "status": "unreadable"})
    return f"{step}; --restore does not apply to it: no copy can be read; nothing was done"


def wal_resolve(ws: str, entry_id: str, *, keep_live: bool = False, restore: dict[str, str] | None = None) -> tuple[bool, str]:
    """``wal-resolve``: settle one refused per-op entry, or close one pending undo journal (``--keep-live``), under the apply locks."""
    from .undo_journal import pending

    journals = [p for p in pending(ws) if os.path.basename(p) == entry_id]
    if journals:
        if not keep_live or restore:
            return False, _journal_refusal(ws, journals[0])
        ok, result = _locked(ws, lambda: _resolve_journal(ws, journals[0]))
        return result if ok else (False, str(result))
    found = [(path, entry) for path, entry in _entries(ws) if str(entry.get("id")) == entry_id]
    if not found:
        return False, f"no pending entry {entry_id!r}"
    path, entry = found[0]
    if entry.get("status") == "unreadable" and (restore or not keep_live):  # no copy can be read: --keep-live alone settles it
        return False, _unreadable_refusal(ws, entry_id)
    if keep_live == bool(restore):
        return False, "give exactly one of --keep-live or --restore id=digest[,...]"

    def step() -> tuple[bool, str]:
        if keep_live:
            _resolved(path, entry)
            return True, f"entry {entry_id} closed; the live file is kept; the entry and its copy are under resolved/{entry_id}/"
        return _restore_named(ws, path, entry, dict(restore or {}))

    ok, result = _locked(ws, step)
    return result if ok else (False, str(result))


def apply_undo(ws: str, snap_id: str) -> tuple[bool, str]:
    """``apply-undo <snapshot>``: retry the pending undo of a failed apply, under the apply locks."""
    from .apply_undo import retry_undo

    ok, result = _locked(ws, lambda: retry_undo(ws, snap_id))
    return result if ok else (False, str(result))


def add_commands(sub: Any) -> None:
    """The operator commands of ``python -m mind_mem.backup_restore``."""
    for name, text in (
        ("wal-replay", "Settle pending WAL entries and undo journals (under the apply locks)"),
        ("wal-status", "Show pending entries"),
    ):
        sub.add_parser(name, help=text).add_argument("workspace", help="Workspace path")
    rp = sub.add_parser("wal-resolve", help="Settle one refused WAL entry")
    rp.add_argument("workspace")
    rp.add_argument("entry")
    rp.add_argument("--keep-live", action="store_true")
    rp.add_argument("--restore", default="", help="id=<live digest>[,...]")
    up = sub.add_parser("apply-undo", help="Retry the pending undo of a failed apply")
    up.add_argument("workspace")
    up.add_argument("snapshot")


def _mm_run(args: Any) -> int:
    """An ``mm`` verb of this module: the exit status of :func:`run_command`."""
    try:
        return 0 if run_command(args) else 2
    except SystemExit as exc:
        return int(exc.code or 0)


def add_mm_commands(sub: Any) -> None:
    """The same operator commands as ``mm`` verbs: ``mm wal-replay``, ``mm wal-status``, ``mm wal-resolve``, ``mm apply-undo``."""
    add_commands(sub)
    for name in ("wal-replay", "wal-status", "wal-resolve", "apply-undo"):
        sub.choices[name].set_defaults(func=_mm_run, command=name)


def run_command(args: Any) -> bool:
    """Run an operator command; False when *args* names none of them."""
    if not getattr(args, "workspace", None):
        return False
    ws = os.path.abspath(args.workspace)
    if args.command == "wal-status":
        print(json.dumps(wal_status(ws), indent=2, default=str))
        return True
    if args.command == "wal-replay":
        ok, message = wal_replay(ws)
    elif args.command == "wal-resolve":
        pairs = dict(p.split("=", 1) for p in args.restore.split(",") if "=" in p)
        ok, message = wal_resolve(ws, args.entry, keep_live=args.keep_live, restore=pairs)
    elif args.command == "apply-undo":
        ok, message = apply_undo(ws, args.snapshot)
    else:
        return False
    print(message)
    if not ok:
        raise SystemExit(1)
    return True
