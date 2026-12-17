# Copyright 2026 STARGA, Inc.
"""The write-ahead log of the apply engine (moved out of ``backup_restore``, which re-exports :class:`WAL`).

Since 5.0.4 an apply no longer writes per-op entries: its undo journal
(:mod:`mind_mem.undo_journal`) records each record's before-image at the
apply's first write of it. :meth:`WAL.replay` settles the journals a dead
apply left (:func:`mind_mem.apply_undo.replay_pending`) and closes a pending
per-op entry only when nothing of its op landed; any other entry stays
pending and named (:mod:`mind_mem.wal_legacy`), for ``mm wal-resolve``.
Its caller holds the workspace and database apply locks
(``apply_engine``, ``wal_resolve``).
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime

from .observability import get_logger
from .write_ids import ensure_wal_dir

_log = get_logger("backup_restore")


class WAL:
    """Write-ahead log for crash-safe Markdown mutations.

    Before modifying any Markdown file, write the intention to the WAL.
    On next startup, replay any incomplete WAL entries.

    WAL location: workspace/.mind-mem-wal/
    """

    def __init__(self, workspace: str) -> None:
        self.workspace = os.path.realpath(workspace)
        self.wal_dir = os.path.join(self.workspace, ".mind-mem-wal")
        ensure_wal_dir(self.wal_dir)  # with a .gitignore of '*'

    _counter = 0  # Monotonic counter to avoid timestamp collisions on Windows

    def begin(self, operation: str, target_path: str, content: str) -> str:
        """Write a WAL entry before performing the operation.

        Returns the WAL entry ID (used to commit/rollback).
        """
        resolved = os.path.realpath(target_path)
        ws_real = os.path.realpath(self.workspace)
        if not resolved.startswith(ws_real + os.sep) and resolved != ws_real:
            raise ValueError(f"WAL.begin: target_path escapes workspace: {target_path}")

        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        WAL._counter += 1
        entry_id = f"wal-{ts}-{WAL._counter}"
        entry_path = os.path.join(self.wal_dir, f"{entry_id}.json")

        entry = {
            "id": entry_id,
            "operation": operation,
            "target": os.path.relpath(target_path, self.workspace),
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "pid": os.getpid(),
            "status": "pending",
        }

        # Save backup of target file if it exists
        if os.path.isfile(target_path):
            backup_path = os.path.join(self.wal_dir, f"{entry_id}.backup")
            shutil.copy2(target_path, backup_path)
            entry["backup"] = f"{entry_id}.backup"

        with open(entry_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2)
        return entry_id

    def commit(self, entry_id: str) -> None:
        """Mark a WAL entry as committed (operation completed successfully)."""
        entry_path = os.path.join(self.wal_dir, f"{entry_id}.json")
        if os.path.isfile(entry_path):
            with open(entry_path, "r", encoding="utf-8") as f:
                entry = json.load(f)
            entry["status"] = "committed"
            with open(entry_path, "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=2)
            # Clean up backup file
            backup = entry.get("backup")
            if backup:
                backup_path = os.path.join(self.wal_dir, backup)
                if os.path.isfile(backup_path):
                    os.unlink(backup_path)
            # Remove committed WAL entry
            os.unlink(entry_path)

    def rollback(self, entry_id: str) -> bool:
        """Close a pending entry only when nothing of its op landed (the strict rule of :mod:`mind_mem.wal_legacy`).

        Up to 5.0.3 this copied the backup over the whole target. A target
        that differs from the copy is never written back: the entry stays
        pending with ``replay_refused`` naming the records. False then.
        """
        from .wal_legacy import replay_legacy_entry

        entry_path = os.path.join(self.wal_dir, f"{entry_id}.json")
        if not os.path.isfile(entry_path):
            return False
        with open(entry_path, "r", encoding="utf-8") as f:
            entry = json.load(f)
        target = os.path.realpath(os.path.join(self.workspace, str(entry.get("target", ""))))
        if not target.startswith(os.path.realpath(self.workspace) + os.sep):
            _log.error("wal_rollback_blocked", entry_id=entry_id, reason="target escapes workspace")
            return False
        return replay_legacy_entry(self, entry_id, entry_path, entry, target)

    def replay(self, *, full: bool = False) -> int:
        """Crash recovery, under the apply locks: settle the undo journals, then each pending per-op entry (strict rule).

        Returns the number of journals settled and entries closed. A refused
        entry is logged and stays pending, named, for ``mm wal-resolve``.
        The receipt heal reads every snapshot when *full* (``mm wal-replay``), else the newest ones.
        """
        from .apply_undo import FAILED, replay_pending
        from .receipt_complete import heal_sealed_receipts

        self.notes: list[str] = []
        settled, still = replay_pending(self.workspace, self.notes)
        healed, unhealed = heal_sealed_receipts(self.workspace, self.notes, full=full)  # sealed, receipt not yet applied
        settled += healed
        self.unhealed = unhealed
        still = still + unhealed
        self.still = still
        for why in still:
            _log.error("undo_journal_pending", reason=why)
        for note in self.notes:  # a close that failed (a refused rollback, a proposal not on file) is logged where it is settled
            if note.startswith(FAILED):
                _log.error("undo_journal_closed_failed", note=note[len(FAILED) :])
        replayed, failed = settled, len(still)
        if not os.path.isdir(self.wal_dir):
            return replayed
        for fname in sorted(os.listdir(self.wal_dir)):
            if not fname.endswith(".json"):
                continue
            entry_path = os.path.join(self.wal_dir, fname)
            try:
                with open(entry_path, "r", encoding="utf-8") as f:
                    entry = json.load(f)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError, RecursionError) as exc:
                # A WAL record truncated by the very crash this log exists to recover from must not vanish silently.
                failed += 1
                _log.error("wal_entry_unreadable", entry=fname, error=str(exc))
                continue
            if isinstance(entry, dict) and entry.get("status") == "pending":
                if self.rollback(str(entry.get("id", fname[:-5]))):
                    replayed += 1
                else:
                    failed += 1
        if replayed or failed:
            _log.info("wal_replay_complete", entries=replayed, failed=failed)
        return replayed

    def pending_count(self) -> int:
        """Count pending WAL entries (readable ones only).

        Entries too damaged to parse are reported by
        :meth:`unreadable_count` instead — they are not "clean", they are
        unrecoverable, and lumping them in here would let a caller treat a
        corrupt log as an empty one.
        """
        return self._scan()[0]

    def unreadable_count(self) -> int:
        """Count WAL entries that cannot be parsed (truncated / corrupt)."""
        return self._scan()[1]

    def _scan(self) -> tuple[int, int]:
        """Return ``(pending, unreadable)`` counts for the WAL directory."""
        if not os.path.isdir(self.wal_dir):
            return 0, 0
        pending = 0
        unreadable = 0
        for fname in os.listdir(self.wal_dir):
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.wal_dir, fname), "r", encoding="utf-8") as f:
                    entry = json.load(f)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError, RecursionError):
                unreadable += 1
                continue
            if isinstance(entry, dict) and entry.get("status") == "pending":
                pending += 1
        return pending, unreadable


def replay_reported(ws: str) -> int:
    """The replay at the start of an apply (under its locks): the count on stdout; each failed close, each journal kept
    pending and each WAL entry that cannot be read (with its step) on stderr, and each failed close in the apply's reply
    (:func:`mind_mem.apply_writes.with_pending_note`).

    Up to 5.0.4 the apply read only the count: a refused crashed rollback closed with no report anywhere."""
    import sys

    from .apply_undo import FAILED
    from .apply_writes import note_replay_failed, unreadable_steps

    wal = WAL(ws)
    replayed = wal.replay()
    if replayed:
        print(f"\n  WAL: Replayed {replayed} pending entry(ies) from prior crash")
    failed = [note for note in wal.notes if note.startswith(FAILED)]
    for line in failed + [f"still pending: {why}" for why in wal.still]:
        print(f"  WAL: {line}", file=sys.stderr)
    for step in unreadable_steps(ws):  # each WAL entry that cannot be read, by its file name, with its step
        print(f"  WAL: still pending: {step}", file=sys.stderr)
    note_replay_failed(failed + [f"receipt of {why}" for why in wal.unhealed])  # the reply names each receipt it could not complete
    return replayed
