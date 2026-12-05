# Copyright 2026 STARGA, Inc.
"""The write-ahead log of the apply engine (moved out of ``backup_restore``, which re-exports :class:`WAL`).

Up to the 5.0.4 review a crash replay copied each pending entry's backup over
its whole target file, so a record another door wrote into that file after
the crash (and before the next apply replayed the log) was gone, and the
replay reported success.

An entry now carries ``records``: each record the apply's op wrote into the
target, with the digest of what it wrote, journaled before the write lands
(:func:`mind_mem.apply_writes.note_file_write`). A replay of a Markdown target
puts back only those records, and only those that still hold what the op
wrote (:func:`mind_mem.record_restore.replay_wal_entry`); every other record
of the file stays as it is. A target that is not a ``.md`` record file goes
back whole, as before.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime

from .apply_created import note_if_absent
from .apply_writes import open_wal_entry
from .observability import get_logger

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
        os.makedirs(self.wal_dir, exist_ok=True)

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
            "records": {},  # what the op writes into the target, journaled before each write lands
        }

        note_if_absent(target_path)  # inside an apply: an op that creates its target created that file
        # Save backup of target file if it exists
        if os.path.isfile(target_path):
            backup_path = os.path.join(self.wal_dir, f"{entry_id}.backup")
            shutil.copy2(target_path, backup_path)
            entry["backup"] = f"{entry_id}.backup"

        with open(entry_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2)
        open_wal_entry(entry_path)  # inside an apply, its next writes journal their records here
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
        """Rollback a pending WAL entry, restoring the backup."""
        entry_path = os.path.join(self.wal_dir, f"{entry_id}.json")
        if not os.path.isfile(entry_path):
            return False

        with open(entry_path, "r", encoding="utf-8") as f:
            entry = json.load(f)

        target = os.path.realpath(os.path.join(self.workspace, entry["target"]))
        ws_real = os.path.realpath(self.workspace)
        if not target.startswith(ws_real + os.sep):
            _log.error("wal_rollback_blocked", entry_id=entry_id, reason="target escapes workspace")
            os.unlink(entry_path)
            return False
        backup = entry.get("backup")

        if backup:
            backup_path = os.path.join(self.wal_dir, backup)
            if os.path.isfile(backup_path):
                shutil.copy2(backup_path, target)
                os.unlink(backup_path)
        elif os.path.isfile(target):
            # No backup means the file was new — remove it
            os.unlink(target)

        os.unlink(entry_path)
        _log.info("wal_rollback", entry_id=entry_id, target=entry["target"])
        return True

    def replay(self) -> int:
        """Replay any pending WAL entries (crash recovery).

        Pending entries indicate a crash during write. A ``.md`` target gets
        back the records the crashed op wrote, and only those that still
        hold what it wrote; any other target is rolled back whole.

        Returns the number of entries that were **actually** rolled back.
        A ``rollback`` that restored nothing (missing entry file, target
        escaping the workspace) is not counted and is logged as a
        failure, so a caller cannot report "workspace restored" over a
        half-written file that was never touched.
        """
        from .record_restore import replay_wal_entry

        replayed = 0
        failed = 0
        if not os.path.isdir(self.wal_dir):
            return 0

        for fname in sorted(os.listdir(self.wal_dir)):
            if not fname.endswith(".json"):
                continue
            entry_path = os.path.join(self.wal_dir, fname)
            try:
                with open(entry_path, "r", encoding="utf-8") as f:
                    entry = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                # A WAL record truncated by the very crash this log exists
                # to recover from must not vanish silently — recovery for
                # that entry is impossible, so say so.
                failed += 1
                _log.error("wal_entry_unreadable", entry=fname, error=str(exc))
                continue

            if entry.get("status") == "pending":
                entry_id = entry.get("id", fname[:-5])
                if replay_wal_entry(self, entry_id):  # a .md target record by record; any other target whole
                    replayed += 1
                    _log.info("wal_replay_rollback", entry_id=entry_id)
                else:
                    failed += 1
                    _log.error("wal_replay_failed", entry_id=entry_id, entry=fname)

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
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                unreadable += 1
                continue
            if isinstance(entry, dict) and entry.get("status") == "pending":
                pending += 1
        return pending, unreadable
