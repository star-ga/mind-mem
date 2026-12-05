# Copyright 2026 STARGA, Inc.
"""A failed apply on the Markdown store puts back the records it wrote, never a whole file.

Up to the 5.0.4 review the restore of a failed apply copied each snapshotted
corpus file back whole. A record another door wrote into one of those files
while the apply ran (an inbox drop, a second writer's decision, the other
side of a refused stale write) was gone after the rollback, and nothing said
so. The Postgres restore already touched only the rows the apply wrote
(:mod:`mind_mem.rollback_rows`).

During a running apply :func:`restore_records` rebuilds each snapshotted
``.md`` file from its snapshot copy and then carries over every record of the
live file that the apply did not write: a record another door changed or
added keeps its live text, byte for byte, and a record another door removed
stays removed. The records the apply wrote (its landings, and the records a
direct file op changed, :func:`track_file_op`) go back to their snapshot text,
and a record the apply created is removed. With no other writer the result
is the snapshot copy, byte for byte. Outside an apply (an operator rollback,
which refuses when a file changed after its apply) the whole-file restore
in ``MarkdownBlockStore.restore`` is unchanged.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable, Iterable
from typing import Any

from .apply_restore_record import file_lock
from .mind_filelock import FileLock
from .observability import get_logger

_log = get_logger("record_restore")
_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")


def record_ids(text: str) -> list[str]:
    """The ids of the records in *text*, in file order (a repeated id once)."""
    seen: dict[str, None] = {}
    for line in text.split("\n"):
        match = _HEADER.match(line.strip())
        if match and line.startswith("["):
            seen.setdefault(match.group(1), None)
    return list(seen)


def _segment(text: str, block_id: str) -> str | None:
    from .block_store import _locate_block_in_text

    loc = _locate_block_in_text(text, block_id)
    return None if loc is None else loc[2]


def _splice(text: str, block_id: str, segment: str | None) -> str:
    """*text* with the record *block_id* replaced by *segment* (``None``: removed; absent: appended)."""
    from .block_store import _locate_block_in_text

    loc = _locate_block_in_text(text, block_id)
    if loc is None:
        if segment is None:
            return text
        body = text.rstrip("\n")
        return (body + "\n\n" if body else "") + segment.strip("\n") + "\n"
    start, end, _old = loc
    lines = text.split("\n")
    lines[start:end] = [] if segment is None else segment.split("\n")
    out = "\n".join(lines)
    return out if not out or out.endswith("\n") else out + "\n"


def changed_records(before: str, after: str) -> set[str]:
    """The ids whose record text differs between *before* and *after* (added and removed ones included)."""
    return {bid for bid in set(record_ids(before)) | set(record_ids(after)) if _segment(before, bid) != _segment(after, bid)}


def merge_records(snapshot: str, live: str, written: Iterable[str]) -> str:
    """The snapshot text with every record the apply did not write taken from *live*."""
    own = set(written)
    out = snapshot
    live_ids = record_ids(live)
    for bid in live_ids:
        if bid in own:
            continue
        segment = _segment(live, bid)
        if segment != _segment(out, bid):
            out = _splice(out, bid, segment)
    for bid in record_ids(snapshot):
        if bid not in own and bid not in live_ids:
            out = _splice(out, bid, None)  # another door removed it after the snapshot
    return out


def _own(path: str, live: str, written: Iterable[str]) -> frozenset[str]:
    """The ids of *written* that the restore of *path* puts back: not those another door wrote after the apply (named)."""
    from .apply_writes import later_in_text, note_kept

    written = frozenset(written)
    return written - frozenset(note_kept(later_in_text(path, live, written)))


def track_file_op(filepath: str, run: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    """Run a direct file op of an apply and note the records it changed, so a failed apply puts them back."""
    from .rollback_rows import _APPLY, note_file_op_ids

    if _APPLY.get() is None:
        return run()
    before = _read(filepath)
    try:
        return run()
    finally:
        note_file_op_ids(changed_records(before, _read(filepath)))


def _read(path: str) -> str:
    from .block_store import _read_corpus_for_edit

    return _read_corpus_for_edit(path) if os.path.isfile(path) else ""


def _kept_for_other_writers(path: str, written: frozenset[str]) -> bool:
    """Rewrite an orphan ``.md`` file without the apply's records when another door's record is in it. True: kept."""
    from .block_store import _atomic_write

    if not path.endswith(".md"):
        return False
    with file_lock(path):  # held already inside the failed apply's restore window
        try:
            live = _read(path)
            kept = merge_records("", live, _own(path, live, written))
        except ValueError as exc:  # undecodable: no record can be told apart, so it goes as before 5.0.4
            _log.warning("restore_orphan_unreadable", file=path, reason=str(exc))
            return False
        if not record_ids(kept):
            return False
        _atomic_write(path, kept)
    _log.warning("restore_kept_other_writers_file", file=path, records=len(record_ids(kept)))
    return True


def orphan_removable(ws: str, rel: str) -> bool:
    """Whether a failed apply's orphan sweep removes *rel*: only a file the apply created, and none holding another door's record."""
    from .apply_created import sweep_may_remove
    from .corpus_registry import is_ledger_path, is_ledger_target
    from .rollback_rows import apply_written_ids

    path = os.path.join(ws, rel)
    if is_ledger_path(rel) or is_ledger_target(ws, rel) or not sweep_may_remove(path):
        return False  # a ledger, a lock file, the deletion journal, or (in an apply) a file another door made
    written = apply_written_ids()
    return written is None or not os.path.isfile(path) or not _kept_for_other_writers(path, written)


def withdrawn_by_restore(live: Iterable[str], reinstated: Iterable[str]) -> list[str]:
    """The ids a restore withdraws: live ids the snapshot lacks, and in a failed apply only those the apply wrote."""
    from .rollback_rows import apply_written_ids

    out = set(live) - set(reinstated)
    written = apply_written_ids()
    return sorted(out if written is None else out & written)


def undo_wal_entry(wal: Any, entry_id: str) -> None:
    """Undo a failed apply op's WAL entry: its ``.md`` target record by record from the entry's copy; else ``wal.rollback``."""
    import json

    from .block_store import _atomic_write
    from .rollback_rows import apply_written_ids

    written = apply_written_ids()
    entry_path = os.path.join(wal.wal_dir, f"{entry_id}.json")
    if written is None or not os.path.isfile(entry_path):
        wal.rollback(entry_id)
        return
    with open(entry_path, encoding="utf-8") as handle:
        entry = json.load(handle)
    target = os.path.realpath(os.path.join(wal.workspace, str(entry.get("target", ""))))
    backup = os.path.join(wal.wal_dir, str(entry.get("backup") or "")) if entry.get("backup") else ""
    if not target.endswith(".md") or not target.startswith(os.path.realpath(wal.workspace) + os.sep):
        wal.rollback(entry_id)  # not a record file (or outside the workspace: WAL.rollback refuses it)
        return
    if backup and os.path.isfile(backup):
        with file_lock(target):
            live = _read(target)
            _atomic_write(target, merge_records(_read(backup), live, _own(target, live, written)))
    elif os.path.isfile(target) and not _kept_for_other_writers(target, written):
        os.remove(target)  # the op created the file and no other door wrote into it
    wal.commit(entry_id)  # closes the entry and removes its copy


def restore_records(ws: str, snap_dir: str, manifest: dict[str, Any], written: frozenset[str], admission: str) -> None:
    """Restore a failed apply record by record (see the module text). Non-``.md`` files go back whole."""
    from .apply_created import sweep_may_remove
    from .block_store import _atomic_write, _safe_child_path
    from .corpus_registry import is_ledger_target
    from .snapshot_orphans import iter_orphans

    safe: list[str] = []
    missing: list[str] = []
    for rel_posix in manifest.get("files", []):
        try:
            src = _safe_child_path(snap_dir, rel_posix.replace("/", os.sep))
            dst = _safe_child_path(ws, rel_posix.replace("/", os.sep))
        except ValueError as exc:
            _log.warning("restore_unsafe_manifest_entry", entry=rel_posix, reason=str(exc))
            continue
        safe.append(rel_posix)  # a ledger stays listed, so the orphan sweep spares it
        if is_ledger_target(ws, rel_posix):
            continue
        if not os.path.exists(src):
            missing.append(rel_posix)
            _log.warning("restore_missing_snapshot_source", snap_dir=snap_dir, entry=rel_posix)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if rel_posix.endswith(".md"):
            with file_lock(dst):
                live = _read(dst)
                _atomic_write(dst, merge_records(_read(src), live, _own(dst, live, written)))
        else:
            shutil.copy2(src, dst)
    for path in list(iter_orphans(ws, safe, manifest.get("cleanup_inventory") or None)):
        if sweep_may_remove(path) and not _kept_for_other_writers(path, written):
            os.remove(path)
    _log.info("block_store_restore", snap_dir=snap_dir, mode="records", written=len(written), missing=len(missing), admission=admission)


def replay_wal_entry(wal: Any, entry_id: str) -> bool:
    """Crash replay of a pending entry: a ``.md`` target gets back only the records its op journaled and still holds.

    A record the op wrote that another door wrote again after the crash (also
    with the same content: that door reported its write to the apply's watch,
    :func:`mind_mem.apply_watch.doors_after`), a record another door added, and
    every record the op never wrote stay as they are. A target that is not a
    ``.md`` record file goes back whole (``wal.rollback``). True: the entry was
    replayed and closed.
    """
    import json

    from .apply_watch import doors_after, drop_watch_if_done
    from .apply_writes import _digest, record_segments
    from .block_store import _atomic_write

    entry_path = os.path.join(wal.wal_dir, f"{entry_id}.json")
    try:
        with open(entry_path, encoding="utf-8") as handle:
            entry = json.load(handle)
    except (OSError, ValueError):
        return False
    target = os.path.realpath(os.path.join(wal.workspace, str(entry.get("target", ""))))
    if not target.endswith(".md") or not target.startswith(os.path.realpath(wal.workspace) + os.sep):
        return bool(wal.rollback(entry_id))  # not a record file (or outside the workspace: WAL.rollback refuses it)
    if "records" not in entry:  # written by 5.0.3: it lists no records, so the old whole-file way, if no door wrote since
        from .wal_legacy import replay_legacy_entry

        return replay_legacy_entry(wal, entry_id, entry_path, entry, target)
    records = {str(k): str(v) for k, v in (entry.get("records") or {}).items()}
    backup = os.path.join(wal.wal_dir, str(entry.get("backup") or "")) if entry.get("backup") else ""
    with FileLock(target):
        try:
            live = _read(target)
        except ValueError as exc:  # undecodable: no record can be told apart, so the entry stays for the operator
            _log.error("wal_replay_unreadable_target", entry_id=entry_id, file=target, reason=str(exc))
            return False
        try:
            by_doors = doors_after(wal.wal_dir, entry.get("watch"), target)
        except (OSError, ValueError) as exc:  # which records a door wrote is unknown, so none goes back
            _log.error("wal_replay_unreadable_watch", entry_id=entry_id, file=target, reason=str(exc))
            return False
        segments = record_segments(live)
        own = frozenset(bid for bid, digest in records.items() if _digest(segments.get(bid)) == digest and bid not in by_doors)
        if backup and os.path.isfile(backup):
            _atomic_write(target, merge_records(_read(backup), live, own))
        elif os.path.isfile(target):  # the op created the file: it goes unless another door's record is in it
            rest = merge_records("", live, own)
            if record_ids(rest):
                _atomic_write(target, rest)
            else:
                os.remove(target)
    if set(records) - own:
        _log.warning("wal_replay_kept_later_writes", entry_id=entry_id, file=target, kept=sorted(set(records) - own))
    wal.commit(entry_id)  # closes the entry and removes its copy
    drop_watch_if_done(wal.wal_dir, entry.get("watch"))
    return True
