# Copyright 2026 STARGA, Inc.
"""What a snapshot proves it covers, checked before a rewind removes or replaces anything.

A rewind removes what came after its snapshot, so it needs proof of what the
snapshot covers. Up to 5.0.6 a snapshot that never finished, or one of a few
files, was read as one of the whole store, and the rewind emptied the store.

* :func:`checked_plan`: Postgres. The manifest must name its scope and its
  number of rows, and the saved rows must be that many.
* :func:`restore_rows_in_tx`: the rewind of ``PostgresBlockStore.restore``.
* :func:`refuse_unproven`, :func:`proves_absence`: the Markdown store.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .observability import get_logger
from .private_files import make_dirs, owner_only

_log = get_logger("snapshot_rewind")

#: The scope of a snapshot of the whole store. A snapshot of some files lists them instead.
WHOLE_STORE = "*"
#: In the folder of a file snapshot while it is taken: a snapshot that still has it never finished.
STARTED = "SNAPSHOT_STARTED"
_VERSION = 2
_MAX_NAMED = 10
_UNCHANGED = "nothing was changed"


@dataclass(frozen=True)
class RewindPlan:
    """What a rewind puts back, and which live rows of its scope it removes. ``scope`` is ``None`` for the whole store."""

    scope: tuple[str, ...] | None
    reinstated: tuple[str, ...]
    withdrawn: tuple[str, ...]


def snapshot_manifest(files: list[str], snap_id: str, files_touched: Sequence[str] | None, rows: int) -> dict[str, Any]:
    """The manifest of a Postgres snapshot: its files, its number of rows and its scope (a list of files or :data:`WHOLE_STORE`)."""
    scope: list[str] | str = sorted(set(files_touched)) if files_touched else WHOLE_STORE
    return {"files": files, "version": _VERSION, "snap_id": snap_id, "scope": scope, "rows": rows}


def take_rows_in_tx(conn: Any, schema: str, snap_id: str, files_touched: Sequence[str] | None) -> dict[str, Any]:
    """Copy the live rows of the scope into the snapshot, in one statement, and write the manifest that counts them."""
    from .block_store_postgres import _sql

    conn.execute(
        _sql(
            schema,
            "INSERT INTO {s}.snapshots (snap_id, manifest) VALUES (%s, '{{}}'::jsonb)"
            " ON CONFLICT (snap_id) DO UPDATE SET manifest = EXCLUDED.manifest, created_at = NOW()",
        ),
        (snap_id,),
    )
    conn.execute(_sql(schema, "DELETE FROM {s}.snapshot_blocks WHERE snap_id = %s"), (snap_id,))
    copy = (
        "INSERT INTO {s}.snapshot_blocks (snap_id, block_id, content, metadata, file_path)"
        " SELECT %s, id, content, metadata, file_path FROM {s}.blocks"
    )
    if files_touched:  # by the column, which the rewind reads too: a field of the metadata can say another file
        conn.execute(_sql(schema, copy + " WHERE file_path = ANY(%s)"), (snap_id, sorted(set(files_touched))))
    else:
        conn.execute(_sql(schema, copy), (snap_id,))
    held = conn.execute(
        _sql(schema, "SELECT file_path, count(*) FROM {s}.snapshot_blocks WHERE snap_id = %s GROUP BY file_path"), (snap_id,)
    ).fetchall()
    manifest = snapshot_manifest(sorted(path for path, _n in held if path), snap_id, files_touched, sum(int(n) for _path, n in held))
    conn.execute(_sql(schema, "UPDATE {s}.snapshots SET manifest = %s::jsonb WHERE snap_id = %s"), (json.dumps(manifest), snap_id))
    return manifest


def checked_plan(conn: Any, schema: str, snap_id: str) -> RewindPlan:
    """What a rewind of *snap_id* would do. Reads only.

    Raises:
        BlockStoreError: there is no such snapshot, or it does not prove what it covers.
    """
    from .block_store_postgres import _sql

    row = conn.execute(_sql(schema, "SELECT manifest FROM {s}.snapshots WHERE snap_id = %s"), (snap_id,)).fetchone()
    if row is None:
        raise _refused(f"Snapshot {snap_id!r} not found in database")
    saved = [str(r[0]) for r in conn.execute(_sql(schema, "SELECT block_id FROM {s}.snapshot_blocks WHERE snap_id = %s"), (snap_id,))]
    live = {str(bid): str(path or "") for bid, path in conn.execute(_sql(schema, "SELECT id, file_path FROM {s}.blocks"))}
    scope = _proven_scope(row[0], schema, snap_id, saved, live)
    held = set(saved)
    if scope is None:
        gone = [bid for bid in live if bid not in held]
    else:
        moved = sorted(bid for bid in held if bid in live and live[bid] not in scope)
        if moved:
            raise _refused(
                f"snapshot {snap_id!r} covers {_named(scope)}, and these records of it are in another place now: {_named(moved)}."
                f" A rewind would replace their later text; {_UNCHANGED}"
            )
        _refuse_unplaced(conn, schema, snap_id, scope)
        gone = [bid for bid, path in live.items() if path in scope and bid not in held]
    return RewindPlan(scope, tuple(sorted(held)), tuple(sorted(gone)))


def _refuse_unplaced(conn: Any, schema: str, snap_id: str, scope: tuple[str, ...]) -> None:
    """Refuse when a record that names no file was written after the snapshot: it can replace one that the rewind makes active again."""
    from .block_store_postgres import _sql

    later = conn.execute(
        _sql(
            schema,
            "SELECT b.id FROM {s}.blocks b JOIN {s}.snapshots s ON s.snap_id = %s"
            " WHERE b.file_path = '' AND b.updated_at > s.created_at ORDER BY b.id",
        ),
        (snap_id,),
    ).fetchall()
    if later:
        raise _refused(
            f"snapshot {snap_id!r} covers {_named(scope)}, and these records that name no file were written after it:"
            f" {_named([str(row[0]) for row in later])}. A rewind could leave an old and a new decision active; {_UNCHANGED}."
            " Undo an apply with rollback_proposal, or correct the records with a new proposal"
        )


def _proven_scope(manifest: Any, schema: str, snap_id: str, saved: list[str], live: dict[str, str]) -> tuple[str, ...] | None:
    """The files that the snapshot covers, ``None`` for the whole store; refused when the snapshot does not prove it."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise _refused(f"snapshot {snap_id!r} never finished, so it does not say what it covers and cannot be put back; {_UNCHANGED}")
    version = manifest.get("version")
    if version != _VERSION or isinstance(version, bool):
        raise _refused(f"snapshot {snap_id!r} has the unknown version {version!r}; {_UNCHANGED}")
    said, rows = manifest.get("scope"), manifest.get("rows")
    named = tuple(path for path in said if isinstance(path, str) and path) if isinstance(said, list) else ()
    files = named if isinstance(said, list) and len(named) == len(said) else ()
    if not (files or said == WHOLE_STORE) or not isinstance(rows, int) or isinstance(rows, bool):
        raise _refused(_unmarked(schema, snap_id, saved, live, files))
    if rows != len(saved):
        raise _refused(f"snapshot {snap_id!r} was taken with {rows} rows and holds {len(saved)} now, so it is not complete; {_UNCHANGED}")
    if not files:
        return None
    if not saved:
        raise _refused(
            f"snapshot {snap_id!r} of {_named(files)} holds no row, so there is nothing to put back; {_UNCHANGED}. The snapshot of an"
            " apply is like this when its records name no file: undo an apply with rollback_proposal"
        )
    return files


def _unmarked(schema: str, snap_id: str, saved: list[str], live: dict[str, str], files: tuple[str, ...]) -> str:
    """The refusal for a snapshot of an older release: it counts what a rewind of its scope would remove.

    5.0.4 to 5.0.6 wrote the scope of a snapshot of some *files* and no number of rows: the step adds that number only.
    """
    text = f"snapshot {snap_id!r} does not say {'how many rows it was taken with' if files else 'what it covers'}; {_UNCHANGED}"
    if not saved:
        return f"{text}. It holds no row, so it cannot be put back"
    gone = sorted(bid for bid in set(live) - set(saved) if not files or live[bid] in files)
    # snap_id is a checked path component, but a quote is legal in one: doubled, as SQL wants it
    fields = f'{{"rows":{len(saved)}}}' if files else f'{{"scope":"*","rows":{len(saved)}}}'
    mark = f"""UPDATE "{schema}".snapshots SET manifest = manifest || '{fields}' WHERE snap_id = '{snap_id.replace("'", "''")}'"""
    if files:
        lost = f"would REMOVE {len(gone)} later rows of these files: {_named(gone)}" if gone else "would remove no row"
        return (
            f"{text}. It holds {len(saved)} rows of {_named(files)}, and a rewind of these files {lost}. Only if you know that it is"
            f" complete, mark it with `{mark}` and run the rewind again"
        )
    lost = f"would REMOVE {len(gone)} of them that it does not hold: {_named(gone)}" if gone else "would remove none of them"
    return (
        f"{text}. It holds {len(saved)} rows and the store has {len(live)}: a rewind of the whole store {lost}. A snapshot of a few"
        f" files by 5.0.3 looks the same as one of the whole store. Only if you took it of the whole store, mark it with `{mark}`"
        " and run the rewind again"
    )


def _named(names: Sequence[str]) -> str:
    more = f" and {len(names) - _MAX_NAMED} more" if len(names) > _MAX_NAMED else ""
    return ", ".join(names[:_MAX_NAMED]) + more


def _refused(text: str) -> Exception:
    from .block_create import BlockStoreError

    return BlockStoreError(text)


def _hold_gate_alone(conn: Any, schema: str) -> None:
    """In the transaction of the rewind: no row write or delete runs until it ends."""
    from .rollback_rows import WRITE_GATE_WAIT, write_gate_key

    deadline = time.monotonic() + WRITE_GATE_WAIT
    while not conn.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))", (write_gate_key(schema),)).fetchone()[0]:
        if time.monotonic() >= deadline:
            raise _refused(f"a write on schema {schema!r} held the write gate for {WRITE_GATE_WAIT:.0f}s; {_UNCHANGED}")
        time.sleep(0.05)


def restore_rows_in_tx(conn: Any, schema: str, snap_id: str) -> None:
    """The explicit rewind (``PostgresBlockStore.restore`` under a RESTORE admission): put the snapshot rows back.

    It removes only the rows that :func:`checked_plan` names. A row that is
    the same as its saved copy is not touched, so it keeps its embedding and
    its times. No apply undo calls this since 5.0.4 (the undo takes
    before-images from the apply's journal, ``record_undo``).
    """
    from .block_store_postgres import _active_from_status_sql, _sql

    _hold_gate_alone(conn, schema)
    plan = checked_plan(conn, schema, snap_id)
    if plan.withdrawn:
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks WHERE id = ANY(%s)"), (list(plan.withdrawn),))
    has_vectors = conn.execute(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = %s AND table_name = 'blocks' AND column_name = 'embedding'",
        (schema,),
    ).fetchone()
    # An embedding belongs to the text it was made from: with another text it would find the row for the wrong words.
    keep = ", embedding = CASE WHEN b.content = EXCLUDED.content THEN b.embedding ELSE NULL END" if has_vectors else ""
    upsert = _sql(
        schema,
        "INSERT INTO {s}.blocks AS b (id, file_path, content, metadata, active)"
        " SELECT sb.block_id, COALESCE(NULLIF(sb.file_path, ''), sb.metadata->>'_source_file', ''),"
        "        sb.content, sb.metadata, {expr}"
        # Derived, not TRUE: a literal re-activated a block quarantined after the snapshot.
        " FROM {s}.snapshot_blocks sb WHERE sb.snap_id = %s"
        " ON CONFLICT (id) DO UPDATE SET file_path = EXCLUDED.file_path, content = EXCLUDED.content,"
        "     metadata = EXCLUDED.metadata, active = EXCLUDED.active, updated_at = NOW()"
        + keep
        + " WHERE (b.file_path, b.content, b.metadata, b.active)"
        "     IS DISTINCT FROM (EXCLUDED.file_path, EXCLUDED.content, EXCLUDED.metadata, EXCLUDED.active)",
        expr=_active_from_status_sql(table="sb"),
    )
    conn.execute(upsert, (snap_id,))


# --------------------------------------------------------------------------- The Markdown store


class SnapshotUnproven(RuntimeError):
    """A rewind was refused: the folder does not hold a finished snapshot of this store. Nothing was changed."""


def mark_started(snap_dir: str) -> None:
    from .block_store import _safe_child_path

    with open(_safe_child_path(snap_dir, STARTED), "w", encoding="utf-8", opener=owner_only) as handle:
        handle.write("This snapshot is not complete.\n")


def mark_finished(snap_dir: str) -> None:
    os.remove(os.path.join(snap_dir, STARTED))


def refuse_unproven(snap_dir: str) -> None:
    """Before a rewind of the Markdown store: refuse a snapshot that never finished, and one that Postgres exported.

    Raises:
        SnapshotUnproven: nothing was read from the snapshot and nothing was changed.
    """
    name = os.path.basename(os.path.normpath(snap_dir))
    if os.path.lexists(os.path.join(snap_dir, STARTED)):
        raise SnapshotUnproven(f"snapshot {name} never finished, so it does not say what it covers; {_UNCHANGED}")
    manifest = _raw_manifest(snap_dir)
    if isinstance(manifest, dict) and "snap_id" in manifest:
        raise SnapshotUnproven(
            f"the manifest of snapshot {name} comes from a Postgres store: its records are rows there and the folder has no copy of"
            f" them. Restore it on that store; {_UNCHANGED}"
        )


def proves_absence(snap_dir: str) -> bool:
    """Whether a file that the manifest does not name was absent when the snapshot was taken, so a rewind may remove it.

    Version 2 lists the files of each folder it touched, or it is of the whole store. An older list proves neither.
    """
    manifest = _raw_manifest(snap_dir)
    version = manifest.get("version") if isinstance(manifest, dict) else None
    return isinstance(manifest, dict) and (bool(manifest.get("cleanup_inventory")) or (isinstance(version, int) and version >= _VERSION))


def _raw_manifest(snap_dir: str) -> Any:
    from .block_store import _safe_child_path

    path = _safe_child_path(snap_dir, "MANIFEST.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def carry_unlisted(live_dir: str, staged_dir: str) -> None:
    """Before a folder swap of a snapshot with no manifest: bring over each live file that the snapshot does not hold.

    Such a snapshot does not prove that the file was absent when it was taken.
    """
    kept: list[str] = []
    for root, _dirs, files in os.walk(live_dir):
        for name in files:
            live = os.path.join(root, name)
            rel = os.path.relpath(live, live_dir)
            staged = os.path.join(staged_dir, rel)
            if os.path.lexists(staged):
                continue
            make_dirs(os.path.dirname(staged))
            shutil.copy2(live, staged, follow_symlinks=False)
            kept.append(rel)
    if kept:
        _log.warning("restore_kept_unlisted_files", folder=os.path.basename(live_dir), count=len(kept), files=sorted(kept)[:_MAX_NAMED])
