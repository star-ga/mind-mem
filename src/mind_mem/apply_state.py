# Copyright 2026 STARGA, Inc.
"""What a successful apply left, kept with its snapshot, so an operator rollback takes back only that.

Up to the 5.0.4 review an operator rollback (``apply_engine.rollback``)
restored the snapshot as a whole:

* On Markdown it copied the touched files back whole and removed the files
  the snapshot did not list, so a record that a later apply (or any other
  door) wrote into one of those files after the apply was gone.
* On Postgres a row a door writes has no file, so the scoped restore deleted
  nothing: the records the apply created stayed active and the call still
  reported success.

:func:`record_applied_state` writes ``APPLIED_STATE.json`` into the
snapshot when the apply succeeds: the ids the apply landed with the digest
of each, and (on a file store) the digest of each file the restore rewrites
or removes. :func:`later_write_refusal` compares that record with the
workspace before a rollback. When anything the restore would touch changed
after the apply, or the apply changed nothing, the rollback is refused with
the reason. Otherwise it returns the landed ids, and the Postgres restore
takes back exactly those rows (created rows deleted, rewritten rows put back
from their before-images). :func:`holding_apply_locks` runs the rollback
under the same workspace and database locks as an apply.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from typing import Any

from .block_cas import record_digest

STATE_FILE = "APPLIED_STATE.json"
#: Seconds a rollback waits for the workspace apply lock.
ROLLBACK_LOCK_WAIT = 30.0
_KEPT_LIVE = ("mind-mem.json", ".spec_binding.json")  # a restore keeps these live (apply_engine._live_config_kept)


def _sha(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _reader(ws: str) -> tuple[Any, bool]:
    """The store to read records from (the Postgres primary, never a replica) and whether it is Postgres."""
    from .apply_engine import _store_for
    from .rollback_rows import _postgres_target

    store = _store_for(ws)
    target = _postgres_target(store)
    return (target if target is not None else store), target is not None


def _digests(reader: Any, ids: Iterable[str]) -> dict[str, str]:
    out = {}
    for bid in sorted(set(ids)):
        block = reader.get_by_id(bid)
        out[bid] = record_digest(block) if block is not None else ""
    return out


def _file_view(ws: str, snap_dir: str) -> tuple[dict[str, str], dict[str, str]]:
    """The digest of each file the restore rewrites, and of each file it would remove, as the workspace holds them now."""
    from .block_store import _read_manifest
    from .corpus_registry import is_ledger_target
    from .snapshot_orphans import iter_orphans

    manifest = _read_manifest(snap_dir) or {}
    files = [str(f) for f in manifest.get("files", [])]
    rewritten = {f: _sha(os.path.join(ws, f)) for f in files if os.path.basename(f) not in _KEPT_LIVE and not is_ledger_target(ws, f)}
    orphans = iter_orphans(ws, files, manifest.get("cleanup_inventory") or None)
    removed = {os.path.relpath(path, ws).replace(os.sep, "/"): _sha(path) for path in orphans}
    return rewritten, removed


def record_applied_state(ws: str, snap_dir: str, landed: Iterable[str]) -> None:
    """Write what the apply left (its landed records and, on a file store, the files) into the snapshot."""
    reader, postgres = _reader(ws)
    records = _digests(reader, landed)
    files, orphans = ({}, {}) if postgres else _file_view(ws, snap_dir)
    changed = bool(records) or bool(orphans) or any(sha != _sha(os.path.join(snap_dir, f)) for f, sha in files.items())
    state = {"version": 1, "postgres": postgres, "records": records, "files": files, "orphans": orphans, "changed": changed}
    tmp = os.path.join(snap_dir, STATE_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle, sort_keys=True)
    os.replace(tmp, os.path.join(snap_dir, STATE_FILE))


def _load(snap_dir: str) -> tuple[dict[str, Any] | None, str]:
    path = os.path.join(snap_dir, STATE_FILE)
    if os.path.islink(path) or not os.path.isfile(path):
        return None, (
            f"the snapshot has no {STATE_FILE} (taken before 5.0.4), so it does not say what its apply wrote;"
            " a restore could remove records written after it; restore by hand from the snapshot"
        )
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError) as exc:
        return None, f"{STATE_FILE} is unreadable: {exc}"
    if not isinstance(state, dict) or not all(isinstance(state.get(k), dict) for k in ("records", "files", "orphans")):
        return None, f"{STATE_FILE} is malformed"
    return state, ""


def later_write_refusal(ws: str, snap_dir: str) -> tuple[str | None, frozenset[str] | None]:
    """Why the rollback of *snap_dir* is refused, or ``(None, ids the apply landed)``. Reads only."""
    state, reason = _load(snap_dir)
    if state is None:
        return reason, None
    reader, postgres = _reader(ws)
    if bool(state.get("postgres")) != postgres:
        return "the workspace changed its block store after this apply", None
    if not state.get("changed"):
        return "the apply changed no record, so a rollback would change nothing", None
    now = _digests(reader, state["records"])
    for bid, digest in sorted(state["records"].items()):
        if now.get(bid) != digest:
            return f"record {bid} changed after this apply (a later write); a rollback would undo that write", None
    if not postgres:
        files, orphans = _file_view(ws, snap_dir)
        for rel in sorted(set(files) | set(state["files"])):
            if files.get(rel) != state["files"].get(rel):
                return f"file {rel} changed after this apply (a later write); a rollback would undo that write", None
        for rel, sha in sorted(orphans.items()):
            if state["orphans"].get(rel) != sha:
                return f"file {rel} was written after this apply; a rollback would remove it", None
    return None, frozenset(state["records"])


def holding_apply_locks(fn: Callable[..., bool]) -> Callable[..., bool]:
    """Run ``fn(ws, ...)`` under the workspace apply lock and the database apply lock; ``False`` when either is held."""

    @functools.wraps(fn)
    def wrapper(ws: str, *args: Any, **kwargs: Any) -> bool:
        from .apply_engine import _get_workspace_lock_path, _store_for
        from .mind_filelock import FileLock, LockTimeout
        from .rollback_rows import APPLY_LOCK_WAIT, _database_apply_lock

        with ExitStack() as held:
            try:
                held.enter_context(FileLock(_get_workspace_lock_path(os.path.realpath(ws)), timeout=ROLLBACK_LOCK_WAIT))
                held.enter_context(_database_apply_lock(_store_for(os.path.realpath(ws)), APPLY_LOCK_WAIT))
            except (LockTimeout, OSError) as exc:
                print(f"ERROR: refusing rollback: an apply holds the lock ({exc})")
                return False
            return fn(ws, *args, **kwargs)

    return wrapper
