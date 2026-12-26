# Copyright 2026 STARGA, Inc.
"""The files a snapshot restore removes, named before anything is removed.

Moved out of ``block_store`` so an operator rollback can ask which files a
restore would remove (:func:`iter_orphans`) and refuse when one of them was
written after the apply. ``block_store._cleanup_orphans_from_manifest`` is
re-exported from here and removes what :func:`iter_orphans` names.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .landed_text import note_whole_file

#: Inside :func:`only_orphans`: the workspace-relative files a restore may remove (``None``: no limit).
_ONLY: ContextVar[frozenset[str] | None] = ContextVar("mind_mem_only_orphans", default=None)


@contextmanager
def only_orphans(rels: Iterable[str]) -> Iterator[None]:
    """Limit the orphan sweeps inside the block to *rels* (an operator rollback: the files its apply created)."""
    token = _ONLY.set(frozenset(str(rel).replace(os.sep, "/") for rel in rels))
    try:
        yield
    finally:
        _ONLY.reset(token)


def iter_orphans(ws: str, manifest: list[str], cleanup_inventory: dict[str, list[str]] | None = None) -> Iterator[str]:
    """Yield the path of each file in a snapshotted directory that is not in the manifest (removes nothing).

    A restore removes them: ops that created new files after the snapshot
    must have them removed on rollback for true atomic restore.

    Paths under ``SNAPSHOT_EXCLUDE_DIRS`` are skipped because they were
    deliberately left out of the snapshot capture.
    """
    from .block_store import _is_in_excluded_dir, _safe_child_path

    manifest_set = {m.replace(os.sep, "/") for m in manifest}
    inventory_sets: dict[str, set[str]] = {
        root.replace("\\", "/").strip("/"): {entry.replace(os.sep, "/") for entry in entries}
        for root, entries in (cleanup_inventory or {}).items()
    }

    snapshotted_dirs: set[str] = set()
    for rel in manifest:
        top_dir = rel.split("/")[0]
        snapshotted_dirs.add(top_dir)
    snapshotted_dirs.update(inventory_sets.keys())

    # v3.6.9 path-injection hardening (Gemini CLI finding 1):
    # Every entry in ``snapshotted_dirs`` is an attacker-controlled
    # manifest key — a crafted MANIFEST.json with a root key of ``..``
    # would make ``os.path.join(ws, "..")`` walk the parent of the
    # workspace and ``os.remove`` any file under it not listed in the
    # inventory. Validate each ``d`` through ``_safe_child_path`` first
    # and skip any that escape. Also reject empty / dotted names
    # defensively before they ever reach the filesystem.
    for d in list(snapshotted_dirs):
        if not d or d in (".", "..") or "/" in d or "\\" in d:
            snapshotted_dirs.discard(d)

    ws_real = os.path.realpath(ws)
    for d in snapshotted_dirs:
        try:
            safe_d = _safe_child_path(ws, d)
        except ValueError:
            # Manifest entry attempted to escape the workspace. Skip
            # silently — this is the malicious-manifest path.
            continue
        # Refuse to walk the workspace root itself even if ``safe_d``
        # resolves there (a zero-length ``d`` would).
        if safe_d == ws_real:
            continue
        allowed = inventory_sets.get(d, manifest_set)
        # v3.7.0 H3 fix: walk via the un-resolved ``os.path.join(ws, d)``,
        # NOT ``safe_d`` (which is realpath-resolved). On macOS
        # (``/var`` → ``/private/var``) and Windows short-name runners
        # (``RUNNER~1`` → ``runneradmin``), realpath flips the prefix;
        # walking the resolved path makes ``os.walk`` yield child paths
        # under the resolved prefix, so a later
        # ``relpath(child, ws)`` against the un-resolved ``ws`` produces
        # an upward-traversing key (``../../private/...``) that never
        # matches the manifest — and every legitimate file gets deleted
        # as an orphan. ``safe_d`` is still computed for path-traversal
        # validation; it is just not used as the walk root.
        if d in ("intelligence",):
            intel_dir = os.path.join(ws, "intelligence")
            if os.path.isdir(intel_dir):
                for root, dirs, files in os.walk(intel_dir):
                    rel_root = os.path.relpath(root, ws)
                    if "applied" in rel_root.split(os.sep):
                        dirs.clear()
                        continue
                    for fname in files:
                        rel = os.path.relpath(os.path.join(root, fname), ws)
                        rel_posix = rel.replace(os.sep, "/")
                        if _removable(ws, fname, rel_posix, allowed):
                            yield os.path.join(root, fname)
        else:
            dirpath = os.path.join(ws, d)
            if os.path.isdir(dirpath):
                for root, dirs, files in os.walk(dirpath):
                    if _is_in_excluded_dir(ws, root):
                        dirs.clear()
                        continue
                    dirs[:] = [sub for sub in dirs if not _is_in_excluded_dir(ws, os.path.join(root, sub))]
                    for fname in files:
                        rel = os.path.relpath(os.path.join(root, fname), ws)
                        rel_posix = rel.replace(os.sep, "/")
                        if _removable(ws, fname, rel_posix, allowed):
                            yield os.path.join(root, fname)


def _removable(ws: str, fname: str, rel_posix: str, allowed: set[str]) -> bool:
    """An orphan a restore removes: not in the snapshot, not a ledger, not a lock file (one a writer may hold now), not the journal."""
    from .apply_created import never_swept
    from .block_store import _is_removable_orphan, is_ledger_target

    return not never_swept(fname) and _is_removable_orphan(rel_posix, allowed) and not is_ledger_target(ws, rel_posix)


def _cleanup_orphans_from_manifest(ws: str, manifest: list[str], cleanup_inventory: dict[str, list[str]] | None = None) -> None:
    """Remove files in snapshotted directories that aren't in the manifest (:func:`iter_orphans`), within :func:`only_orphans`."""
    only = _ONLY.get()
    for path in list(iter_orphans(ws, manifest, cleanup_inventory)):
        if only is None or os.path.relpath(path, ws).replace(os.sep, "/") in only:
            os.remove(path)
            note_whole_file(path)  # its records are gone from the corpus
