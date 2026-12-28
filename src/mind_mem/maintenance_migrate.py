"""v3.2.0 §2.2 — one-shot migration helper for ``maintenance/`` subdivision.

Splits the legacy wholesale ``maintenance/`` directory into two
sibling subdirectories so the apply-engine's snapshot scope can
correctly categorise each file:

  maintenance/tracked/      — included in snapshots; rolled back.
  maintenance/append-only/  — excluded from snapshots; rollback keeps
                              whatever was appended during the aborted
                              apply.

Rule of thumb applied by :func:`classify_maintenance_file`:

  - Anything whose presence/content **changes** the next apply's
    behaviour (dedup-state, *-checkpoint, *.state, *.lock) → tracked.
  - Anything that's append-only observability output
    (*-report.txt, *.log, *.ndjson, compaction-*.jsonl) → append-only.
  - Unknown → ``tracked`` (safer to snapshot than to drop state).

Idempotent. Safe to call multiple times. Prints a one-line summary
per migrated file so users can audit what moved.

Invoked by :func:`mind_mem.apply_engine.apply_proposal` on first-run
detection of the old layout (no ``tracked/`` or ``append-only/`` subdir
present yet), under the workspace apply lock and before the snapshot —
see :func:`migrate_if_enabled`. That auto-invocation is gated on the
``v4.maintenance_layout`` flag and is OFF by default: with the flag
unset nothing here reads or writes the filesystem, so a workspace that
never opts in keeps the legacy flat layout byte-for-byte.

Can also be run explicitly::

    mm migrate --maintenance
    python3 -m mind_mem.maintenance_migrate [workspace_path]

STARGA, Inc. — Apache-2.0.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Literal

from .file_share import read_text
from .observability import get_logger
from .path_redact import public_cause
from .private_files import make_dirs, owner_only

Category = Literal["tracked", "append-only"]

_APPEND_ONLY_SUFFIXES = (
    "-report.txt",
    ".log",
    ".ndjson",
)
_APPEND_ONLY_PREFIXES = (
    "compaction-",
    "validation-",
    "intel-scan-",
)
_TRACKED_SUFFIXES = (
    "-state.json",
    "-checkpoint.json",
    ".lock",
)

#: Suffixes of files that are NOT migrated at all — they stay flat in
#: ``maintenance/``.
#:
#: ``init_workspace.MAINTENANCE_SCRIPTS`` copies the workspace's own
#: tooling (``validate.sh`` and every ``*.py`` helper) into
#: ``maintenance/`` at init time, and every entry in that list ends in
#: ``.py`` or ``.sh``. Those are shipped CODE, not corpus state and not
#: observability output: their paths are quoted to operators (init
#: prints ``bash maintenance/validate.sh <ws>``) and pinned by
#: ``tests/test_maintenance_scripts_ship.py``. ``classify_maintenance_file``
#: would file them under ``tracked`` via the unknown-default and the move
#: would break every one of those references — so the move loop skips
#: them outright rather than the classifier being bent to cover a case
#: that is not about snapshot scope at all.
_SKIP_SUFFIXES = (".py", ".sh")

#: :func:`migrate_for_apply` reports under the apply engine's logger: its events are apply events.
_log = get_logger("apply_engine")

#: v4 feature flag gating the automatic first-run migration.
FLAG = "maintenance_layout"


def classify_maintenance_file(basename: str) -> Category:
    """Return the snapshot category for a maintenance-directory file.

    Suffix rules beat prefix rules so ``compaction-checkpoint.json``
    (a state file with a compaction prefix) is correctly classified
    as tracked rather than as append-only compaction output.
    """
    name = basename.lower()
    # Tracked-suffix wins first — behavioural state is the safe side.
    for suf in _TRACKED_SUFFIXES:
        if name.endswith(suf):
            return "tracked"
    for suf in _APPEND_ONLY_SUFFIXES:
        if name.endswith(suf):
            return "append-only"
    for prefix in _APPEND_ONLY_PREFIXES:
        if name.startswith(prefix):
            return "append-only"
    # Unknown — snapshot-inclusive is the safer default.
    return "tracked"


#: The file in ``maintenance/`` that says that a move began and did not end.
_STARTED = ".layout-started"


def already_migrated(ws: str) -> bool:
    """True when either subdirectory exists (migration has happened)."""
    base = os.path.join(ws, "maintenance")
    return os.path.isdir(os.path.join(base, "tracked")) or os.path.isdir(os.path.join(base, "append-only"))


def migrate_maintenance(ws: str, *, verbose: bool = True) -> dict[Category, int]:
    """Move files under ``<ws>/maintenance`` into tracked/append-only
    subdirs per :func:`classify_maintenance_file`.

    Returns a per-category file count. When the layout is already
    migrated (``already_migrated`` is True), returns zero counts and
    does nothing — safe to call on every apply.
    """
    counts: dict[Category, int] = {"tracked": 0, "append-only": 0}
    base = os.path.join(ws, "maintenance")
    if not os.path.isdir(base):
        return counts
    started = os.path.join(base, _STARTED)
    if already_migrated(ws) and not os.path.lexists(started):
        return counts
    with open(started, "w", encoding="utf-8", opener=owner_only):
        pass  # until the last move: a run that ended early is taken up by the next one

    tracked_dir = os.path.join(base, "tracked")
    append_dir = os.path.join(base, "append-only")
    make_dirs(tracked_dir)
    make_dirs(append_dir)

    # Move every top-level file that ISN'T already a tracked/ or
    # append-only/ subdir entry.
    for entry in sorted(os.listdir(base)):
        src = os.path.join(base, entry)
        if not os.path.isfile(src) or entry == _STARTED:
            continue
        if entry.lower().endswith(_SKIP_SUFFIXES):
            # Shipped workspace tooling — see _SKIP_SUFFIXES. Left where
            # init_workspace put it; nothing about snapshot scope applies.
            continue
        cat = classify_maintenance_file(entry)
        dst_dir = tracked_dir if cat == "tracked" else append_dir
        dst = os.path.join(dst_dir, entry)
        if os.path.exists(dst):
            # Don't overwrite — rename the incoming to avoid collision.
            root, ext = os.path.splitext(entry)
            suffix = 1
            while os.path.exists(dst):
                dst = os.path.join(dst_dir, f"{root}.{suffix}{ext}")
                suffix += 1
        shutil.move(src, dst)
        counts[cat] += 1
        if verbose:
            print(
                f"[maintenance-migrate] {entry} → maintenance/{cat}/",
                file=sys.stderr,
            )

    os.remove(started)
    return counts


def flag_enabled(ws: str) -> bool:
    """``v4.maintenance_layout`` state for *workspace*, ambient config as fallback.

    ``feature_flags.is_enabled`` resolves the config from the process
    environment, which is right for process-wide surfaces and wrong for
    an API whose whole subject is one explicit workspace directory — so
    the workspace's own ``mind-mem.json`` is consulted first. Same shape
    as :func:`mind_mem.lint._flag_enabled`, for the same reason.

    Reads only; never writes. Unset (the default) → ``False``.
    """
    config_path = os.path.join(ws, "mind-mem.json")
    try:
        data = json.loads(read_text(config_path))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        block = data.get("v4")
        if isinstance(block, dict):
            sub = block.get(FLAG)
            if isinstance(sub, dict):
                return sub.get("enabled") is True

    from .v4.feature_flags import is_enabled

    return is_enabled(FLAG)


def migrate_if_enabled(ws: str, *, verbose: bool = False) -> dict[Category, int] | None:
    """Run the first-run layout migration iff ``v4.maintenance_layout`` is ON.

    The gated entry point the apply engine calls. Returns ``None`` when
    the flag is OFF — and in that case touches nothing on disk at all, so
    a workspace that never opts in behaves exactly as it did before this
    call site existed. When the flag is ON it returns the per-category
    move counts, which are ``{"tracked": 0, "append-only": 0}`` on every
    run after the first (``already_migrated`` short-circuits).

    Deterministic: no clock, no randomness, no network. The file order is
    ``sorted(os.listdir(...))``, so a given flat layout always splits the
    same way.
    """
    if not flag_enabled(ws):
        return None
    return migrate_maintenance(ws, verbose=verbose)


def migrate_for_apply(ws: str) -> None:
    """First-run ``maintenance/`` subdivision, gated on ``v4.maintenance_layout``.

    v3.2.0 §2.2 moved the apply engine's snapshot scope from "exclude
    ``maintenance/`` wholesale" to "snapshot ``maintenance/tracked/``,
    exclude ``maintenance/append-only/``" — see :data:`SNAPSHOT_DIRS` and
    :data:`SNAPSHOT_EXCLUDE_DIRS`. A workspace created before that split
    still keeps its behavioural state flat in ``maintenance/``, where it
    is neither snapshotted (only the ``tracked/`` subdir is) nor
    explicitly excluded — so it silently escapes snapshot AND rollback,
    which is the exact atomicity hole §2.2 closed. ``maintenance_migrate``
    was written to perform that split and its docstring has always named
    this auto-invocation; the call was never written, so the fix has only
    ever applied to workspaces that happened to be laid out correctly
    already.

    Placement is load-bearing, on three counts:

    * under the workspace apply lock, so two concurrent applies cannot
      both walk ``maintenance/`` and race each other's ``shutil.move``;
    * before ``_list_workspace_files`` records the pre-apply inventory,
      so files that land in ``maintenance/tracked/`` (a SNAPSHOT_DIR) are
      not seen as post-apply orphans and deleted by rollback cleanup;
    * before ``create_snapshot``, so this apply's snapshot already covers
      the relocated state rather than the run after it.

    Lives here, beside the migration it wraps; the apply engine calls it.
    OFF by default: with the flag unset ``migrate_if_enabled`` returns
    ``None`` without touching the filesystem or printing anything, so the
    apply transcript is byte-identical to the pre-wiring engine.
    """
    try:
        counts = migrate_if_enabled(ws)
    except OSError as exc:
        # A layout migration must never be the thing that fails an apply:
        # the pre-§2.2 flat layout is what the engine did for years, so
        # falling back to it is a degradation, not a corruption. Loud,
        # though — a silent skip here is indistinguishable from the flag
        # being off, and the operator would never learn their state files
        # are still outside the snapshot.
        print(f"  WARNING: maintenance layout migration skipped: {public_cause(exc)}")
        _log.warning("maintenance_migrate_failed", workspace=ws, error=str(exc))
        return
    if counts and (counts["tracked"] or counts["append-only"]):
        print(f"\n  Maintenance layout: split flat maintenance/ → tracked={counts['tracked']} append-only={counts['append-only']}")
        _log.info("maintenance_migrated", workspace=ws, tracked=counts["tracked"], append_only=counts["append-only"])


def main() -> int:
    ws = sys.argv[1] if len(sys.argv) > 1 else "."
    if not os.path.isfile(os.path.join(ws, "mind-mem.json")):
        print(f"error: no mind-mem.json at {ws!r}", file=sys.stderr)
        return 1
    from .storage.corpus_files import cli_door

    with cli_door(ws):  # a failed encrypted start: ERROR, the cause and the workspace on stderr, exit 1
        counts = migrate_maintenance(ws, verbose=True)
        print(
            f"migrated: tracked={counts['tracked']} append-only={counts['append-only']}",
            file=sys.stderr,
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
